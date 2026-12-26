"""Один план слоёв для конструктора, вычислений и проверки файлов."""

import json
import math
from copy import deepcopy
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from mario_ai.models.pixel import BUTTONS, PixelCNN

KEYS = ("right", "y", "b", "left", "up", "down", "a", "x", "l", "r")
ACTS = ("relu", "tanh", "sigmoid", "linear")
FORMAT = 2


def preset(filters=(12, 16), units=24, size=84, buttons=BUTTONS):
    return dict(
        frames=4,
        width=size,
        height=size,
        color=False,
        norm="unit",
        conv=[
            dict(
                filters=n,
                kernel=6 - i,
                stride=4 - i,
                padding=1,
                pool="none",
                activation="relu",
            )
            for i, n in enumerate(filters)
        ],
        dense=[dict(units=units, activation="tanh", init="he")],
        outputs=[dict(key=k, threshold=0.5) for k in buttons],
        combine=True,
        pulse=0,
        memory=0,
        position="after",
    )


PRESETS = {
    "PixelCNN v1": preset((8, 8), 12),
    "PixelCNN v2": dict(preset(), pulse=10),
    "Small": preset((4, 6), 8, 60),
    "Medium": preset((16, 24), 48),
    "Large": preset((24, 32), 96, 112),
    "Recurrent": dict(preset(), memory=16, pulse=10),
    "Custom": preset(),
}


def check(ok, msg="Проверьте параметры сети."):
    if not ok:
        raise ValueError(msg)


def integer(x, low=1, high=256):
    check(type(x) is int and low <= x <= high, f"Нужно целое число от {low} до {high}.")
    return x


def plan(a):
    h, w = integer(a["height"], 8), integer(a["width"], 8)
    check(type(a["color"]) is bool and type(a["combine"]) is bool)
    c = integer(a["frames"], 1, 16) * (3 if a["color"] else 1)
    check(
        a["norm"] in ("unit", "raw", "center") and a["position"] in ("before", "after")
    )
    integer(a["pulse"], 0, 120)
    check(len(a["conv"]) <= 8 and len(a["dense"]) <= 8)
    layers = [dict(name="input", shape=[c, h, w])]
    shapes = {}
    macs = 0
    workspace = c * h * w

    def add(name, shape, out, cost):
        nonlocal macs
        shapes[name + ".weight"] = shape
        shapes[name + ".bias"] = shape[:1]
        layers.append(dict(name=name, shape=out))
        macs += cost

    for i, l in enumerate(a["conv"]):
        k, s, p, n = (
            integer(l["kernel"], 1, 15),
            integer(l["stride"], 1, 12),
            integer(l["padding"], 0, 8),
            integer(l["filters"], 1, 128),
        )
        check(l["activation"] in ACTS and l["pool"] in ("none", "max", "avg"))
        h, w = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
        check(min(h, w) > 0, f"Ядро слоя {i + 1} больше входа.")
        workspace = max(workspace, h * w * (c * k * k + n))
        cost = h * w * n * c * k * k
        if l["pool"] != "none":
            h, w = h // 2, w // 2
        check(min(h, w) > 0, "После объединения карта пуста.")
        add("conv" + str(i + 1), (n, c, k, k), [n, h, w], cost)
        c = n
    d = c * h * w
    m = integer(a["memory"], 0, 256)
    for i in range(len(a["dense"]) + 1):
        if m and i == (0 if a["position"] == "before" else len(a["dense"])):
            add("gru", (3 * m, d + m), [m], 3 * m * (d + m))
            d = m
        if i < len(a["dense"]):
            l = a["dense"][i]
            check(l["activation"] in ACTS and l["init"] in ("he", "xavier", "uniform"))
            n = integer(l["units"], 1, 2048)
            add("hidden" + (str(i + 1) if i else ""), (n, d), [n], n * d)
            d = n
    seen = set()
    for o in a["outputs"]:
        check(
            o["key"] in KEYS and o["key"] not in seen, "Кнопки должны быть уникальными."
        )
        seen.add(o["key"])
        check(
            isinstance(o["threshold"], (int, float)) and 0 <= o["threshold"] <= 1,
            "Порог от 0 до 1.",
        )
    check(seen, "Выберите хотя бы одну кнопку.")
    add("buttons", (len(seen), d), [len(seen)], len(seen) * d)
    total = sum(map(math.prod, shapes.values()))
    check(
        total <= 4_000_000 and workspace <= 16_000_000 and macs <= 250_000_000,
        "Слишком большая сеть для CPU. Уменьшите вход или увеличьте шаг.",
    )
    return dict(
        shapes=shapes,
        layers=layers,
        parameters=total,
        weights=sum(math.prod(v) for k, v in shapes.items() if k.endswith("weight")),
        macs=macs,
        bytes=4 * (total + workspace + sum(math.prod(l["shape"]) for l in layers)),
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def activate(x, op):
    if op == "relu":
        return np.maximum(x, 0)
    if op == "tanh":
        return np.tanh(x)
    if op == "sigmoid":
        return sigmoid(x)
    return x


def observe(rgb, a):
    x = rgb if a["color"] else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x = cv2.resize(x, (a["width"], a["height"]), interpolation=cv2.INTER_AREA)
    return x.transpose(2, 0, 1) if a["color"] else x[None]


class Network:
    def __init__(self, a, params):
        self.a = deepcopy(a)
        self.info = plan(a)
        self.buttons = [o["key"] for o in a["outputs"]]
        self.params = {k: params[k] for k in self.info["shapes"] if k in params}
        check(params.keys() == self.info["shapes"].keys(), "Неверный набор весов.")
        for k, shape in self.info["shapes"].items():
            v = params[k]
            check(
                v.shape == shape and v.dtype == np.float32 and np.isfinite(v).all(),
                f"Неверные веса {k}.",
            )
        self.reset()

    def reset(self):
        self.memory = np.zeros(self.a["memory"], "f")

    @classmethod
    def random(cls, a, rng):
        params = {}
        idx = 0
        for key, shape in plan(a)["shapes"].items():
            if key.endswith(".bias"):
                params[key] = np.zeros(shape, "f")
                continue
            init = "he"
            if key.startswith("hidden"):
                init = a["dense"][idx]["init"]
                idx += 1
            fan = math.prod(shape[1:])
            if init == "uniform":
                bound = math.sqrt(3 / fan)
                data = rng.uniform(-bound, bound, shape)
            else:
                data = rng.normal(
                    0,
                    math.sqrt(2 / (fan + (shape[0] if init == "xavier" else 0))),
                    shape,
                )
            params[key] = data.astype("f")
        return cls(a, params)

    def save(self, path, card=None):
        meta = json.dumps(
            dict(version=FORMAT, architecture=self.a, card=card),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        np.savez_compressed(path, metadata=meta, **self.params)

    @classmethod
    def load(cls, path):
        try:
            with ZipFile(path) as z:
                check(
                    sum(i.file_size for i in z.infolist()) <= 20_000_000
                    and len(z.infolist()) <= 40,
                    "Слишком большой архив весов.",
                )
            if hasattr(path, "seek"):
                path.seek(0)
            with np.load(path, allow_pickle=False) as z:
                if "metadata" not in z:
                    old = PixelCNN(dict(z))
                    return cls(preset((8, 8), 12, buttons=old.buttons), old.params)
                meta = json.loads(z["metadata"].item())
                check(meta["version"] == FORMAT, "Неизвестная версия модели.")
                return cls(
                    meta["architecture"], {k: z[k] for k in z.files if k != "metadata"}
                )
        except (BadZipFile, EOFError, AttributeError, KeyError, TypeError) as exc:
            raise ValueError("Не удалось прочитать файл весов.") from exc

    def actions(self, scores, index):
        keys = {
            o["key"]: float(s)
            for o, s in zip(self.a["outputs"], scores, strict=True)
            if s >= o["threshold"]
        }
        for a, b in [("left", "right"), ("up", "down")]:
            if a in keys and b in keys:
                x, y = keys[a], keys[b]
                if x <= y:
                    del keys[a]
                if y <= x:
                    del keys[b]
        period = self.a["pulse"]
        if period and index % (period + 1) == period:
            keys.pop("y", None)
        if keys and not self.a["combine"]:
            return [max(keys, key=keys.get)]
        return list(keys)

    def trace(self, pixels):
        a = self.a
        x = pixels.astype("f")
        if a["norm"] == "unit":
            x /= 255
        if a["norm"] == "center":
            x = x / 127.5 - 1
        layers = {}
        for i, layer in enumerate(self.info["layers"][1:]):
            name = layer["name"]
            w, b = self.params[name + ".weight"], self.params[name + ".bias"]
            if name.startswith("conv"):
                l = a["conv"][i]
                p, k, s = l["padding"], l["kernel"], l["stride"]
                padded = np.pad(x, ((0, 0), (p, p), (p, p))) if p else x
                windows = np.lib.stride_tricks.sliding_window_view(
                    padded, (k, k), axis=(1, 2)
                )[:, ::s, ::s]
                h, width = windows.shape[1:3]
                rows = windows.transpose(1, 2, 0, 3, 4).reshape(-1, w[0].size)
                x = activate(
                    rows @ w.reshape(len(w), -1).T + b, l["activation"]
                ).T.reshape(len(w), h, width)
                if l["pool"] != "none":
                    blocks = x[:, : h // 2 * 2, : width // 2 * 2].reshape(
                        len(w), h // 2, 2, width // 2, 2
                    )
                    x = (np.max if l["pool"] == "max" else np.mean)(blocks, axis=(2, 4))
            elif name == "gru":
                x = self.recurrent(x.ravel(), w, b)
            elif name == "buttons":
                scores = sigmoid(w @ x.ravel() + b)
                check(
                    np.isfinite(scores).all(),
                    "Переполнение активаций. Проверьте нормализацию.",
                )
                return layers, x.ravel(), scores
            else:
                op = a["dense"][int(name[6:] or 1) - 1]["activation"]
                x = activate(w @ x.ravel() + b, op)
            layers[name] = x

    def recurrent(self, x, w, b):
        prev = self.memory
        end = 2 * len(prev)
        z, r = np.split(sigmoid(w[:end] @ np.concatenate((x, prev)) + b[:end]), 2)
        proposal = np.tanh(w[end:] @ np.concatenate((x, r * prev)) + b[end:])
        self.memory = z * prev + (1 - z) * proposal
        return self.memory
