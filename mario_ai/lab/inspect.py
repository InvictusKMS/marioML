"""Произвольная позиция воспроизведения без разогрева сети с начала."""

import base64
import zlib
from collections import deque
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw

from mario_ai.training.storage import retry_locked
from mario_ai.video import encoder
from mario_ai.visualization import text

from .episode import FPS, layout
from .network import Network, check, integer, observe


def replay(store, row, start, stop):
    check(
        row["recorded"] and 0 <= start < stop <= row["frames"],
        "Нет записи для этого кадра.",
    )
    net = Network.load(store.file(row["weights"]))
    path = store.file(row["id"], ".mkv")
    video = cv2.VideoCapture(str(path))
    history = deque(maxlen=net.a["frames"])
    offset = max(0, start - history.maxlen + 1)
    dtype = layout(net)
    try:
        if offset:
            check(
                video.set(cv2.CAP_PROP_POS_FRAMES, offset),
                "Не удалось перемотать запись.",
            )
        with path.with_suffix(".bin").open("rb") as log:
            log.seek(dtype.itemsize * start)
            for i in range(offset, stop):
                ok, bgr = video.read()
                check(ok, "Видеозапись повреждена.")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                obs = observe(rgb, net.a)
                history.append(obs)
                while len(history) < history.maxlen:
                    history.append(obs)
                if i < start:
                    continue
                pixels = np.concatenate(history)
                sample = np.frombuffer(log.read(dtype.itemsize), dtype=dtype)
                check(
                    len(sample) == 1
                    and sample[0]["crc"] == zlib.crc32(pixels.tobytes()),
                    "Входные кадры отличаются от журнала.",
                )
                entry = sample[0]
                if i == start:
                    net.memory = entry["memory"].copy()
                check(
                    np.allclose(net.memory, entry["memory"], atol=1e-5),
                    "Состояние GRU отличается от журнала.",
                )
                layers, h, scores = net.trace(pixels)
                keys = [k for k, v in zip(net.buttons, entry["keys"]) if v]
                check(
                    np.allclose(scores, entry["scores"], atol=1e-5)
                    and keys == net.actions(scores, i),
                    "Решение отличается от журнала.",
                )
                yield net, rgb, history, layers, h, scores, keys, int(entry["distance"])
    finally:
        video.release()


# Adjacent scanlines often repeat. Avoid trying five lossless filters on
# every scanline on OpenCV versions which expose the PNG filter option.
PNG_OPTIONS = [cv2.IMWRITE_PNG_COMPRESSION, 1]
if hasattr(cv2, "IMWRITE_PNG_FILTER"):
    PNG_OPTIONS.extend([cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_UP])


def png(rgb):
    data = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    return base64.b64encode(cv2.imencode(".png", data, PNG_OPTIONS)[1]).decode()


def tiles(maps):
    n, h, w = maps.shape
    scale = min(1, 56 / max(h, w))
    lo, hi = float(maps.min()), float(maps.max())
    values = ((maps - lo) * (255 / max(1e-8, hi - lo))).astype("uint8")
    cols = min(8, n)
    images = [
        cv2.resize(
            v,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        for v in values
    ]
    images.extend([np.zeros_like(images[0])] * (-n % cols))
    return dict(
        image=png(
            np.vstack(
                [np.hstack(images[i : i + cols]) for i in range(0, len(images), cols)]
            )
        ),
        low=lo,
        high=hi,
        count=n,
    )


def links(net, h, n):
    result = []
    for w in net.params["buttons.weight"]:
        v = w * h
        indices = np.argpartition(-abs(v), min(len(h), n) - 1)[:n]
        result.append(
            [
                [int(i), float(h[i]), float(w[i]), float(v[i])]
                for i in sorted(indices, key=lambda i: -abs(v[i]))
            ]
        )
    return result


def topology(net):
    """Strongest inbound weight groups per unit, in actual inference order.

    Group input pixels by frame, convolutional activations by feature map and
    the external weights of the three GRU gates by memory unit. Hidden edges
    describe connectivity, not a decomposition of a nonlinear activation.
    """
    previous = net.a["frames"]
    graph = []
    for layer in net.info["layers"][1:-1]:
        name = layer["name"]
        size = layer["shape"][0]
        weights = net.params[name + ".weight"]
        if name == "gru":
            weights = weights[:, :-size].reshape(3, size, -1).transpose(1, 0, 2)
            weights = weights.reshape(size, 3, previous, -1).transpose(0, 2, 1, 3)
        strength = np.abs(weights.reshape(size, previous, -1)).sum(axis=2)
        n = min(previous, 4)
        top = np.argpartition(-strength, n - 1, axis=1)[:, :n]
        incoming = [
            [int(j) for j in ids if strength[i, j] > 0] for i, ids in enumerate(top)
        ]
        graph.append(dict(name=name, incoming=incoming))
        previous = size
    return graph


def signals(stack, layers):
    # One value per input frame / filter. Dense and GRU values are in hidden.
    return {
        "input": [float(x.mean() / 255) for x in stack],
        **{k: v.mean(axis=(1, 2)).tolist() for k, v in layers.items() if v.ndim == 3},
    }


def output_terms(net, h, groups):
    """Exact signed contributions before the output bias, grouped like the graph."""
    terms = (net.params["buttons.weight"] * h).reshape(len(net.buttons), groups, -1)
    return terms.sum(axis=2) if terms.shape[2] > 1 else terms[:, :, 0]


def preview_image(rgb):
    if rgb.shape[1] > 192:
        rgb = cv2.resize(rgb, (192, 144), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return base64.b64encode(
        cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
    ).decode()


def packets(store, row, start, count, *, compact=False, preview=False):
    """Keep one decoder open for the range. Only the first stack needs a prefix."""
    end = min(start + integer(count, 1, 60 if compact else 15), row["frames"])

    def encode_input(x):
        return png(x.transpose(1, 2, 0) if len(x) > 1 else x[0])

    inputs = None
    for i, (net, rgb, stack, layers, h, scores, keys, distance) in enumerate(
        replay(store, row, start, end), start
    ):
        groups = len(layers[next(reversed(layers))]) if layers else len(stack)
        terms = output_terms(net, h, groups)
        step = dict(
            image=preview_image(rgb) if preview else png(rgb),
            activity=signals(stack, layers),
            hidden={k: v.tolist() for k, v in layers.items() if v.ndim == 1},
            scores=scores.tolist(),
            pressed=keys,
            distance=distance,
        )
        if preview:
            # Keep the shared player light even with 2,048-unit layers.
            top = np.argpartition(-abs(terms), min(4, groups) - 1, axis=1)[:, :4]
            step["strongest"] = [
                [[int(j), float(values[j])] for j in ids]
                for values, ids in zip(terms, top)
            ]
        else:
            if inputs is None:
                inputs = [encode_input(x) for x in stack]
            else:
                inputs = inputs[1:] + [encode_input(stack[-1])]
            step.update(
                inputs=inputs[-1:] if compact and i > start else inputs,
                maps={k: tiles(v) for k, v in layers.items() if v.ndim == 3},
                edges=links(net, h, 64),
                terms=terms.tolist(),
            )
        packet = dict(frame=i, buttons=net.buttons, step=step)
        if not preview:
            packet["bias"] = net.params["buttons.bias"].tolist()
        if i == start:
            packet["graph"] = topology(net)
        yield packet


def comparison_packets(store, ids, start, count):
    """One HTTP stream and a common decision index for up to ten recordings."""
    check(
        1 <= len(ids) <= 10 and len(set(ids)) == len(ids),
        "Выберите от 1 до 10 разных записей.",
    )
    rows = [store.run(key) for key in ids]
    check(
        len({(r["exp"], r["split"], r["start"]) for r in rows}) == 1,
        "Для сравнения выберите один эксперимент, выборку и старт.",
    )
    length = max(r["frames"] for r in rows)
    check(0 <= start < length, "Нет записи для этого кадра.")
    stop = min(length, start + integer(count, 1, 60))
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                closing(
                    packets(
                        store,
                        row,
                        min(start, row["frames"] - 1),
                        count,
                        compact=True,
                        preview=True,
                    )
                )
            )
            for row in rows
        ]
        # After a seek even finished tracks need their last verified frame.
        for index in range(start, stop):
            yield dict(frame=index, tracks=[next(stream, None) for stream in streams])


def frames(store, row, start, count):
    """Обычный ответ для прежних клиентов и покадровой проверки."""
    batch = list(packets(store, row, start, count))
    return dict(
        steps=[item["step"] for item in batch],
        graph=batch[0]["graph"],
        buttons=batch[0]["buttons"],
        bias=batch[0]["bias"],
    )


NAMES = dict(right="Вправо", left="Влево", up="Вверх", down="Вниз")


def render(store, row, control):
    target = store.file(row["id"], ".mp4")
    if target.is_file():
        return
    with TemporaryDirectory(dir=store.root, ignore_cleanup_errors=True) as folder:
        tmp = Path(folder) / "movie.mp4"
        _encode(store, row, control, tmp)
        retry_locked(tmp.replace, target)


def _encode(store, row, control, tmp):
    with encoder(tmp, FPS) as pipe:
        for i, (net, rgb, stack, layers, h, scores, keys, distance) in enumerate(
            replay(store, row, 0, row["frames"])
        ):
            if i % 30 == 0:
                control()
            frame = Image.new("RGB", (1920, 1080), (21, 26, 34))
            frame.paste(
                Image.fromarray(rgb).resize((1280, 960), Image.Resampling.NEAREST),
                (0, 60),
            )
            draw = ImageDraw.Draw(frame)
            text(
                draw,
                30,
                30,
                f"Эпоха {row['epoch']}   ·   Кадр {i + 1}   ·   {distance} пкс",
            )
            text(draw, 1320, 48, "Вклад в решение · сильнейшие связи", 25)
            edges = links(net, h, 4)
            for j, (key, terms) in enumerate(zip(net.buttons, edges)):
                y = 120 + j * 89
                for k, (idx, value, weight, term) in enumerate(terms):
                    dy = y + (k - 1.5) * 20
                    color = (74, 183, 153) if term >= 0 else (239, 123, 84)
                    draw.line(
                        (1510, dy, 1650, y),
                        fill=color,
                        width=1 + int(min(5, abs(term) * 5)),
                    )
                    text(draw, 1310, dy, f"{idx + 1}   {term:+.3f}", 15, color)
                text(
                    draw,
                    1670,
                    y,
                    f"{NAMES.get(key, key.upper())}   {scores[j] * 100:.1f}%",
                    24,
                    (255, 155, 95) if key in keys else (190, 197, 210),
                )
            if net.memory.size:
                text(draw, 1320, 1030, "GRU")
                for j, v in enumerate(net.memory):
                    x = 1400 + j * 480 / len(net.memory)
                    draw.line(
                        (x, 1030, x, 1030 - v * 35),
                        fill=(85, 201, 177),
                        width=max(1, 440 // len(net.memory)),
                    )
            pipe.write(frame.tobytes())
