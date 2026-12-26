"""Локальный API лаборатории. Игровые файлы выбираются только из каталога."""

import base64
import io
import json
import threading
import time
from collections import deque

import numpy as np

from mario_ai.env.snes import Snes, default_core
from mario_ai.training.session import leader_weights
from train import STATES, digest

from .compare import compare, summary
from .engine import Engine, experiment
from .inspect import comparison_packets, frames, packets, render
from .network import PRESETS, Network, check, integer, plan
from .population import GA
from .program import validate
from .rewards import REWARDS
from .store import Store, title, uid


def split(path):
    first = path.split("/")[0].lower()
    if first in ("test", "validation"):
        return first
    if first in ("levels", "train") or "/" not in path:
        return "train"
    return None


class Service:
    def __init__(self, studio):
        self.studio = studio
        self.store = Store(studio.logs / "lab")
        self.job = {}
        self.lines = deque(maxlen=100)

    def inputs(self):
        files = self.studio.inputs(STATES)
        return {
            k: [p for p in files if split(p) == k]
            for k in ["train", "validation", "test"]
        }

    def get(self, route, q):
        s = self.store
        if route == "catalog":
            with self.studio.lock:
                return dict(
                    presets=PRESETS,
                    ga=GA,
                    rewards=REWARDS,
                    roms=self.studio.inputs((".sfc", ".smc")),
                    **self.inputs(),
                    architectures=s.all("architecture"),
                    programs=s.all("program"),
                    models=s.all("model"),
                    experiments=s.all("experiment"),
                    job=dict(self.job),
                    lines=list(self.lines),
                    legacy=list(self.studio.experiments()),
                    busy=bool(self.studio.busy()),
                )
        key = q["id"]
        if route == "provenance":
            return s.get("provenance", s.get("model", key)["weights"])["card"]
        if route == "history":
            return s.history(
                key,
                integer(int(q.get("after", 0)), 0, 2**53),
                int(q.get("generation", 0)),
            )
        if route in ("card", "download"):
            m = s.get("model", key)
            card = self.card(m)
            if route == "card":
                return card
            buf = io.BytesIO()
            Network.load(s.file(m["weights"])).save(buf, card)
            return buf.getvalue()
        if route == "media":
            return {"ready": s.file(s.run(key)["id"], ".mp4").is_file()}
        if route == "comparison":
            return comparison_packets(
                s,
                key.split(","),
                int(q["start"]),
                int(q["count"]),
                int(q.get("stride", 1)),
            )
        if route == "playback":
            return packets(
                s, s.run(key), int(q["start"]), int(q["count"]), compact=True
            )
        if route == "frames":
            return frames(s, s.run(key), int(q["start"]), int(q.get("count", 1)))
        if route in ("movie", "recording"):
            return s.file(s.run(key)["id"], ".mp4" if route == "movie" else ".mkv")
        if route == "weight":
            exp = s.get("experiment", key)
            name = q["name"]
            idx = int(q["index"])
            check(not exp["test"], "Для графика выберите обучение.")
            start = integer(int(q.get("start", 1)), 1, 100000000)
            data = []
            for epoch in range(start, min(exp["epochs"] + 1, start + 100)):
                weights = s.candidate(key, epoch)["weights"]
                with np.load(s.file(weights), allow_pickle=False) as z:
                    check(
                        name in z.files and name != "metadata", "Нет такого параметра."
                    )
                    v = z[name]
                    integer(idx, 0, v.size - 1)
                    data.append(float(v.flat[idx]))
            return data
        raise ValueError("Неизвестная операция.")

    def card(self, m):
        # References stay local. Never accept links or file IDs from imported metadata.
        with self.store.db() as db:
            records = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT data FROM runs WHERE json_extract(data,'$.weights')=? ORDER BY rowid",
                    (m["weights"],),
                )
            ]
        history = []
        for exp in self.store.all("experiment"):
            if m["id"] in exp["models"] or exp["id"] == (m.get("origin") or {}).get(
                "exp"
            ):
                history.append(
                    dict(
                        id=exp["id"],
                        name=exp["name"],
                        epochs=exp["epochs"],
                        runs=exp["runs"],
                    )
                )
        origin = m.get("origin")
        cfg = (
            self.store.get("experiment", origin["exp"])["cfg"]
            if origin
            else next(
                (
                    e["cfg"]
                    for e in self.store.all("experiment")
                    if m["id"] in e["models"] and not e["test"]
                ),
                None,
            )
        )
        return dict(
            id=m["id"],
            name=m["name"],
            description=m["description"],
            created=m["created"],
            origin=origin,
            cfg=cfg,
            history=history,
            parameters=m["parameters"],
            results={
                k: summary([r for r in records if r["split"] == k])
                for k in ("train", "validation", "test")
            },
            videos=[
                dict(
                    id=r["id"],
                    epoch=r["epoch"],
                    exp=r["exp"],
                    level=r["start"],
                    split=r["split"],
                )
                for r in records
                if r["recorded"]
            ],
        )

    def post(self, route, b):
        s = self.store
        if route == "compare":
            return compare(s, b["ids"], b.get("test"))
        if route == "plan":
            return plan(b)
        if route == "architecture":
            return s.save_architecture(b)
        if route == "program":
            inputs = self.inputs()
            validate(b["cfg"], inputs["train"], inputs["validation"])
            key = s.get("program", b["id"])["id"] if b.get("id") else uid()
            return s.put("program", dict(id=key, name=title(b["name"]), cfg=b["cfg"]))
        if route == "edit":
            model = s.get("model", b["id"])
            return s.put(
                "model",
                dict(
                    model,
                    name=title(b["name"]),
                    description=str(b["description"])[:2000],
                    archived=bool(b["archived"]),
                ),
            )
        if route == "model":
            opts = {}
            if b.get("file"):
                buf = io.BytesIO(base64.b64decode(b["file"], validate=True))
                opts["net"] = Network.load(buf)
                buf.seek(0)
                with np.load(buf, allow_pickle=False) as src:
                    if "metadata" in src:
                        card = json.loads(src["metadata"].item()).get("card")
                        if isinstance(card, dict):
                            if not b.get("description"):
                                b["description"] = str(card.get("description", ""))[
                                    :2000
                                ]
                            if not b.get("name"):
                                b["name"] = card.get("name")
                            opts["imported"] = card
            elif b.get("legacy"):
                opts["net"] = Network.load(
                    leader_weights(self.studio.folder(b["legacy"]))
                )
            elif b.get("copy"):
                model = s.get("model", b["copy"])
                opts.update(weights=model["weights"], origin=model["origin"])
            elif b.get("run"):
                run = s.run(b["run"])
                check(run["split"] == "train", "Только тренировочный забег.")
                opts.update(
                    weights=run["weights"],
                    origin=dict(exp=run["exp"], epoch=run["epoch"]),
                )
            else:
                opts["net"] = Network.random(
                    b["a"], np.random.default_rng(integer(b["seed"], 0, 2**32 - 1))
                )
            return s.model(b["name"], b.get("description", ""), **opts)
        with self.studio.lock:
            if route in ("pause", "continue", "stop"):
                check(self.job.get("running"), "Процесс уже завершён.")
                self.job.update(paused=route == "pause")
                if route == "stop":
                    self.job["stopping"] = True
                return {}
            check(
                not self.studio.busy() and not self.job.get("running"),
                "Дождитесь завершения текущего запуска.",
            )
            if route == "render":
                row = s.run(b["id"])
                check(row["recorded"], "Запись отключена.")
                return self.launch(
                    dict(movie=row["id"]), lambda: render(s, row, self.control)
                )
            if route in ("train", "test", "resume"):
                return self.start(route, b)
        raise ValueError("Неизвестная операция.")

    def start(self, route, b):
        s = self.store
        inputs = self.inputs()
        if route == "resume":
            exp = s.get("experiment", b["id"])
            cfg = exp["cfg"]
            test = exp["test"]
            models = exp["models"]
            check(
                not exp["state"]["done"],
                "Программа завершена. Начните новый эксперимент с весами лидера.",
            )
        else:
            cfg = b["cfg"]
            test = route == "test"
            models = b["models"]
            check(
                1 <= len(models) <= 32
                and len(set(models)) == len(models)
                and (test or len(models) == 1),
                "Выберите модели.",
            )
            for key in models:
                s.get("model", key)
        batch = len(models) if test else integer(b["batch"], 1, 1000000)
        check(
            cfg["rom"] in self.studio.inputs((".sfc", ".smc")),
            "Поместите свою игру .sfc или .smc в game.",
        )
        if test:
            check(len(cfg["stages"]) == 1, "Выберите один набор тестов.")
            validate(cfg, inputs["test"] + inputs["train"] + inputs["validation"], [])
        else:
            validate(cfg, inputs["train"], inputs["validation"])
        levels = list(
            dict.fromkeys(
                [x for st in cfg["stages"] for x in st["levels"]] + cfg["validation"]
            )
        )
        game = self.studio.game
        files = {p: digest(game / p) for p in [cfg["rom"], *levels]}
        if not test:
            # Reject identical copies even when renamed or placed in another split.
            reserved = {digest(game / p) for p in inputs["test"]}
            val = {digest(game / p) for p in inputs["validation"]}
            check(
                not any(
                    files[p] in reserved or (split(p) == "train" and files[p] in val)
                    for p in levels
                ),
                "Найдена копия проверочного или тестового старта.",
            )
        if route == "resume":
            check(
                all(exp["files"].get(p) == d for p, d in files.items()),
                "Изменилась игра или сохранение.",
            )
        else:
            exp = experiment(s, b["name"], models, cfg, files, test)

        def run():
            core = self.studio.core or default_core()
            checksum = digest(core)
            check(
                exp["files"].get("core", checksum) == checksum,
                "Ядро Snes9x изменилось.",
            )
            exp["files"]["core"] = checksum
            s.put("experiment", exp)
            with Snes(core, game / cfg["rom"], [game / p for p in levels]) as snes:
                Engine(s, exp, snes, levels, self.control, self.live).run(batch)

        return self.launch(
            dict(id=exp["id"], target=exp["epochs"] + batch if not test else batch), run
        )

    def control(self):
        while self.job["paused"] and not self.job["stopping"]:
            time.sleep(0.1)
        if self.job["stopping"]:
            raise InterruptedError

    def live(self, message=None, **data):
        with self.studio.lock:
            if message:
                self.lines.append(message)
            self.job.update(data)

    def launch(self, status, work):
        self.job = dict(status, running=True, paused=False, stopping=False, error=None)
        self.lines.clear()

        def execute():
            try:
                work()
                self.live("Запуск завершён.")
            except InterruptedError:
                self.live("Запуск остановлен.")
            except Exception as exc:
                self.live(f"Ошибка — {exc}", error=str(exc))
            finally:
                self.live(
                    running=False,
                    paused=False,
                    stopped=self.job["stopping"],
                    stopping=False,
                )

        self.studio.worker = threading.Thread(target=execute)
        self.studio.worker.start()
        return status
