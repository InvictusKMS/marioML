"""Одна транзакция на забег, границу эпохи и переход поколения."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mario_ai.training.storage import retry_locked

from .episode import episode
from .network import Network, integer
from .population import individual, signature, size
from .preview import Preview, preview_signature
from .program import advance, initial, schedule
from .store import dump, now, title, uid


def experiment(store, name, models, cfg, files, test=False):
    obj = dict(
        id=uid(),
        name=title(name),
        models=models,
        created=now(),
        cfg=cfg,
        files=files,
        test=test,
        state=initial(),
        epochs=0,
        runs=0,
    )
    return store.put("experiment", obj)


class Engine:
    def __init__(
        self, store, exp, game, levels, control=lambda: None, live=lambda **kw: None
    ):
        self.store = store
        self.exp = exp
        self.game = game
        self.levels = levels
        self.control = control
        self.live = live
        self.cfg = exp["cfg"]
        self.key = exp["id"]

    def load(self, epoch):
        key = self.store.candidate(self.key, epoch)["weights"]
        return Network.load(self.store.file(key))

    def prepare(self, epoch, slot):
        found = self.store.candidate(self.key, epoch)
        if found:
            return found
        exp = self.exp
        state = exp["state"]
        model = self.store.get("model", exp["models"][slot if exp["test"] else 0])
        if exp["test"]:
            weights = model["weights"]
            info = dict(parents=[], kind="frozen", sigma=0, rate=0)
        else:
            net, info = individual(
                self.cfg["ga"],
                model["a"],
                self.cfg["seed"],
                state["generation"],
                slot,
                state["previous"],
                self.load,
                state["stale"],
                state["diversity"],
                Network.load(self.store.file(model["weights"])) if epoch == 1 else None,
            )
            weights = (
                self.store.weights(net)
                if info["kind"] not in ("source", "elite")
                else (
                    model["weights"]
                    if epoch == 1
                    else self.store.candidate(self.key, info["parents"][0])["weights"]
                )
            )
        info.update(
            epoch=epoch,
            model=model["id"],
            generation=state["generation"],
            stage=state["stage"],
            slot=slot + 1,
        )
        with self.store.db() as db:
            db.execute(
                "INSERT INTO candidates VALUES(?,?,?,?)",
                (self.key, epoch, weights, dump(info)),
            )
        return dict(info, weights=weights)

    def attempt(self, candidate, level, stage, split):
        exp = self.exp
        epoch = candidate["epoch"]
        with self.store.db() as db:
            if db.execute(
                "SELECT 1 FROM runs WHERE exp=? AND epoch=? AND split=? AND level=?",
                (self.key, epoch, split, level),
            ).fetchone():
                return
        self.control()
        self.game.select_level(self.levels.index(level))
        record = self.cfg["record"]
        # Count across batches, population boundaries and stage changes.
        milestone = split == "train" and (epoch - 1) % 100 == 0
        key = uid()
        path = (
            self.store.file(key, ".mkv")
            if split in ("test", "validation")
            or record == "all"
            or (milestone and record != "off")
            or (record == "first" and candidate["slot"] == 1)
            else None
        )

        def report(frame, memory, distance, buttons):
            self.live(
                epoch=epoch,
                level=level,
                frame=frame,
                memory=memory,
                distance=distance,
                buttons=buttons,
            )

        with TemporaryDirectory(dir=self.store.root, ignore_cleanup_errors=True) as tmp:
            staged = Path(tmp) / "run.mkv" if path else None
            cache = (
                Preview(staged)
                if staged and (milestone or split == "test")
                else nullcontext()
            )
            with cache as preview:
                result = episode(
                    self.game,
                    self.load(epoch),
                    stage,
                    self.cfg["stall"],
                    staged,
                    report,
                    self.control,
                    preview=preview,
                )
            if path:
                for suffix in (".mkv", ".bin"):
                    retry_locked(
                        staged.with_suffix(suffix).replace, path.with_suffix(suffix)
                    )
                if preview and preview.ready:
                    try:
                        retry_locked(preview.path.replace, path.with_suffix(".preview"))
                        result["preview"] = preview_signature(
                            path, self.store.file(candidate["weights"])
                        )
                    except OSError:
                        self.live(
                            message="Миниатюры недоступны. Сохранена полная запись."
                        )
        row = dict(candidate, **result, id=key, exp=self.key, start=level, split=split)
        exp["runs"] += 1
        with self.store.db() as db:
            db.execute(
                "INSERT INTO runs VALUES(?,?,?,?,?,?)",
                (key, self.key, epoch, split, level, dump(row)),
            )
            self.store.put("experiment", exp, db)
        self.live(
            message=f"Эпоха {epoch} · {level} · {result['counts']['pixel']} пкс · оценка {result['fitness']:.2f}"
        )

    def finish(self, n):
        exp = self.exp
        state = exp["state"]
        end = exp["epochs"]
        start = end - n + 1
        rows = [
            r
            for r in self.store.rows(self.key, start, end)
            if r["split"] in ("train", "repeat")
        ]
        diversity = float(
            np.std(
                [signature(self.load(i)) for i in range(start, end + 1)], axis=0
            ).mean()
        )
        new, summary = advance(self.cfg, state, rows, diversity)
        winner = self.store.candidate(self.key, summary["winner"])
        if self.cfg["validate"] and (
            new["done"] or state["generation"] % self.cfg["validate"] == 0
        ):
            for level in self.cfg["validation"]:
                self.attempt(
                    winner, level, self.cfg["stages"][state["stage"]], "validation"
                )
        exp["state"] = new
        summary["weights"] = winner["weights"]
        prev = exp.get("best")
        if (
            not prev
            or summary["stage"] != prev["stage"]
            or tuple(summary["score"]) > tuple(prev["score"])
        ):
            exp["best"] = summary
        with self.store.db() as db:
            db.execute(
                "INSERT INTO generations VALUES(?,?,?)",
                (self.key, state["generation"], dump(summary)),
            )
            if new["done"] or state["generation"] % self.cfg["checkpoint"] == 0:
                model = self.store.get("model", winner["model"])
                self.store.put(
                    "model",
                    dict(
                        model,
                        id=uid(),
                        name=f"{exp['name']} · поколение {state['generation']}",
                        weights=winner["weights"],
                        created=now(),
                        archived=False,
                        imported=False,
                        origin=dict(exp=self.key, epoch=winner["epoch"]),
                    ),
                    db,
                )
            self.store.put("experiment", exp, db)

    def run(self, batch):
        exp = self.exp
        n = len(exp["models"]) if exp["test"] else size(self.cfg["ga"])
        target = exp["epochs"] + integer(batch, 1, 1000000)
        while not exp["state"]["done"]:
            slot = exp["epochs"] - (exp["state"]["generation"] - 1) * n
            if slot == n:
                if exp["test"]:
                    exp["state"]["done"] = True
                    self.store.put("experiment", exp)
                else:
                    self.finish(n)
                continue
            if exp["epochs"] >= target:
                break
            self.control()
            item = self.prepare(exp["epochs"] + 1, slot)
            if exp["test"]:
                stage = self.cfg["stages"][0]
                tasks = [(l, stage, "test") for l in stage["levels"]]
            else:
                tasks = schedule(self.cfg, exp["state"])
            for level, stage, split in tasks:
                self.attempt(item, level, stage, split)
            exp["epochs"] += 1
            self.store.put("experiment", exp)
