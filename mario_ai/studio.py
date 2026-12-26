"""Project-local experiments and a single supervised training/render process."""

import json
import os
import re
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

from mario_ai.config import ROOT
from mario_ai.lab.service import Service, split
from mario_ai.inspection import PAGE, inspect_run, weight_block
from mario_ai.models.pixel import SHAPES
from mario_ai.training.evolution import BERRY_REWARD, COIN_REWARD, GOAL_BONUS, leaders
from mario_ai.training.replay import current_movie
from mario_ai.training.session import FPS, directory, level_folder, read_history
from train import STATES, digest


def number(value, minimum=1, maximum=1_000_000):
    if isinstance(value, str) and re.fullmatch("[0-9]{1,9}", value):
        value = int(value)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Нужно целое число от {minimum} до {maximum}.")
    return value


def local(path, base):
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError("Файл вне выбранной папки.")
    return path


def stamp(path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


class Studio:
    def __init__(self, root=ROOT, training=None, core=None):
        self.logs = root / "logs"
        self.game = root / "game"
        self.extra = training.resolve() if training else None
        self.core = core
        self.lock = threading.RLock()
        self.cache = {}
        self.job = None
        self.lines = deque(maxlen=30)
        self.worker = None
        self.stop_file = None
        self.lab = Service(self)

    def experiments(self):
        results = {}
        for meta in sorted(
            self.logs.glob("*/experiment.json"), key=stamp, reverse=True
        ):
            if meta.resolve().is_relative_to(self.logs.resolve()):
                results[meta.parent.name] = meta.parent
        if self.extra:
            results = {self.extra.name: self.extra, **results}
            if results[self.extra.name].resolve() != self.extra:
                raise ValueError(
                    "Совпадают имена разных серий. Переименуйте внешнюю папку."
                )
        return results

    def folder(self, name):
        folder = self.experiments().get(name)
        if not folder:
            raise ValueError("Серия не найдена.")
        return folder

    def inputs(self, suffixes):
        return sorted(
            p.relative_to(self.game).as_posix()
            for p in self.game.rglob("*")
            if p.suffix.lower() in suffixes
            and p.is_file()
            and p.resolve().is_relative_to(self.game.resolve())
        )

    def catalog(self):
        with self.lock:
            return {
                "series": list(self.experiments()),
                "roms": self.inputs((".smc", ".sfc")),
                "states": [
                    p
                    for p in self.inputs(STATES)
                    if split(p) not in ("test", "validation")
                ],
                "job": dict(self.job) if self.job else None,
                "lines": list(self.lines),
                "shapes": SHAPES,
                "fps": FPS,
                "page": PAGE,
                "rewards": {
                    "coin": COIN_REWARD,
                    "berry": BERRY_REWARD,
                    "goal": GOAL_BONUS,
                },
            }

    def snapshot(self, name):
        with self.lock:
            root = self.folder(name)
            meta = root / "experiment.json"
            key = tuple(
                stamp(root / file)
                for file in ("experiment.json", "history.csv", "best.json", "")
            )
            previous = self.cache.get(root)
            if previous and previous[0] == key:
                return previous[1]
            config = json.loads(meta.read_text(encoding="utf-8"))
            rows = read_history(
                root,
                previous=previous[1]["rows"]
                if previous and previous[0][0] == key[0] and self.busy()
                else (),
            )
            winner = leaders(rows)[0] if rows else None
            movie = current_movie(root, winner) if winner else None
            data = {
                "config": config,
                "rows": rows,
                "best": winner["epoch"] if winner else 0,
                "gameplay": movie.name if movie else None,
                "revision": str(key),
            }
            self.cache[root] = key, data
            return data

    def record(self, q):
        name = q["series"]
        epoch = number(q["epoch"])
        rows = self.snapshot(name)["rows"]
        if epoch > len(rows):
            raise ValueError("Эпоха ещё не завершена.")
        root = self.folder(name)
        return local(directory(root, epoch), root), rows[epoch - 1]

    def run_data(self, q):
        base, row = self.record(q)
        level = number(q["level"])
        if level > len(row.get("runs", [row])):
            raise ValueError("Нет такого уровня.")
        folder = local(level_folder(base, level - 1), base)
        return base, row, folder

    def get(self, route, q):
        if route == "/api/catalog":
            return self.catalog()
        if route == "/api/series":
            data = self.snapshot(q["series"])
            if q.get("revision") == data["revision"]:
                return {"unchanged": True}
            return data
        if route == "/api/movie":
            name = q["series"]
            root = self.folder(name)
            data = self.snapshot(name)
            if not data["gameplay"] or number(q["epoch"]) != data["best"]:
                raise ValueError("Запись этого лидера ещё не готова.")
            return local(root / data["gameplay"], root)
        if route == "/api/weights":
            root = self.folder(q["series"])
            rows = self.snapshot(q["series"])["rows"]
            start = number(q["epoch"])
            stop = min(len(rows) + 1, start + number(q.get("count", 1), 1, 32))
            if start >= stop:
                raise ValueError("Нет такой эпохи.")
            return [
                weight_block(local(directory(root, i) / "weights.npz", root))
                for i in range(start, stop)
            ]
        if route in ("/api/frames", "/api/file", "/api/media"):
            base, row, folder = self.run_data(q)
            if route == "/api/media":
                return {
                    "analysis": all(
                        (folder / file).is_file()
                        for file in ("analysis.mp4", "predictions.csv")
                    )
                }
            if route == "/api/frames":
                return inspect_run(base, row, number(q["level"]), number(q["page"], 0))
            file = q["file"]
            if file not in (
                "weights.npz",
                "samples.csv",
                "run.mkv",
                "analysis.mp4",
                "predictions.csv",
            ):
                raise ValueError("Файл недоступен.")
            return local((base if file == "weights.npz" else folder) / file, base)
        raise ValueError("Неизвестный запрос.")

    def command(self, task, params):
        name = params["series"]
        if not isinstance(name, str):
            raise TypeError("Неверное имя серии.")
        if task == "analyze":
            self.run_data(params)
            return [
                sys.executable,
                "-u",
                str(ROOT / "analyze.py"),
                "--training",
                str(self.folder(name)),
                "--epoch",
                str(number(params["epoch"])),
                "--level",
                str(number(params["level"])),
            ]
        if task not in ("train", "movie"):
            raise ValueError("Неизвестная операция.")
        new = task == "train" and params.get("new") is True
        if new:
            if (
                not re.fullmatch(r"[\w-][\w -]{0,47}", name)
                or name != name.strip()
                or re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", name)
            ):
                raise ValueError(
                    "Для имени используйте буквы, пробелы, цифры, _ или дефис."
                )
            folder = local(self.logs / name, self.logs)
            if folder.exists() or name in self.experiments():
                raise ValueError("Такое имя уже занято. Выберите другое.")
            config = {}
        else:
            folder = self.folder(name)
            data = self.snapshot(name)
            config = data["config"]
        cmd = [sys.executable, "-u", str(ROOT / "train.py"), "--out", str(folder)]
        roms = self.inputs((".sfc", ".smc"))
        if new:
            rom = params.get("rom")
        else:
            rom = next(
                (r for r in roms if digest(self.game / r) == config.get("rom_sha256")),
                None,
            )
        if rom not in roms:
            raise ValueError("В game нужна та же копия игры .sfc или .smc.")
        cmd.extend(["--rom", str(self.game / rom)])
        if self.core:
            cmd.extend(["--core", str(self.core)])
        if task == "movie":
            return [*cmd, "--best-only"]
        epochs = number(params["epochs"])
        if not new and epochs <= len(data["rows"]):
            raise ValueError("Укажите общее число эпох больше уже завершённого.")
        cmd.extend(["--epochs", str(epochs)])
        if new:
            states = self.inputs(STATES)
            state = params.get("state")
            if state == "@levels" and any(
                Path(x).parent == Path("levels") for x in states
            ):
                cmd.extend(["--levels", str(self.game / "levels")])
            elif state in states and split(state) not in ("test", "validation"):
                cmd.extend(["--state", str(self.game / state)])
            else:
                raise ValueError("Выберите сохранение уровня Snes9x.")
            for key, default, low in (
                ("seed", 42, 1),
                ("limit", 30, 1),
                ("stall", 3, 1),
                ("coin-reward", COIN_REWARD, 0),
                ("berry-reward", BERRY_REWARD, 0),
            ):
                cmd.extend(["--" + key, str(number(params.get(key, default), low))])
            if params.get("source"):
                cmd.extend(["--from-training", str(self.folder(params["source"]))])
        if params.get("defer") is True:
            cmd.append("--no-render")
        return cmd

    def busy(self):
        return self.job and self.job["running"]

    def launch(self, task, params):
        with self.lock:
            if self.busy() or self.lab.job.get("running"):
                raise ValueError("Дождитесь окончания текущей операции.")
            cmd = self.command(task, params)
            temp = TemporaryDirectory()
            self.stop_file = Path(temp.name) / "stop"
            if task == "train":
                cmd.extend(["--dashboard-stop", str(self.stop_file)])
            self.job = {
                "task": task,
                "series": params["series"],
                "running": True,
                "stopping": False,
                "target": params.get("epochs"),
                "error": None,
            }
            self.lines.clear()
            self.worker = threading.Thread(target=self._execute, args=(cmd, temp))
            self.worker.start()
            return dict(self.job)

    def _execute(self, cmd, temp):
        error = None
        try:
            with subprocess.Popen(
                cmd,
                cwd=ROOT,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                if os.name == "nt"
                else 0,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
            ) as proc:
                for line in proc.stdout:
                    if line.strip():
                        with self.lock:
                            self.lines.append(line.strip())
                if proc.wait():
                    error = next(
                        (s for s in reversed(self.lines) if "Ошибка" in s),
                        self.lines[-1]
                        if self.lines
                        else f"Код завершения {proc.returncode}",
                    )
        except OSError as exc:
            error = str(exc)
        finally:
            with self.lock:
                self.job.update(running=False, error=error)
                self.cache.clear()
                temp.cleanup()

    def stop(self):
        with self.lock:
            if self.lab.job.get("running"):
                self.lab.post("stop", {})
            if self.busy() and self.job["task"] == "train":
                self.stop_file.touch()
                self.job["stopping"] = True
            return {"ok": True}
