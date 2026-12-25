"""Keep fitness, frames, weights and controller decisions aligned across restarts."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from mario_ai.models.pixel import BUTTONS, SIZE, STACK, PixelCNN
from mario_ai.perception.tracking import DistanceTracker
from mario_ai.training.evolution import candidate, fitness, leaders
from mario_ai.training.storage import prepare_destination, publish_attempt, retry_locked

FPS = 30


def directory(root: Path, epoch: int):
    return root / f"epoch_{epoch:04d}"


def read_history(root: Path):
    rows = []
    for path in sorted(
        root.glob("epoch_*/summary.json"), key=lambda p: int(p.parent.name[6:])
    ):
        row = json.loads(path.read_text(encoding="utf-8"))
        if (
            row["epoch"] != len(rows) + 1
            or directory(root, row["epoch"]) != path.parent
        ):
            raise ValueError("Нарушена нумерация эпох. Проверьте папку эксперимента.")
        rows.append(row)
    return rows


def save_history(root, rows):
    try:
        _write_history(root, rows)
    except PermissionError:
        # This CSV is a derived index. A locked spreadsheet must not stop play.
        print("Закройте history.csv для обновления таблицы. Забеги сохранены.")


def _write_history(root, rows):
    tmp = root / "history.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as file:
        table = csv.DictWriter(file, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    tmp.replace(root / "history.csv")


def episode(game, net, folder, limit, stall):
    image, state = game.reset()
    stack = np.repeat(image[None], STACK, axis=0)
    tracker = DistanceTracker()
    tracker.update(state, 0)
    last_gain = 0
    reason = "timeout"
    video = cv2.VideoWriter(
        str(folder / "run.mkv"),
        cv2.CAP_FFMPEG,
        cv2.VideoWriter_fourcc(*"FFV1"),
        FPS,
        (SIZE, SIZE),
        False,
    )
    try:
        if not video.isOpened():
            raise OSError(
                "Не удалось создать видео FFV1. Проверьте OpenCV и свободное место."
            )
        with (folder / "samples.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "frame",
                    "video_s",
                    "x_px",
                    "y_px",
                    "lives",
                    "coins",
                    "mode",
                    "room",
                    *[f"{b}_pct" for b in BUTTONS],
                    *BUTTONS,
                    "next_x",
                    "next_y",
                    "progress_px",
                    "distance_px",
                    "path_px",
                    "event",
                ]
            )
            for step in range(1, limit * FPS + 1):
                # Store the observation used for this exact decision, before input.
                video.write(stack[-1])
                _, _, scores = net.trace(stack)
                actions = scores >= 0.5
                image, after = game.step(actions)
                old = tracker.distance
                tracker.update(after, step / FPS)
                if tracker.distance > old or not after.in_level:
                    last_gain = step
                event = after.finish_reason
                if not event and step - last_gain >= stall * FPS:
                    event = "stalled"
                if not event and step == limit * FPS:
                    event = "timeout"
                writer.writerow(
                    [
                        step,
                        round((step - 1) / FPS, 6),
                        state.x,
                        state.y,
                        state.lives,
                        state.coins,
                        state.mode,
                        state.room,
                        *[round(float(s) * 100, 6) for s in scores],
                        *actions.astype(int),
                        after.x,
                        after.y,
                        tracker.progress,
                        tracker.distance,
                        tracker.path,
                        event or "",
                    ]
                )
                if event:
                    reason = event
                    break
                stack[:-1] = stack[1:]
                stack[-1] = image
                state = after
    finally:
        video.release()
    # Do not commit a truncated run after an encoder/disk error.
    probe = cv2.VideoCapture(str(folder / "run.mkv"))
    try:
        if not probe.isOpened() or int(probe.get(cv2.CAP_PROP_FRAME_COUNT)) != step:
            raise OSError("Запись неполная. Проверьте свободное место на диске.")
    finally:
        probe.release()
    return {
        "distance_px": tracker.distance,
        "progress_px": tracker.progress,
        "path_px": tracker.path,
        "elapsed_s": round(step / FPS, 4),
        "frames": step,
        "reason": reason,
        "died": reason == "death",
        "fitness": round(fitness(tracker.distance, step / FPS, reason), 6),
        "skipped_jumps": tracker.skipped_jumps,
    }


def train(game, root, epochs, config, *, on_leader=None):
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "experiment.json"
    if metadata.exists() and any(root.glob("epoch_*")):
        if json.loads(metadata.read_text(encoding="utf-8")) != config:
            raise ValueError(
                "Состояние, игра, ядро или настройки изменились. Укажите новую папку --out."
            )
    else:
        if any(root.glob("epoch_*")):
            raise ValueError("Нет experiment.json. Выберите другую папку --out.")
        tmp_config = root / "experiment.tmp"
        tmp_config.write_text(json.dumps(config, indent=2), encoding="utf-8")
        retry_locked(tmp_config.replace, metadata)
    rows = read_history(root)

    def load(i):
        return PixelCNN.load(directory(root, i) / "weights.npz")

    if rows:
        save_history(root, rows)
        if on_leader:
            on_leader(leaders(rows)[0])
    for i in range(len(rows) + 1, epochs + 1):
        dest = directory(root, i)
        prepare_destination(dest)
        net, parents, sigma = candidate(i, config["seed"], rows, load)
        with TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp) / "attempt"
            folder.mkdir()
            net.save(folder / "weights.npz")
            metrics = episode(game, net, folder, config["limit"], config["stall"])
            row = {
                "epoch": i,
                **metrics,
                "parent_a": parents[0] if parents else None,
                "parent_b": parents[1] if parents else None,
                "sigma": sigma,
            }
            (folder / "summary.json").write_text(
                json.dumps(row, indent=2), encoding="utf-8"
            )
            publish_attempt(folder, dest)
        rows.append(row)
        save_history(root, rows)
        winner = leaders(rows)[0]
        print(
            f"Эпоха {i}/{epochs}  |  {row['distance_px']} px  |  {row['elapsed_s']:.2f} с  |  {row['reason']}  |  оценка {row['fitness']:.2f}  |  лидер №{winner['epoch']}",
            flush=True,
        )
        if on_leader and winner["epoch"] == i:
            on_leader(winner)
    return rows
