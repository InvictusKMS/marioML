"""Keep fitness, frames, weights and controller decisions aligned across restarts."""

import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from mario_ai.models.pixel import SIZE, STACK, PixelCNN, select_buttons
from mario_ai.perception.tracking import DistanceTracker, Pickups
from mario_ai.training.evolution import (
    BERRY_REWARD,
    COIN_REWARD,
    candidate,
    fitness,
    leaders,
)
from mario_ai.training.storage import prepare_destination, publish_attempt, retry_locked

FPS = 30


def directory(root: Path, epoch: int):
    return root / f"epoch_{epoch:04d}"


def _run_fitness(run):
    return round(
        fitness(
            run["distance_px"],
            run["frames"] / FPS,
            run["reason"],
            run.get("pickup_reward", 0),
        ),
        6,
    )


def _series_fitness(runs):
    scores = [r["fitness"] for r in runs]
    return round(0.75 * sum(scores) / len(scores) + 0.25 * min(scores), 6)


def read_history(root: Path, *, previous=()):
    # Published epochs are immutable. The local dashboard can reuse a verified prefix.
    rows = list(previous)
    if previous:
        paths = []
        while (
            file := directory(root, len(rows) + len(paths) + 1) / "summary.json"
        ).is_file():
            paths.append(file)
    else:
        paths = sorted(
            root.glob("epoch_*/summary.json"), key=lambda p: int(p.parent.name[6:])
        )
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        if (
            row["epoch"] != len(rows) + 1
            or directory(root, row["epoch"]) != path.parent
        ):
            raise ValueError("Нарушена нумерация эпох. Проверьте папку эксперимента.")
        # Use the current finish bonus for selection and reporting, without
        # rewriting the original summaries or changing recorded pickup rewards.
        for run in row.get("runs", [row]):
            if run["reason"] == "goal":
                run["fitness"] = _run_fitness(run)
        if "runs" in row:
            row["fitness"] = _series_fitness(row["runs"])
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
        fields = list(dict.fromkeys(k for row in rows for k in row if k != "runs"))
        table = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        table.writeheader()
        table.writerows(rows)
    tmp.replace(root / "history.csv")


def episode(
    game, net, folder, limit, stall, coin_reward=COIN_REWARD, berry_reward=BERRY_REWARD
):
    pickups = Pickups()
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
                    *[f"{b}_pct" for b in net.buttons],
                    *net.buttons,
                    "next_x",
                    "next_y",
                    "progress_px",
                    "distance_px",
                    "path_px",
                    "event",
                    "coins_gained",
                    "berries_eaten",
                    "pickup_reward",
                ]
            )
            for step in range(1, limit * FPS + 1):
                # Store the observation used for this exact decision, before input.
                video.write(stack[-1])
                _, _, scores = net.trace(stack)
                actions = select_buttons(scores)
                image, after = game.step(actions)
                pickups.update(state, after)
                reward = pickups.coins * coin_reward + pickups.berries * berry_reward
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
                        pickups.coins,
                        pickups.berries,
                        reward,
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
    run = {
        "distance_px": tracker.distance,
        "progress_px": tracker.progress,
        "path_px": tracker.path,
        "elapsed_s": round(step / FPS, 4),
        "frames": step,
        "reason": reason,
        "died": reason == "death",
        "coins_gained": pickups.coins,
        "berries_eaten": pickups.berries,
        "pickup_reward": reward,
        "skipped_jumps": tracker.skipped_jumps,
    }
    run["fitness"] = _run_fitness(run)
    return run


def level_folder(folder, index):
    # Keep the first run at the familiar location for single-level tools.
    return folder if index == 0 else folder / f"level_{index + 1:02d}"


def evaluate(game, net, folder, config):
    legacy = config.get("version") == 1
    rewards = (
        (0, 0)
        if legacy
        else (
            config.get("coin_reward", COIN_REWARD),
            config.get("berry_reward", BERRY_REWARD),
        )
    )
    levels = config.get("levels", [])
    if not levels:
        return episode(game, net, folder, config["limit"], config["stall"], *rewards)
    runs = []
    for index, level in enumerate(levels):
        game.select_level(index)
        target = level_folder(folder, index)
        target.mkdir(exist_ok=True)
        result = episode(game, net, target, config["limit"], config["stall"], *rewards)
        runs.append({"name": level["name"], **result})
    goals = sum(r["reason"] == "goal" for r in runs)
    totals = {
        key: sum(r[key] for r in runs)
        for key in (
            "frames",
            "distance_px",
            "path_px",
            "progress_px",
            "skipped_jumps",
            "coins_gained",
            "berries_eaten",
            "pickup_reward",
        )
    }
    return {
        **totals,
        "elapsed_s": round(sum(r["elapsed_s"] for r in runs), 4),
        "reason": "goal" if goals == len(runs) else "series",
        "goals": goals,
        "died": any(r["died"] for r in runs),
        "fitness": _series_fitness(runs),
        "runs": runs,
    }


def leader_weights(root):
    rows = read_history(root)
    if not rows:
        raise ValueError(f"Нет завершённых эпох в {root}.")
    return directory(root, leaders(rows)[0]["epoch"]) / "weights.npz"


def publish_weights(root, winner):
    # Even a headless --no-render training run exports a portable checkpoint.
    try:
        with TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "best.npz"
            shutil.copyfile(directory(root, winner["epoch"]) / "weights.npz", path)
            retry_locked(path.replace, root / path.name)
    except OSError as exc:
        print(f"Не удалось обновить best.npz — {exc}. Веса есть в папке эпохи.")


def train(game, root, epochs, config, *, on_leader=None, initial=None, stop_file=None):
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
        publish_weights(root, leaders(rows)[0])
        if on_leader:
            on_leader(leaders(rows)[0])
    for i in range(len(rows) + 1, epochs + 1):
        if stop_file and stop_file.exists():
            print("Остановка между эпохами.", flush=True)
            break
        dest = directory(root, i)
        prepare_destination(dest)
        warm = bool(config.get("init_sha256"))
        if i == 1 and warm:
            if initial is None:
                raise ValueError(
                    "Для первой эпохи повторите --from-training или --weights."
                )
            net, parents, sigma = PixelCNN.load(initial).with_left(), [], 0.0
        else:
            net, parents, sigma = candidate(i, config["seed"], rows, load, warm=warm)
        with TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp) / "attempt"
            folder.mkdir()
            net.save(folder / "weights.npz")
            metrics = evaluate(game, net, folder, config)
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
        result = (
            f"финишей {row['goals']}/{len(row['runs'])}"
            if "runs" in row
            else row["reason"]
        )
        print(
            f"Эпоха {i}/{epochs}  |  {row['distance_px']} px  |  {row['elapsed_s']:.2f} с  |  {result}  |  монет {row['coins_gained']}, ягод {row['berries_eaten']}  |  оценка {row['fitness']:.2f}  |  лидер №{winner['epoch']}",
            flush=True,
        )
        if winner["epoch"] == i:
            publish_weights(root, winner)
            if on_leader:
                on_leader(winner)
    return rows
