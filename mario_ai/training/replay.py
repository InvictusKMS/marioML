"""Reproduce a saved controller log in the user's emulator at native frame rate."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from mario_ai.models.pixel import PixelCNN
from mario_ai.strip import HEIGHT, WIDTH, decision_strip
from mario_ai.training.session import directory, level_folder
from mario_ai.training.storage import retry_locked
from mario_ai.video import encoder, frame_stacks, recorded_buttons, verify


def read_decisions(samples, row):
    """Never publish a different trajectory under the original winner's name."""
    with samples.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        # Original training logs named both the Y coordinate and the Y button
        # "y". Rename the coordinate pair before DictReader discards the first.
        fields = reader.fieldnames or []
        if fields[2:4] == ["x", "y"] and fields.count("y") == 2:
            fields[2:4] = ["x_px", "y_px"]
        decisions = list(reader)
    if not decisions or len(decisions) != row["frames"]:
        raise ValueError(f"Неполный журнал нажатий в {samples}.")
    return decisions


def _emit_run(game, folder, run, pipe, net, width, height, index, total):
    decisions = read_decisions(folder / "samples.csv", run)
    _, state = game.reset()
    count = 0
    video = None
    if net is not None:
        video = cv2.VideoCapture(str(folder / "run.mkv"))
        stacks = frame_stacks(video)
        body = np.zeros((height, WIDTH, 3), np.uint8)

    def write_frame(rgb):
        nonlocal count
        if rgb.shape[:2] != (height, width):
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_NEAREST)
        if net is None:
            pipe.write(rgb.tobytes())
        else:
            body[:, :width] = rgb
            pipe.write(strip)
            pipe.write(memoryview(body))
        count += 1

    try:
        for i, sample in enumerate(decisions, 1):
            error = f"Повтор разошёлся с журналом на шаге {i}. Проверьте игру, сохранение и ядро."
            if (
                int(sample["frame"]) != i
                or (int(sample["x_px"]), int(sample["y_px"])) != (state.x, state.y)
                or any(
                    int(sample[name]) != getattr(state, name)
                    for name in ("mode", "room", "lives", "coins")
                )
            ):
                raise ValueError(error)
            keys = [sample.get(b) for b in recorded_buttons(sample)]
            if any(key not in ("0", "1") for key in keys):
                raise ValueError(f"Некорректные кнопки на шаге {i}.")
            if net is not None:
                inputs = next(stacks, None)
                if inputs is None:
                    raise ValueError("Не хватает кадров в run.mkv для схемы сети.")
                _, hidden, scores = net.trace(inputs)
                verify(decisions, i, scores)
                strip = decision_strip(net, hidden, scores, index, total).tobytes()
            _, state = game.step([key == "1" for key in keys], on_frame=write_frame)
            expected = run["reason"] if i == len(decisions) else ""
            if (
                state.x != int(sample["next_x"])
                or state.y != int(sample["next_y"])
                or sample["event"] != expected
                or state.finish_reason
                != (None if expected in ("", "stalled", "timeout") else expected)
            ):
                raise ValueError(error)
    finally:
        if video is not None:
            video.release()
    return count


def replay(game, samples, row, target):
    """Recreate every level in order with the exact policy that earned the score."""
    base = samples.parent
    weights = base / "weights.npz"
    net = PixelCNN.load(weights) if weights.is_file() else None
    if net is None:
        print("Нет весов для схемы. Записываю только игру.")
    runs = row.get("runs", [row])
    if "runs" in row:
        game.select_level(0)
    game.reset()
    height, width, _ = game.color_frame().shape
    fps = 50 if game.pal else 60
    count = 0
    with encoder(
        target,
        fps,
        native_size=(width, height),
        strip_size=(WIDTH, HEIGHT) if net else None,
    ) as pipe:
        for index, run in enumerate(runs):
            if "runs" in row:
                game.select_level(index)
            count += _emit_run(
                game,
                level_folder(base, index),
                run,
                pipe,
                net,
                width,
                height,
                index,
                len(runs),
            )
    if not count or not target.stat().st_size:
        raise RuntimeError("Эмулятор не записал кадры.")
    return {
        "video_frames": count,
        "fps": fps,
        "native_size": [width, height],
        "decisions": net is not None,
    }


def current_movie(root: Path, winner):
    """Only return a cached movie that belongs to this completed winning run."""
    try:
        info = json.loads((root / "best.json").read_text(encoding="utf-8"))
        if not isinstance(info, dict) or any(
            info.get(k) != v for k, v in winner.items()
        ):
            return None
        if (
            not info.get("decisions")
            and (directory(root, winner["epoch"]) / "weights.npz").is_file()
        ):
            return None
        path = root / info["video"]
        if path not in (root / "best.mp4", root / f"best_{winner['epoch']:04d}.mp4"):
            return None
        if path.stat().st_size == info["bytes"]:
            return path
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def export_best(game, root: Path, winner, *, force=False):
    epoch = winner["epoch"]
    print(
        f"Лидер №{epoch}  |  {winner['distance_px']} px  |  {winner['elapsed_s']:.2f} с",
        flush=True,
    )
    if not force and (existing := current_movie(root, winner)):
        print("Цветное видео —", existing)
        return existing
    samples = directory(root, epoch) / "samples.csv"
    print("Записываю цветной повтор из Snes9x…", flush=True)
    with TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as tmp:
        movie = Path(tmp) / "best.mp4"
        video_info = replay(game, samples, winner, movie)
        destination = root / movie.name
        try:
            retry_locked(movie.replace, destination)
        except PermissionError:
            # A player may still be watching the previous record on Windows.
            destination = root / f"best_{epoch:04d}.mp4"
            retry_locked(movie.replace, destination)
            print("best.mp4 занят. Новый рекорд сохранён отдельно.")
        print("Цветное видео —", destination, flush=True)
        info = {
            **winner,
            **video_info,
            "video": destination.name,
            "bytes": destination.stat().st_size,
        }
        metadata = Path(tmp) / "best.json"
        metadata.write_text(json.dumps(info, indent=2), encoding="utf-8")
        retry_locked(metadata.replace, root / metadata.name)
    return destination
