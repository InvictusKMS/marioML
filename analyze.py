"""Render and verify per-frame neural decisions for a recorded episode."""

import argparse
import csv
import json
import subprocess
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
import numpy as np

from mario_ai.config import ROOT
from mario_ai.models.pixel import (
    BUTTONS,
    HIDDEN,
    SIZE,
    STACK,
    PixelCNN,
    contribution_parts,
)
from mario_ai.training.evolution import leaders
from mario_ai.training.session import FPS, directory, read_history
from mario_ai.visualization import Dashboard


def find_video(path: Path) -> Path:
    if path.is_file():
        return path
    for ext in ("mkv", "mp4"):
        if (path / f"run.{ext}").is_file():
            return path / f"run.{ext}"
    raise FileNotFoundError(f"В папке {path} нет run.mkv или run.mp4.")


def frame_stacks(video):
    history = deque(maxlen=STACK)
    while True:
        ok, frame = video.read()
        if not ok:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != (SIZE, SIZE):
            gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        history.append(gray)
        while len(history) < STACK:
            history.appendleft(gray)
        yield np.stack(history)


@contextmanager
def encoder(path: Path, fps: float):
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        finally:
            process.stdin.close()
    if process.returncode:
        raise RuntimeError(f"FFmpeg завершился с кодом {process.returncode}")


def effects(net, outgoing):
    """Percentage point change compared with removing one hidden unit."""
    logits = (
        outgoing.astype(float).sum(axis=1, keepdims=True)
        + net.params["buttons.bias"][:, None]
    )

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -80, 80)))

    return 100 * (sigmoid(logits) - sigmoid(logits - outgoing))


def verify(samples, frame, scores):
    if frame > len(samples):
        raise ValueError("В записи больше кадров, чем решений сети.")
    sample = samples[frame - 1]
    recorded = np.array([float(sample[b + "_pct"]) / 100 for b in BUTTONS])
    pressed = [int(sample[b]) for b in BUTTONS]
    if (
        int(sample["frame"]) != frame
        or not np.allclose(recorded, scores, rtol=0, atol=1e-5)
        or not np.array_equal(scores >= 0.5, pressed)
    ):
        raise ValueError(
            f"Кадр {frame} не совпал с решением сети. Проверьте файл весов и видео."
        )
    return int(sample["distance_px"])


def analyze(source: Path, out: Path, weights: Path, *, epoch=None):
    if source.resolve() in {
        (out / f).resolve() for f in ("analysis.mp4", "predictions.csv")
    }:
        raise ValueError(
            "Укажите другую папку для результата, чтобы сохранить исходник."
        )
    if (
        epoch is None
        and (out / "weights.npz").exists()
        and (out / "samples.csv").exists()
    ):
        raise ValueError(
            "Для отдельного прогноза укажите --out за пределами записанной эпохи."
        )
    net = PixelCNN.load(weights)
    out.mkdir(parents=True, exist_ok=True)
    if epoch is not None:
        with (source.parent / "samples.csv").open(encoding="utf-8", newline="") as f:
            samples = list(csv.DictReader(f))
        summary = json.loads(
            (source.parent / "summary.json").read_text(encoding="utf-8")
        )
        if summary["epoch"] != epoch or summary["frames"] != len(samples):
            raise ValueError("Итог эпохи не совпал с журналом нажатий.")
    video = cv2.VideoCapture(str(source))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 240 or (epoch is not None and abs(fps - FPS) > 0.01):
            raise ValueError("Не удалось открыть запись с нужной частотой кадров.")
        view = Dashboard(fps, epoch)
        count = 0
        with TemporaryDirectory(dir=out) as tmp:
            movie = Path(tmp) / "analysis.mp4"
            table = Path(tmp) / "predictions.csv"
            with (
                table.open("w", newline="", encoding="utf-8") as file,
                encoder(movie, fps) as pipe,
            ):
                writer = csv.writer(file)
                units = [f"n{i + 1:02d}" for i in range(HIDDEN)]
                writer.writerow(
                    [
                        "frame",
                        "video_s",
                        *[b + "_pct" for b in BUTTONS],
                        *BUTTONS,
                        *units,
                        *[f"{b}_{n}_pp" for b in BUTTONS for n in units],
                    ]
                )
                for count, pixels in enumerate(frame_stacks(video), 1):
                    maps, hidden, scores = net.trace(pixels)
                    distance = (
                        verify(samples, count, scores) if epoch is not None else None
                    )
                    incoming, outgoing = contribution_parts(net, maps, hidden)
                    deltas = effects(net, outgoing)
                    image = view.draw(
                        count,
                        pixels,
                        maps,
                        hidden,
                        scores,
                        incoming,
                        outgoing,
                        deltas,
                        distance,
                    )
                    pipe.write(image.tobytes())
                    writer.writerow(
                        [
                            count,
                            f"{(count - 1) / fps:.6f}",
                            *[f"{float(s) * 100:.6f}" for s in scores],
                            *(scores >= 0.5).astype(int),
                            *hidden,
                            *deltas.ravel().round(6),
                        ]
                    )
            if not count or (epoch is not None and count != len(samples)):
                raise ValueError("Нет кадров или запись неполная.")
            movie.replace(out / movie.name)
            table.replace(out / table.name)
        return count
    finally:
        video.release()


def analyze_epoch(root, epoch, out=None):
    folder = directory(root, epoch)
    if not folder.is_dir():
        raise FileNotFoundError(f"Нет записи эпохи {epoch} в {root}.")
    if out and out.resolve() != folder.resolve() and (out / "samples.csv").exists():
        raise ValueError("Укажите отдельную папку вывода за пределами другой записи.")
    return analyze(
        folder / "run.mkv", out or folder, folder / "weights.npz", epoch=epoch
    )


def main():
    p = argparse.ArgumentParser(
        description="Видео решений сети. По умолчанию выбирается лидер."
    )
    p.add_argument("--epoch", type=int, help="Номер попытки")
    p.add_argument(
        "--training",
        type=Path,
        default=ROOT / "logs" / "training",
        help="Папка эксперимента",
    )
    p.add_argument(
        "run", nargs="?", type=Path, help="Отдельный прогноз по записи ручного забега"
    )
    p.add_argument("--weights", type=Path, help="Веса NPZ для отдельного прогноза")
    p.add_argument("--out", type=Path, help="Папка для analysis.mp4 и predictions.csv")
    args = p.parse_args()
    if args.weights and (not args.run or args.epoch is not None):
        p.error("Задайте либо номер эпохи, либо файл весов для отдельной записи.")
    try:
        epoch = args.epoch
        if epoch is None and not args.weights:
            rows = read_history(args.training)
            if not rows:
                raise ValueError(
                    "Нет завершённых эпох. Сначала запустите python train.py."
                )
            epoch = leaders(rows)[0]["epoch"]
        if args.run:
            source = find_video(args.run)
            out = args.out or source.parent
            weights = args.weights or directory(args.training, epoch) / "weights.npz"
            count = analyze(source, out, weights)
        else:
            out = args.out or directory(args.training, epoch)
            count = analyze_epoch(args.training, epoch, out)
        print(f"Готово. Кадров — {count}. Видео — {out / 'analysis.mp4'}")
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        p.exit(1, f"Ошибка анализа — {exc}\n")


if __name__ == "__main__":
    main()
