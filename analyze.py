"""Render a pixel-only policy over a recorded run, or let it play the robot demo."""

import argparse
import csv
import subprocess
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from mario_ai.config import ROOT
from mario_ai.models.pixel import BUTTONS, DEMO_WEIGHTS, SIZE, STACK, PixelCNN
from mario_ai.training.robot import Track
from mario_ai.visualization import Dashboard


def find_video(path: Path) -> Path:
    if path.is_file():
        return path
    for ext in ("mkv", "mp4"):
        if (path / f"run.{ext}").is_file():
            return path / f"run.{ext}"
    raise FileNotFoundError(f"В папке {path} нет run.mkv или run.mp4.")


def latest_run(root: Path) -> Path:
    videos = [p for ext in ("mkv", "mp4") for p in root.glob(f"*/run.{ext}")]
    if not videos:
        raise FileNotFoundError(
            "Нет записанных забегов. Для примера запустите python analyze.py --demo"
        )
    return max(videos, key=lambda p: p.stat().st_mtime_ns)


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


@torch.inference_mode()
def analyze(source: Path | None, out: Path, weights: Path = DEMO_WEIGHTS) -> int:
    net = PixelCNN.load(weights)
    out.mkdir(parents=True, exist_ok=True)
    if source and source.resolve() in {
        (out / f).resolve() for f in ("analysis.mp4", "predictions.csv")
    }:
        raise ValueError(
            "Укажите другую папку для результата, чтобы сохранить исходник."
        )
    demo = Track(7, 1) if source is None else None
    video = cv2.VideoCapture(str(source)) if source else None
    try:
        fps = video.get(cv2.CAP_PROP_FPS) if video else 30.0
        if not 0 < fps <= 240:
            raise ValueError("Не удалось открыть исходное видео или прочитать FPS.")
        stacks = frame_stacks(video) if video else None
        view = Dashboard(net, fps, demo is not None, weights == DEMO_WEIGHTS)
        count = 0
        with TemporaryDirectory(dir=out) as tmp:
            movie = Path(tmp) / "analysis.mp4"
            table = Path(tmp) / "predictions.csv"
            with (
                table.open("w", newline="", encoding="utf-8") as file,
                encoder(movie, fps) as pipe,
            ):
                writer = csv.writer(file)
                writer.writerow(
                    ["frame", "video_s", *[f"{b}_pct" for b in BUTTONS], *BUTTONS]
                )
                while True:
                    if demo is not None:
                        if demo.done[0]:
                            break
                        pixels = demo.pixels[0]
                    else:
                        pixels = next(stacks, None)
                        if pixels is None:
                            break
                    maps, hidden, logits = net.trace(torch.from_numpy(pixels[None]))
                    scores = logits.sigmoid()[0].numpy()
                    pressed = scores >= 0.5
                    frame = view.draw(
                        count, pixels, maps[0].numpy(), hidden[0].numpy(), scores
                    )
                    pipe.write(frame.tobytes())
                    writer.writerow(
                        [
                            count + 1,
                            f"{count / fps:.6f}",
                            *[f"{s * 100:.6f}" for s in scores],
                            *pressed.astype(int),
                        ]
                    )
                    count += 1
                    if demo is not None:
                        demo.step(pressed[None])
                    if count % 150 == 0:
                        print(f"Обработано кадров — {count}", flush=True)
            if not count:
                raise ValueError("В записи нет доступных кадров.")
            movie.replace(out / movie.name)
            table.replace(out / table.name)
        return count
    finally:
        if video is not None:
            video.release()


def main():
    parser = argparse.ArgumentParser(description="Разбор покадровых решений CNN")
    parser.add_argument(
        "run",
        nargs="?",
        type=Path,
        help="Видео или папка забега. По умолчанию берётся последняя запись.",
    )
    parser.add_argument(
        "--demo", action="store_true", help="Запустить сеть на учебной трассе с роботом"
    )
    parser.add_argument(
        "--out", type=Path, help="Папка для analysis.mp4 и predictions.csv"
    )
    parser.add_argument(
        "--weights", type=Path, default=DEMO_WEIGHTS, help="Веса PixelCNN в формате NPZ"
    )
    args = parser.parse_args()
    if args.demo and args.run:
        parser.error("Выберите --demo или путь к записи.")
    torch.set_num_threads(1)
    try:
        source = (
            None
            if args.demo
            else (find_video(args.run) if args.run else latest_run(ROOT / "logs"))
        )
        out = args.out or (ROOT / "logs" / "demo" if args.demo else source.parent)
        print("Входные кадры —", source or "учебная трасса")
        count = analyze(source, out, args.weights)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        parser.exit(1, f"Ошибка анализа — {exc}\n")
    print(f"Готово. Кадров — {count}. Видео — {out / 'analysis.mp4'}")


if __name__ == "__main__":
    main()
