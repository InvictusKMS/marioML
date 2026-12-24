"""One directory per attempt, with telemetry, video and the latest frame stack."""

import csv
import json
import sys
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from mario_ai.perception.tracking import DistanceTracker, GameState

VIDEO_CODECS = {"mkv": "FFV1", "mp4": "mp4v"}

REASONS = {
    "running": "Идёт запись",
    "death": "Марио погиб",
    "goal": "Финиш",
    "level_exit": "Выход из уровня",
    "stopped": "Запись остановлена",
    "window_closed": "Эмулятор закрыт",
    "error": "Запись прервана из-за ошибки",
}


def write_png(path: Path, image: np.ndarray):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Не удалось сохранить {path}")
    # Path supports Unicode Windows usernames, including Cyrillic.
    path.write_bytes(encoded.tobytes())


class RunLog:
    def __init__(self, root: Path, stack_size: int, now: float, fps: int, video: str):
        started = datetime.now().astimezone()
        self.started_at = started.isoformat(timespec="milliseconds")
        self.directory = root / started.strftime("%Y-%m-%d_%H-%M-%S_%f")
        self.frames_dir = self.directory / "frames"
        self.frames_dir.mkdir(parents=True)
        self.frames = deque(maxlen=stack_size)
        self.fps = fps
        self.codec = VIDEO_CODECS.get(video)
        self.video_path = self.directory / f"run.{video}" if self.codec else None
        self.writer: cv2.VideoWriter | None = None
        self.tracker = DistanceTracker()
        self.start = now
        self.elapsed = 0.0
        self.next_save = 1.0
        self.captures = 0
        self.samples = 0
        self.file = (self.directory / "samples.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self.csv = csv.writer(self.file)
        self.csv.writerow(
            [
                "elapsed_s",
                "frame",
                *(field.name for field in fields(GameState)),
                "dx_px",
                "progress_px",
                "distance_px",
                "path_px",
            ]
        )
        print(f"\nЗабег  {self.directory}")

    def _write_video(self, frame: np.ndarray):
        if self.video_path is None or self.codec is None:
            return
        try:
            if self.writer is None:
                height, width = frame.shape
                # FFmpeg silently crops odd dimensions in OpenCV.
                if width % 2 or height % 2:
                    raise ValueError("Для видео нужны чётные ширина и высота кадра.")
                self.writer = cv2.VideoWriter(
                    str(self.video_path),
                    cv2.CAP_FFMPEG,
                    cv2.VideoWriter_fourcc(*self.codec),
                    self.fps,
                    (width, height),
                    False,  # single-channel grayscale
                )
                if not self.writer.isOpened():
                    raise OSError(f"Не удалось открыть кодек {self.codec} для записи.")
            self.writer.write(frame)
        except (cv2.error, OSError, ValueError) as exc:
            # An unavailable codec should not cost the player the rest of the log.
            self.video_path = None
            print(f"\nЗапись видео отключена. {exc}", file=sys.stderr)

    def add(self, now: float, state: GameState, frame: np.ndarray | None):
        self.elapsed = now - self.start
        dx = self.tracker.update(state, self.elapsed)
        self.samples += 1
        if frame is not None:
            self.captures += 1
            self.frames.append((self.captures, frame))
            self._write_video(frame)
        self.csv.writerow(
            [
                f"{self.elapsed:.4f}",
                self.captures if frame is not None else "",
                *asdict(state).values(),
                dx,
                self.tracker.progress,
                self.tracker.distance,
                self.tracker.path,
            ]
        )
        if self.elapsed >= self.next_save and not state.finish_reason:
            self.save("running")
            self.next_save = self.elapsed + 1

    def save(self, reason: str):
        self.file.flush()
        # For very short attempts, pad the left side with the earliest observation.
        stack = list(self.frames)
        if stack:
            stack = [stack[0]] * (self.frames.maxlen - len(stack)) + stack
            for index, (_, frame) in enumerate(stack, 1):
                write_png(self.frames_dir / f"{index:02d}.png", frame)
            strip = np.hstack([frame for _, frame in stack])
            preview = cv2.resize(
                strip, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST
            )
            write_png(self.directory / "stack.png", preview)

        sample_hz = (self.samples - 1) / self.elapsed if self.elapsed else 0.0
        summary = {
            "started_at": self.started_at,
            "reason": reason,
            "died": reason == "death",
            "elapsed_s": round(self.elapsed, 4),
            "distance_px": self.tracker.distance,
            "progress_px": self.tracker.progress,
            "path_px": self.tracker.path,
            "skipped_jumps": self.tracker.skipped_jumps,
            "samples": self.samples,
            "sample_hz": round(sample_hz, 2),
            "frames_captured": self.captures,
            "video_file": self.video_path.name if self.video_path else None,
            "video_fps": self.fps if self.video_path else None,
            "frame_numbers": [number for number, _ in stack],
        }
        temp = self.directory / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.directory / "summary.json")
        print(
            f"\r  {self.elapsed:6.1f} с  |  Дистанция {self.tracker.distance:5d} px"
            f"  |  Путь {self.tracker.path:5d} px  |  {sample_hz:4.1f} Гц"
            f"  |  {REASONS[reason]}   ",
            end="" if reason == "running" else "\n",
            flush=True,
        )

    def _finish_video(self):
        if self.writer is None:
            return
        try:
            self.writer.release()
            if self.video_path and self.video_path.stat().st_size == 0:
                raise OSError("Файл видео пуст.")
        except (cv2.error, OSError) as exc:
            self.video_path = None
            print(f"\nНе удалось сохранить видео. {exc}", file=sys.stderr)

    def close(self, reason: str):
        if self.file.closed:
            return
        try:
            self._finish_video()
            self.save(reason)
            if self.video_path:
                print(f"Видео  {self.video_path}")
        finally:
            self.file.close()


def record(
    samples: Iterable[tuple[float, GameState, np.ndarray | None]],
    root: Path,
    stack_size: int,
    once: bool = False,
    *,
    fps: int = 30,
    video: str = "mkv",
):
    run = None
    waiting_for_exit = False
    reason = "window_closed"
    try:
        for now, state, frame in samples:
            if not state.in_level:
                waiting_for_exit = False
            if run is None:
                if (
                    waiting_for_exit
                    or not state.in_level
                    or state.finish_reason
                    or frame is None
                ):
                    continue
                run = RunLog(root, stack_size, now, fps, video)
            run.add(now, state, frame)
            if state.finish_reason:
                run.close(state.finish_reason)
                run = None
                if once:
                    return
                # Death and goal animations can last for many frames.
                waiting_for_exit = state.in_level
                print("Жду следующего входа в уровень…")
    except KeyboardInterrupt:
        reason = "stopped"
    except Exception:
        reason = "error"
        raise
    finally:
        if run is not None:
            run.close(reason)
