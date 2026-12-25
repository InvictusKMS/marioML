"""Shared silent H.264 output for game replays and policy visualizations."""

import subprocess
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from mario_ai.models.pixel import BUTTONS, LEGACY_BUTTONS, SIZE, STACK, select_buttons


@contextmanager
def encoder(path: Path, fps: float, *, native_size=None, strip_size=None):
    """Encode RGB frames. Raw console output gets a sharp 4:3 viewport."""
    import imageio_ffmpeg

    width, height = native_size or (1920, 1080)
    scaling = []
    if strip_size:
        # Send the strip above the small unscaled framebuffer. FFmpeg scales
        # only the game, retaining sharp edges and avoiding a full HD pipe.
        sw, sh = strip_size
        scaling = [
            "-filter_complex",
            (
                f"split=2[head][body];[head]crop={sw}:{sh}:0:0[top];"
                f"[body]crop={width}:{height}:0:{sh},scale={sw}:{1080 - sh}:flags=neighbor[game];"
                "[top][game]vstack=inputs=2,setsar=1,pad=1920:1080:(ow-iw)/2:0:black"
            ),
        ]
        width, height = sw, sh + height
    elif native_size:
        scaling = [
            "-vf",
            "scale=1440:1080:flags=neighbor,setsar=1,pad=1920:1080:240:0:black",
        ]
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        *scaling,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "14" if native_size else "17",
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


def recorded_buttons(sample):
    return BUTTONS if "left" in sample or "left_pct" in sample else LEGACY_BUTTONS


def verify(samples, frame, scores):
    if frame > len(samples):
        raise ValueError("В записи больше кадров, чем решений сети.")
    sample = samples[frame - 1]
    buttons = recorded_buttons(sample)
    if len(buttons) != len(scores) or any(
        b not in sample or b + "_pct" not in sample for b in buttons
    ):
        raise ValueError(f"Кадр {frame} — набор кнопок не совпал с моделью.")
    recorded = np.array([float(sample[b + "_pct"]) / 100 for b in buttons])
    pressed = [int(sample[b]) for b in buttons]
    if (
        int(sample["frame"]) != frame
        or not np.allclose(recorded, scores, rtol=0, atol=1e-5)
        or not np.array_equal(select_buttons(scores), pressed)
    ):
        raise ValueError(
            f"Кадр {frame} не совпал с решением сети. Проверьте файл весов и видео."
        )
    return int(sample["distance_px"])
