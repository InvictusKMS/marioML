"""Shared silent H.264 output for game replays and policy visualizations."""

import subprocess
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def encoder(path: Path, fps: float, *, native_size=None):
    """Encode RGB frames. Raw console output gets a sharp 4:3 viewport."""
    import imageio_ffmpeg

    width, height = native_size or (1920, 1080)
    scaling = []
    if native_size:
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
