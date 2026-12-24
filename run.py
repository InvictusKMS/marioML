"""Launch the passive Super Mario World run recorder."""

import argparse
import sys
import time
from contextlib import closing
from pathlib import Path

import cv2
import yaml
from mss.exception import ScreenShotError

from mario_ai.capture.screen import ScreenCapturer
from mario_ai.config import ROOT, CaptureConfig, load_config
from mario_ai.recording import record


def samples(cfg: CaptureConfig, screen: ScreenCapturer, hwnd: int, read_state):
    import pywintypes
    import win32gui

    from mario_ai.capture.window import window_bbox

    period = 1 / cfg.fps
    deadline = time.perf_counter()
    while win32gui.IsWindow(hwnd):
        now = time.perf_counter()
        try:
            state = read_state()
            bbox = window_bbox(hwnd) if state.in_level else None
            frame = screen.grab(bbox) if bbox else None
        except (pywintypes.error, ScreenShotError):
            if not win32gui.IsWindow(hwnd):
                return
            raise
        yield now, state, frame
        deadline += period
        delay = deadline - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            deadline = time.perf_counter()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Запись ручных забегов Super Mario World"
    )
    parser.add_argument(
        "--once", action="store_true", help="Остановиться после первого забега"
    )
    parser.add_argument(
        "--logs", type=Path, default=ROOT / "logs", help="Папка для забегов"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        print("Для записи нужен 64-битный Python под Windows.", file=sys.stderr)
        return 1

    import pywintypes
    import win32gui

    from mario_ai.capture.snes9x import open_game
    from mario_ai.capture.window import find_window

    try:
        cfg = load_config(args.config).capture
        hwnd = find_window(cfg.window_title)
        print(f"Окно  {win32gui.GetWindowText(hwnd)}")
        print(
            "Переключитесь в игру и войдите в уровень. Для остановки нажмите Ctrl+C в консоли."
        )
        with closing(ScreenCapturer(cfg.frame_size)) as screen, open_game(hwnd) as read:
            record(
                samples(cfg, screen, hwnd, read), args.logs, cfg.frame_stack, args.once
            )
    except (
        OSError,
        RuntimeError,
        pywintypes.error,
        ScreenShotError,
        cv2.error,
        yaml.YAMLError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"Ошибка записи — {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
