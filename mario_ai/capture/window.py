"""Windows client coordinates, excluding the emulator's menu and frame."""

import win32gui


def find_window(title: str) -> int:
    windows = []

    def collect(hwnd, _):
        if (
            win32gui.IsWindowVisible(hwnd)
            and win32gui.GetClassName(hwnd) == "Snes9x: WndClass"
            and title.casefold() in win32gui.GetWindowText(hwnd).casefold()
        ):
            windows.append(hwnd)

    win32gui.EnumWindows(collect, None)
    if not windows:
        raise RuntimeError(f"Откройте Super Mario World в {title} и повторите запуск.")
    if len(windows) > 1:
        raise RuntimeError("Открыто несколько окон Snes9x. Оставьте одно окно игры.")
    return windows[0]


def window_bbox(hwnd: int) -> dict | None:
    if win32gui.IsIconic(hwnd) or win32gui.GetForegroundWindow() != hwnd:
        return None
    _, _, width, height = win32gui.GetClientRect(hwnd)
    if width <= 0 or height <= 0:
        return None
    left, top = win32gui.ClientToScreen(hwnd, (0, 0))
    return {"left": left, "top": top, "width": width, "height": height}
