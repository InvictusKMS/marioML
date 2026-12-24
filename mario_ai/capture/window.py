import pygetwindow as gw

def find_window(title: str):
    wins = gw.getWindowsWithTitle(title)
    if not wins:
        raise RuntimeError(f"Окно '{title}' не найдено")
    return wins[0]


def window_bbox(win) -> dict:
    return {
        "left": win.left,
        "top": win.top,
        "width": win.width,
        "height": win.height,
    }