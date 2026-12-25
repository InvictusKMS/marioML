"""Draw network activations and independent button scores in a full-HD frame."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mario_ai.models.pixel import BUTTONS, HIDDEN, MAPS, select_buttons

BG = (10, 15, 24)
PANEL = (18, 26, 40)
LINE = (43, 57, 76)
TEXT = (240, 246, 255)
MUTED = (164, 182, 205)
MINT = (67, 235, 192)
CORAL = (255, 135, 98)
ICE = (123, 187, 255)
LABELS = {"left": "Влево", "right": "Вправо", "y": "Бег", "b": "Прыжок"}
MAP_Y = np.arange(MAPS) * 96 + 202
UNIT_Y = np.arange(HIDDEN) * 64 + 186
OUT_Y = {"left": 215, "right": 425, "y": 635, "b": 845}
LEGACY_OUT_Y = {"right": 282, "y": 538, "b": 794}
MAP_X, MID_X, END_X = 798, 1090, 1410


@lru_cache(None)
def font(size, style):
    names = {
        "regular": ("segoeui.ttf", "OpenSans-Regular.ttf", "DejaVuSans.ttf"),
        "bold": ("segoeuib.ttf", "OpenSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
        "mono": ("consola.ttf", "DejaVuSansMono.ttf"),
    }
    for name in names[style]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError("Установите шрифты Segoe UI и Consolas или DejaVu Sans.")


def text(draw, x, y, value, size=24, color=TEXT, style="regular", anchor="lm"):
    draw.text(
        (int(x), int(y)), str(value), font=font(size, style), fill=color, anchor=anchor
    )


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def curve(x0, y0, x1, y1):
    t = np.linspace(0, 1, 40)
    y = y0 + (y1 - y0) * t * t * (3 - 2 * t)
    return np.round(np.column_stack((x0 + (x1 - x0) * t, y))).astype(np.int32)


def links(rgb, paths, values, limit):
    """Use the same visual scale for all edges entering a given layer."""
    power = np.abs(values)
    peak = max(float(power.max()), 0.001)
    # Paint the weakest edges first, so they never obscure a strong contribution.
    order = np.argsort(power.ravel())
    prominent = np.argsort(np.argsort(power, axis=1), axis=1) >= values.shape[1] - limit
    for row, col in zip(*np.unravel_index(order, values.shape)):
        v = values[row, col]
        if v == 0:
            continue
        strength = (abs(v) / peak) ** 0.65
        main = prominent[row, col]
        color = mix(
            PANEL, MINT if v > 0 else CORAL, strength if main else 0.2 * strength
        )
        cv2.polylines(
            rgb,
            [paths[row][col]],
            False,
            color,
            1 + int(4 * strength) if main else 1,
            cv2.LINE_AA,
        )


class Dashboard:
    """Draw the live traces over the actual observation. All colors are RGB."""

    def __init__(self, fps, epoch, buttons=BUTTONS):
        self.fps = fps
        self.epoch = epoch
        self.buttons = buttons
        layout = OUT_Y if buttons == BUTTONS else LEGACY_OUT_Y
        self.out_y = [layout[b] for b in buttons]
        self.left = [[curve(MAP_X + 28, y, MID_X, z) for y in MAP_Y] for z in UNIT_Y]
        self.right = [[curve(MID_X, y, END_X, z) for y in UNIT_Y] for z in self.out_y]
        # Gradually dim the image under the graph and at the top and bottom.
        x = np.interp(
            np.arange(1440), [0, 510, 750, 1350, 1439], [0.97, 0.95, 0.53, 0.36, 0.1]
        )
        y = np.interp(
            np.arange(1080),
            [0, 75, 190, 850, 1000, 1080],
            [0.1, 0.24, 1, 1, 0.15, 0.09],
        )
        self.mask = np.round(x[None, :] * y[:, None] * 255).astype("uint8")
        self.tint = np.round((1 - self.mask[:, :, None] / 255) * BG).astype("uint8")
        self.base = np.full((1080, 1920, 3), BG, np.uint8)

    def draw(
        self, frame, pixels, maps, hidden, scores, incoming, outgoing, deltas, distance
    ):
        gray = cv2.resize(pixels[-1], (1440, 1080), interpolation=cv2.INTER_NEAREST)
        gray = cv2.multiply(gray, self.mask, scale=1 / 255)
        background = self.base.copy()
        background[:, :1440] = cv2.add(
            self.tint, cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        )
        rgb = background.copy()
        links(rgb, self.left, incoming, 2)
        links(rgb, self.right, outgoing, 4)
        heat = np.clip(maps * (255 / max(float(maps.max()), 0.001)), 0, 255).astype(
            "uint8"
        )
        for tile, y in zip(heat, MAP_Y):
            tile = cv2.resize(tile, (56, 56), interpolation=cv2.INTER_NEAREST)
            rgb[y - 28 : y + 28, MAP_X - 28 : MAP_X + 28] = PANEL + tile[
                :, :, None
            ] / 255 * np.subtract(ICE, PANEL)
            cv2.rectangle(rgb, (MAP_X - 29, y - 29), (MAP_X + 29, y + 29), ICE, 1)
        for v, y in zip(hidden, UNIT_Y):
            center = MID_X, int(y)
            cv2.circle(rgb, center, 21, PANEL, -1, cv2.LINE_AA)
            cv2.circle(rgb, center, 21, ICE, 2, cv2.LINE_AA)
            cv2.circle(rgb, center, round(16 * abs(v)), ICE, -1, cv2.LINE_AA)
        pressed = select_buttons(scores)
        for active, y in zip(pressed, self.out_y, strict=True):
            color = MINT if active else MUTED
            cv2.line(rgb, (END_X, y), (1480, y), color, 2)
            cv2.circle(rgb, (END_X, y), 14, BG, -1, cv2.LINE_AA)
            cv2.circle(rgb, (END_X, y), 14, color, 3, cv2.LINE_AA)
            if active:
                cv2.circle(rgb, (END_X, y), 7, MINT, -1, cv2.LINE_AA)
        cv2.addWeighted(rgb, 0.82, background, 0.18, 0, dst=rgb)
        canvas = Image.fromarray(rgb)
        d = ImageDraw.Draw(canvas)
        # Frame navigation and telemetry are added only after inference.
        text(d, 45, 54, "marioML", 36, MINT, "bold")
        title = f"Эпоха {self.epoch:04d}" if self.epoch else "Прогноз по записи"
        text(d, 252, 54, title, 32, TEXT, "bold")
        text(d, 680, 54, f"{(frame - 1) / self.fps:05.2f} с", 28, TEXT, "mono")
        text(d, 880, 54, f"Кадр {frame:04d}", 24, MUTED, "mono")
        if distance is not None:
            text(d, 1365, 54, f"{distance} px", 32, TEXT, "mono", "rm")
        text(d, 1480, 54, "Управление", 31, TEXT, "bold")
        text(d, 1872, 54, f"{self.fps:g} FPS", 23, ICE, "mono", "rm")
        d.line((45, 104, 1875, 104), LINE, 2)
        for x, label in [(MAP_X, "Карты 7×7"), (MID_X, "Нейроны")]:
            text(d, x, 137, label, 22, TEXT, "bold", "mm")
        for j, y in enumerate(UNIT_Y):
            label = f"{j + 1:02d}"
            d.rounded_rectangle((MID_X - 72, y - 15, MID_X - 31, y + 15), 6, fill=PANEL)
            text(d, MID_X - 51, y, label, 19, TEXT, "mono", "mm")
        for i, y in enumerate(self.out_y):
            self.button(d, self.buttons[i], y, float(scores[i]), pressed[i], deltas[i])
            if y != max(self.out_y):
                offset = 114 if self.buttons == BUTTONS else 134
                d.line((1480, y + offset, 1870, y + offset), LINE, 2)
        for i, pixel in enumerate(pixels):
            x = 45 + 94 * i
            canvas.paste(Image.fromarray(pixel), (x, 948))
            d.rectangle(
                (x - 1, 947, x + 84, 1032), outline=MINT if i == 3 else MUTED, width=2
            )
        text(d, 437, 970, "4 × 84 × 84", 26, TEXT, "mono")
        text(d, 437, 1010, "Вход сети", 21, MUTED)
        for x, color, label in [(710, MINT, "Усиливает"), (959, CORAL, "Ослабляет")]:
            d.line((x, 970, x + 34, 970), color, 4)
            text(d, x + 49, 970, label, 23, TEXT)
        text(d, 710, 1010, "Толщина линии показывает силу вклада", 21, MUTED)
        text(d, 1480, 967, "Порог нажатия   50%", 23, TEXT, "bold")
        text(d, 1480, 1007, "Вклад нейрона в оценку, п. п.", 21, MUTED)
        return np.asarray(canvas)

    @staticmethod
    def button(d, button, y, score, active, delta):
        x = 1480
        color = MINT if active else MUTED
        d.rounded_rectangle(
            (x, y - 70, x + 70, y),
            radius=16,
            fill=MINT if active else PANEL,
            outline=color,
            width=2,
        )
        ink = BG if active else MUTED
        if button in ("right", "left"):
            tip, tail = (17, 30) if button == "left" else (53, 40)
            d.line((x + 17, y - 35, x + 52, y - 35), ink, 5)
            d.line([(x + tail, y - 48), (x + tip, y - 35), (x + tail, y - 22)], ink, 5)
        else:
            text(d, x + 35, y - 35, button.upper(), 36, ink, "bold", "mm")
        text(d, x + 88, y - 40, LABELS[button], 27, TEXT, "bold")
        text(d, 1874, y - 40, f"{score * 100:.1f}%", 33, color, "mono", "rm")
        d.rounded_rectangle((x, y + 27, x + 390, y + 39), 6, LINE)
        if score > 0.01:
            d.rounded_rectangle((x, y + 27, x + round(390 * score), y + 39), 6, color)
        d.line((x + 195, y + 21, x + 195, y + 45), TEXT, 2)
        for offset, idx, sign, col in [
            (0, delta.argmax(), 1, MINT),
            (205, delta.argmin(), -1, CORAL),
        ]:
            if sign * delta[idx] > 0.05:
                text(
                    d,
                    x + offset,
                    y + 77,
                    f"N{idx + 1:02d}  {delta[idx]:+.1f}",
                    23,
                    col,
                    "mono",
                )
