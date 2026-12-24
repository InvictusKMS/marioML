"""Draw network activations and independent button scores in a full-HD frame."""

from collections import deque
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mario_ai.models.pixel import GRID, HIDDEN, MAPS

BG = (10, 15, 24)
PANEL = (18, 26, 40)
LINE = (43, 57, 76)
TEXT = (240, 246, 255)
MUTED = (164, 182, 205)
MINT = (67, 235, 192)
CORAL = (255, 135, 98)
ICE = (123, 187, 255)
LABELS = ("Вправо", "Бег", "Прыжок")
KEYS = ("", "Y", "B")
MAP_Y = np.arange(MAPS) * 82 + 284
UNIT_Y = np.arange(HIDDEN) * 53 + 280
OUT_Y = (350, 571, 792)
MAP_X, MID_X, END_X = 784, 1076, 1376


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


def contribution_parts(net, maps, hidden):
    # Group all 49 spatial terms of each channel; bias is not an edge.
    weights = net.hidden.weight.detach().numpy().reshape(HIDDEN, MAPS, GRID, GRID)
    incoming = np.einsum("nmij,mij->nm", weights, maps)
    outgoing = net.buttons.weight.detach().numpy() * hidden
    return incoming, outgoing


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
    def __init__(self, net, fps, demo, example_weights):
        self.net = net
        self.fps = fps
        self.history = deque(maxlen=max(2, round(3 * fps)))
        self.left = [[curve(MAP_X + 28, y, MID_X, z) for y in MAP_Y] for z in UNIT_Y]
        self.right = [[curve(MID_X, y, END_X, z) for y in UNIT_Y] for z in OUT_Y]
        self.base = Image.new("RGB", (1920, 1080), BG)
        d = ImageDraw.Draw(self.base)
        for i, bits in enumerate(("010", "111", "101")):
            for j, v in enumerate(bits):
                if v == "1":
                    x, y = 56 + 17 * j, 49 + 17 * i
                    d.rounded_rectangle((x, y, x + 13, y + 13), 3, fill=MINT)
        text(d, 121, 72, "marioML", 38, TEXT, "bold")
        d.line((316, 51, 316, 94), LINE, 2)
        text(d, 346, 72, "Решения нейросети", 36, TEXT, "bold")
        tag = "УЧЕБНАЯ ТРАССА" if demo else "ПОВТОР"
        if not demo and example_weights:
            tag += "   /   МОДЕЛЬ РОБОТА"
        text(d, 774, 74, tag, 21, ICE, "bold")
        text(d, 1864, 73, f"{fps:g} FPS", 27, MUTED, "mono", "rm")
        for x1, x2 in [(56, 632), (656, 1864)]:
            d.rounded_rectangle(
                (x1, 142, x2, 944), 28, fill=PANEL, outline=LINE, width=2
            )
        for i, (x, name) in enumerate(
            [(92, "Входные кадры"), (696, "Активации CNN"), (1428, "Кнопки")]
        ):
            text(d, x, 193, f"0{i + 1}", 23, MINT, "mono")
            text(d, x + 48, 192, name, 30, TEXT, "bold")
        text(d, 596, 194, "4 × 84 × 84", 22, MUTED, "mono", "rm")
        text(d, 1824, 194, "Порог 50 %", 23, MUTED, "regular", "rm")
        for i in range(4):
            x = 92 + 130 * i
            text(
                d,
                x + 57,
                905,
                ("t−3", "t−2", "t−1", "t")[i],
                21,
                MINT if i == 3 else MUTED,
                "mono",
                "mm",
            )
        d.rounded_rectangle((478, 757, 599, 878), 5, outline=MINT, width=3)
        for i, y in enumerate(MAP_Y):
            text(d, 724, y, f"{i + 1:02d}", 18, MUTED, "mono", "mm")
        for x, label in ((MAP_X, "8 карт"), (MID_X, "12 нейронов")):
            text(d, x, 905, label, 21, MUTED, "regular", "mm")
        text(d, 1824, 905, "История за 3 с", 20, MUTED, "regular", "rm")
        d.line((1398, 236, 1398, 890), LINE, 2)
        for y in (460, 681):
            d.line((1428, y, 1824, y), LINE, 2)
        text(d, 56, 1009, "Нажатия" if demo else "Прогноз", 26, MUTED)
        for x, label, color in [
            (709, "Положительный вклад", MINT),
            (1120, "Отрицательный вклад", CORAL),
        ]:
            d.line((x, 1010, x + 38, 1010), color, 5)
            text(d, x + 53, 1009, label, 23, MUTED)
        d.ellipse((1530, 999, 1550, 1019), fill=ICE)
        text(d, 1564, 1009, "Сила активации", 23, MUTED)

    def network(self, frame, maps, h):
        rgb = np.array(frame)
        incoming, outgoing = contribution_parts(self.net, maps, h)
        links(rgb, self.left, incoming, 2)
        links(rgb, self.right, outgoing, 4)
        for y, channel in zip(MAP_Y, maps):
            # ReLU feature maps share a scale within the frame.
            intensity = (channel / max(float(maps.max()), 1e-6)) ** 0.7
            tile = np.array((25, 42, 67)) + intensity[..., None] * np.array(
                (158, 187, 188)
            )
            rgb[y - 28 : y + 28, MAP_X - 28 : MAP_X + 28] = cv2.resize(
                tile.astype(np.uint8), (56, 56), interpolation=cv2.INTER_NEAREST
            )
        for y, value in zip(UNIT_Y, h):
            center = (MID_X, int(y))
            strength = abs(float(value))
            cv2.circle(
                rgb, center, 21, mix(PANEL, ICE, 0.15 * strength), -1, cv2.LINE_AA
            )
            cv2.circle(rgb, center, 16, PANEL, -1, cv2.LINE_AA)
            cv2.circle(
                rgb, center, 16, mix(LINE, ICE, 0.3 + 0.7 * strength), 2, cv2.LINE_AA
            )
            cv2.circle(rgb, center, round(2 + 11 * strength), ICE, -1, cv2.LINE_AA)
        return Image.fromarray(rgb)

    def button(self, d, i, y, score):
        active = score >= 0.5
        accent = MINT if active else MUTED
        d.ellipse(
            (END_X - 10, y - 10, END_X + 10, y + 10),
            fill=accent,
            outline=PANEL,
            width=3,
        )
        d.rounded_rectangle(
            (1428, y - 72, 1488, y - 12), 13, fill=MINT if active else LINE
        )
        ink = BG if active else TEXT
        if i == 0:
            d.line((1444, y - 42, 1471, y - 42), ink, 5)
            d.line(
                [(1460, y - 54), (1472, y - 42), (1460, y - 30)], ink, 5, joint="curve"
            )
        else:
            text(d, 1458, y - 44, KEYS[i], 31, ink, "bold", "mm")
        text(d, 1506, y - 45, LABELS[i], 30, TEXT, "bold")
        percent = f"{score * 100:.1f}".replace(".", ",")
        if not active and percent == "50,0":
            percent = "<50"
        text(d, 1824, y - 44, percent + "%", 39, accent, "mono", "rm")
        d.rounded_rectangle((1428, y + 4, 1824, y + 16), 6, fill=LINE)
        w = round(396 * score)
        if w:
            d.rounded_rectangle(
                (1428, y + 4, 1428 + w, y + 16), min(6, w // 2), fill=accent
            )
        d.line((1626, y + 1, 1626, y + 19), TEXT, 3)
        trace = [
            (1824 - j * 396 / (self.history.maxlen - 1), y + 76 - s[i] * 46)
            for j, s in enumerate(reversed(self.history))
        ]
        for x in range(1428, 1823, 12):
            d.line((x, y + 53, x + 5, y + 53), LINE, 2)
        if len(trace) > 1:
            d.line(trace, fill=accent, width=3, joint="curve")
        d.ellipse((1820, trace[0][1] - 4, 1828, trace[0][1] + 4), fill=accent)

    def draw(self, index, pixels, maps, hidden, scores):
        self.history.append(scores.copy())
        frame = self.network(self.base, maps, hidden)

        def paste(p, x, y, size):
            frame.paste(
                Image.fromarray(p).resize((size, size), Image.Resampling.NEAREST),
                (x, y),
            )

        paste(pixels[-1], 92, 235, 504)
        for i, p in enumerate(pixels):
            paste(p, 92 + i * 130, 761, 114)
        d = ImageDraw.Draw(frame)
        minutes, cs = divmod(round(100 * index / self.fps), 6000)
        clock = f"{minutes:02d}:{cs // 100:02d}.{cs % 100:02d}"
        text(d, 1390, 73, f"КАДР {index + 1:05d}", 25, MUTED, "mono", "rm")
        text(d, 1665, 73, clock, 32, TEXT, "mono", "rm")
        for i, y in enumerate(OUT_Y):
            self.button(d, i, int(y), float(scores[i]))
        action = " + ".join(label for label, p in zip(LABELS, scores) if p >= 0.5)
        text(d, 210, 1008, action or "Нет", 28, MINT, "bold")
        return frame
