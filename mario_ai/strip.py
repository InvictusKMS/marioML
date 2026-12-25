"""A quiet controller strip above the playfield, redrawn at every decision."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from mario_ai.models.pixel import BUTTONS, HIDDEN, select_buttons
from mario_ai.visualization import text

WIDTH, HEIGHT = 1280, 120
PAPER = (244, 242, 232)
INK = (20, 20, 20)
KEYS = {"right": "Вправо", "y": "Y   Бег", "b": "B   Прыжок", "left": "Влево"}
CENTRES = {"left": 220, "right": 510, "y": 800, "b": 1090}
LEGACY_CENTRES = {"right": 232, "y": 640, "b": 1048}


def decision_strip(net, hidden, scores, index, total):
    panel = np.full((HEIGHT, WIDTH, 3), INK, np.uint8)
    xs = np.linspace(112, WIDTH - 112, HIDDEN).round().astype(int)
    edges = net.params["buttons.weight"] * hidden
    centres = CENTRES if net.buttons == BUTTONS else LEGACY_CENTRES
    pressed = select_buttons(scores)
    # A small number of strong links keep the decisions legible.
    for j, button in enumerate(net.buttons):
        target = centres[button]
        terms = edges[j]
        for unit in np.argsort(np.abs(terms))[-3:]:
            term = float(terms[unit])
            if abs(term) < 0.001:
                continue
            color = PAPER if term > 0 else (213, 136, 109)
            strength = min(1.0, (abs(term) * 2) ** 0.5)
            stroke = tuple(int(22 + (c - 22) * strength) for c in color)
            cv2.line(
                panel,
                (int(xs[unit]), 23),
                (target, 74),
                stroke,
                1 + int(strength > 0.58),
                cv2.LINE_AA,
            )
    for x, v in zip(xs, hidden):
        center = (int(x), 23)
        cv2.circle(panel, center, 12, INK, -1, cv2.LINE_AA)
        cv2.circle(panel, center, 11, (128, 128, 124), 1, cv2.LINE_AA)
        if abs(v) > 0.025:
            cv2.circle(
                panel, center, max(2, round(10 * abs(v) ** 0.5)), PAPER, -1, cv2.LINE_AA
            )
    image = Image.fromarray(panel)
    draw = ImageDraw.Draw(image)
    for i, button in enumerate(net.buttons):
        x = centres[button]
        active = pressed[i]
        fg = INK if active else (199, 199, 193)
        draw.rounded_rectangle(
            (x - 130, 72, x + 130, 112),
            radius=5,
            fill=PAPER if active else (44, 44, 43),
        )
        arrow = button in ("left", "right")
        if arrow:
            tip, tail = (-111, -103) if button == "left" else (-90, -98)
            draw.line([(x - 111, 92), (x - 90, 92)], fg, 3)
            draw.line([(x + tail, 84), (x + tip, 92), (x + tail, 100)], fg, 3)
        text(draw, x - (78 if arrow else 110), 91, KEYS[button], 22, fg, "bold")
        text(draw, x + 109, 91, f"{float(scores[i]) * 100:.1f}%", 22, fg, "mono", "rm")
    if total > 1:
        text(draw, 12, 92, f"{index + 1}/{total}", 19, (186, 186, 178), "mono")
    return np.asarray(image)
