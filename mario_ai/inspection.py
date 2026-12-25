"""Read verified decisions for the browser directly from lossless recordings."""

import base64
import itertools
from pathlib import Path

import cv2
import numpy as np

from mario_ai.models.pixel import SHAPES, PixelCNN, select_buttons
from mario_ai.training.replay import read_decisions
from mario_ai.training.session import level_folder
from mario_ai.video import frame_stacks, verify

PAGE = 150


def weight_block(path: Path):
    net = PixelCNN.load(path)
    expanded = net.with_left()
    values = np.concatenate([expanded.params[k].ravel() for k in SHAPES]).astype("<f4")
    return base64.b64encode(values).decode("ascii"), expanded is not net


def inspect_run(base: Path, row, level, page):
    runs = row.get("runs", [row])
    if not 1 <= level <= len(runs):
        raise ValueError("Нет такого уровня.")
    run = runs[level - 1]
    start = page * PAGE
    if not 0 <= start < run["frames"]:
        raise ValueError("Нет такого кадра.")
    stop = min(start + PAGE, run["frames"])
    folder = level_folder(base, level - 1)
    samples = read_decisions(folder / "samples.csv", run)
    net = PixelCNN.load(base / "weights.npz")
    video = cv2.VideoCapture(str(folder / "run.mkv"))
    # Include three preceding observations even at a random seek boundary.
    offset = max(0, start - 3)
    images = bytearray()
    steps = []
    try:
        if not video.isOpened():
            raise ValueError("Нет доступной записи run.mkv.")
        if offset and not video.set(cv2.CAP_PROP_POS_FRAMES, offset):
            raise ValueError("Не удалось перейти к кадру.")
        stacks = itertools.islice(frame_stacks(video), stop - offset)
        for i, pixels in enumerate(stacks, offset):
            if i < start:
                continue
            if i == start:
                images.extend(pixels[:-1].tobytes())
            images.extend(pixels[-1].tobytes())
            _, hidden, scores = net.trace(pixels)
            distance = verify(samples, i + 1, scores)
            steps.append(
                {
                    "distance": distance,
                    "hidden": hidden.tolist(),
                    "scores": scores.tolist(),
                    "pressed": select_buttons(scores).tolist(),
                }
            )
    finally:
        video.release()
    if len(steps) != stop - start:
        raise ValueError("Запись обрывается до конца журнала.")
    return {
        "images": base64.b64encode(images).decode("ascii"),
        "buttons": net.buttons,
        "steps": steps,
        "start": start,
        "weights": net.params["buttons.weight"].tolist(),
        "bias": net.params["buttons.bias"].tolist(),
    }
