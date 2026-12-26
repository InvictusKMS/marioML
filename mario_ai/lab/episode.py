"""Запись исходного RGB и состояния до решения для точной перемотки."""

import zlib
from collections import Counter, deque
from contextlib import ExitStack
from time import perf_counter

import cv2
import numpy as np

from .network import check, observe
from .rewards import Events

FPS = 30


def layout(net):
    n = len(net.buttons)
    return np.dtype(
        [
            ("memory", "<f4", (net.a["memory"],)),
            ("scores", "<f4", (n,)),
            ("keys", "u1", (n,)),
            ("crc", "<u4"),
            ("distance", "<i4"),
        ]
    )


def episode(game, net, stage, stall, path, live, control=lambda: None, preview=None):
    net.reset()
    _, state = game.reset()
    events = Events(state)
    stack = deque(maxlen=net.a["frames"])
    pressed = Counter(dict.fromkeys(net.buttons, 0))
    means = Counter()
    started = perf_counter()
    elapsed = last = 0
    reason = "timeout"
    with ExitStack() as files:
        if path:
            height, width = game.color_frame().shape[:2]
            check(not (height % 2 or width % 2), "Нужны чётные размеры кадра Snes9x.")
            video = cv2.VideoWriter(
                str(path),
                cv2.CAP_FFMPEG,
                cv2.VideoWriter_fourcc(*"FFV1"),
                FPS,
                (width, height),
            )
            files.callback(video.release)
            check(video.isOpened(), "Не удалось открыть FFV1.")
            out = files.enter_context(path.with_suffix(".bin").open("wb"))
            entry = np.zeros(1, dtype=layout(net))
        for index in range(stage["limit"] * FPS):
            if index % 10 == 0:
                before = perf_counter()
                control()
                started += perf_counter() - before
            rgb = game.color_frame()
            obs = observe(rgb, net.a)
            stack.append(obs)
            while len(stack) < stack.maxlen:
                stack.append(obs)
            pixels = np.concatenate(stack)
            if path:
                check(
                    rgb.shape[:2] == (height, width),
                    "Размер кадра изменился во время записи.",
                )
                video.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                entry["memory"] = net.memory
                entry["crc"] = zlib.crc32(pixels.tobytes())
            start = perf_counter()
            layers, h, scores = net.trace(pixels)
            elapsed += perf_counter() - start
            actions = net.actions(scores, index)
            pressed.update(actions)
            for k, v in layers.items():
                means[k] += float(v.mean())
            means["buttons"] += float(scores.mean())
            old = events.counts["pixel"]
            # Some emulators reuse the RGB buffer on the next tick.
            picture = rgb.copy() if preview else None
            state = game.play_keys(actions, events.tick)
            if path:
                entry["keys"] = [k in actions for k in net.buttons]
                entry["scores"] = scores
                entry["distance"] = events.counts["pixel"]
                out.write(entry.tobytes())
                if preview:
                    preview.capture(
                        index,
                        net,
                        picture,
                        stack,
                        layers,
                        h,
                        scores,
                        actions,
                        events.counts["pixel"],
                    )
            if index % 10 == 0 or state.finish_reason:
                live(index + 1, net.memory.tolist(), events.counts["pixel"], actions)
            if state.finish_reason:
                reason = state.finish_reason
                break
            if events.counts["pixel"] > old or not state.in_level:
                last = index + 1
            if index + 1 - last >= stall * FPS:
                reason = "stalled"
                break
    frames = index + 1
    if path:
        probe = cv2.VideoCapture(str(path))
        try:
            check(
                probe.isOpened() and int(probe.get(cv2.CAP_PROP_FRAME_COUNT)) == frames,
                "Запись неполная. Проверьте свободное место.",
            )
        finally:
            probe.release()
    return dict(
        **events.result(reason, frames / FPS, stage["rewards"]),
        frames=frames,
        buttons=dict(pressed),
        activation={k: v / frames for k, v in means.items()},
        ms=elapsed * 1000 / frames,
        wall=perf_counter() - started,
        recorded=bool(path),
    )
