"""Small deterministic pixel track for testing policies without an emulator."""

import cv2
import numpy as np

from mario_ai.models.pixel import SIZE, STACK

FLOOR = 64
PLAYER = 25
FLIGHT = 27
FINISH = 620
LIMIT = 660


def panorama(seed: int):
    rng = np.random.default_rng(seed)
    width = FINISH + SIZE + 2
    x = np.arange(width)
    land = np.ones(width, dtype=bool)
    sky = np.linspace(27, 106, SIZE, dtype=np.uint8)
    scene = np.repeat(sky[:, None], width, axis=1)
    for i in range(width // 2):
        u, v = rng.integers([0, 0], [width, 41])
        scene[v, u] = rng.integers(106, 201)
        if i % 20 == 0:
            cv2.line(scene, (u - 1, v), (u + 1, v), 150)
            cv2.line(scene, (u, v - 1), (u, v + 1), 150)
    for u in range(60, width, 210):
        cv2.circle(scene, (u, 17), 9, 193, -1)
        cv2.circle(scene, (u - 3, 13), 2, 176, -1)
        cv2.line(scene, (u - 15, 20), (u + 8, 20), 119)
        cv2.line(scene, (u - 12, 21), (u - 4, 21), 119)
    for layer, base in enumerate([39, 51]):
        ridge = np.full(width, 90)
        for u in range(0, width, 31):
            ridge = np.minimum(ridge, base + rng.integers(-10, 9) + np.abs(x - u))
        for u, y in enumerate(ridge):
            scene[y:, u] = 92 if not layer else 55
            if not layer and y < 38:
                scene[y : y + max(1, 39 - y + u % 3), u] = 152
    for u in range(0, width, 4):
        h = rng.integers(3, 14)
        cv2.fillConvexPoly(scene, np.array([[u - 4, 64], [u, 64 - h], [u + 4, 64]]), 36)
    scene[FLOOR:] = 13
    for i, start in enumerate([82, 176, 273, 372, 459, 558]):
        left = start + rng.integers(-8, 9)
        right = left + rng.integers(14, 30)
        land[left:right] = False
        if i % 2 == 0:
            cv2.line(scene, (left - 16, 54), (left - 16, 63), 140)
            cv2.fillConvexPoly(
                scene,
                np.array([[left - 16, 54], [left - 11, 56], [left - 16, 58]]),
                183,
            )
    for u in np.flatnonzero(land):
        scene[64:66, u] = 231
        scene[66:68, u] = 158
        scene[68:, u] = 41
        if u % 10 < 2:
            scene[68:72, u] = 93
        if u % 12 == 0:
            scene[73:, u] = 28
        scene[73 + u % 6, u] = 67
        if not land[u - 1] or (u + 1 < width and not land[u + 1]):
            scene[66:, u] = 140
    pole = FINISH + PLAYER + 7
    scene[35:64, pole : pole + 2] = 221
    for j in range(9):
        for k in range(14):
            scene[35 + j, pole + 2 + k] = 228 if (j // 3 + k // 3) % 2 else 25
    return np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(scene, SIZE, axis=1).transpose(1, 0, 2)
    ), land


def sprites():
    robot = np.zeros((16, 16), np.uint8)
    robot[0:2, 5:7] = 255
    robot[2:4, 6] = 230
    robot[3:11, 3:15] = 21
    robot[4:10, 2:16] = 21
    robot[4:10, 4:14] = 255
    robot[5:9, 3:15] = 255
    robot[5:9, 8:15] = 20
    robot[6:8, 10] = robot[6:8, 13] = 235
    robot[10:14, 5:12] = 198
    robot[10:12, 4:13] = 250
    robot[8:13, 1:4] = 172
    result = np.repeat(robot[None], 3, axis=0)
    for i in range(3):
        result[i, 14:, 4 + i : 7 + i] = 242
        result[i, 14:, 11 - i : 14 - i] = 242
    return result


class Track:
    """Run a batch of independent robots on one shared course."""

    def __init__(self, seed, count):
        self.views, self.land = panorama(seed)
        self.robots = sprites()
        self.x = np.zeros(count, dtype=int)
        self.air = np.zeros_like(self.x)
        self.held = np.zeros(count, dtype=bool)
        self.done = np.zeros_like(self.held)
        self.steps = np.zeros_like(self.x)
        self.stalled = np.zeros_like(self.x)
        self.pixels = np.repeat(self.draw()[:, None], STACK, axis=1)

    def draw(self):
        view = self.views[self.x]
        height = np.rint(28 * 4 * self.air * (FLIGHT - self.air) / FLIGHT**2).astype(
            int
        )
        robots = self.robots[np.where(height > 0, 0, 1 + (self.x // 4) % 2)]
        rows = FLOOR - 16 - height[:, None] + np.arange(16)
        ix = (np.arange(len(view))[:, None], rows, slice(PLAYER - 8, PLAYER + 8))
        view[ix] = np.where(robots, robots, view[ix])
        return view

    def step(self, buttons):
        right, run, jump = buttons.T
        active = ~self.done
        self.steps += active
        self.x += active * right * (1 + run)
        launch = jump & ~self.held & (self.air == 0)
        self.air = (self.air + active * ((self.air > 0) | launch)) % FLIGHT
        self.held = jump.copy()
        fell = (self.air == 0) & ~self.land[self.x + PLAYER]
        self.stalled = np.where(right, 0, self.stalled + 1)
        self.done |= (
            fell | (self.x >= FINISH) | (self.steps >= LIMIT) | (self.stalled >= 15)
        )
        self.pixels[:, :-1] = self.pixels[:, 1:]
        self.pixels[:, -1] = self.draw()
