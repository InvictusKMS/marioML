"""Verify color, frame cadence and protection of an existing record."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from mario_ai.perception.tracking import GameState
from mario_ai.training import storage
from mario_ai.training.replay import current_movie, export_best
from mario_ai.training.session import directory


class ColorInput:
    def __init__(self, pal):
        self.pal = pal
        self.keys = []

    def reset(self):
        self.keys = []
        self.state = GameState(0x14, 0, 3, 0, 200, 123, 5, 0, False, 0)
        return None, self.state

    def color_frame(self):
        rgb = np.zeros((224, 256, 3), np.uint8)
        rgb[:, :128, 0] = 239
        rgb[:, 128:, 2] = 235
        return rgb

    def step(self, keys, *, on_frame):
        self.keys.append(keys)
        self.state = replace(self.state, x=self.state.x + int(keys[0]))
        for _ in range(1 if self.pal and len(self.keys) % 3 == 0 else 2):
            on_frame(self.color_frame())
        return None, self.state


def recording(root, legacy):
    folder = directory(root, 7)
    folder.mkdir()
    with (folder / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        coords = ["x", "y"] if legacy else ["x_px", "y_px"]
        writer.writerow(
            [
                "frame",
                "video_s",
                *coords,
                "lives",
                "coins",
                "mode",
                "room",
                "right",
                "y",
                "b",
                "next_x",
                "next_y",
                "event",
            ]
        )
        for i in range(3):
            writer.writerow(
                [
                    i + 1,
                    i / 30,
                    200 + i,
                    123,
                    5,
                    0,
                    20,
                    0,
                    1,
                    int(i == 1),
                    0,
                    201 + i,
                    123,
                    "timeout" if i == 2 else "",
                ]
            )
    return {
        "epoch": 7,
        "frames": 3,
        "reason": "timeout",
        "distance_px": 3,
        "elapsed_s": 0.1,
    }


@pytest.mark.parametrize(("pal", "legacy"), [(False, True), (True, False)])
def test_full_hd_replay_from_controller_log(tmp_path, pal, legacy):
    game = ColorInput(pal)
    winner = recording(tmp_path, legacy)
    target = export_best(game, tmp_path, winner)
    assert game.keys == [
        [True, False, False],
        [True, True, False],
        [True, False, False],
    ]
    assert target == current_movie(tmp_path, winner) == tmp_path / "best.mp4"
    assert current_movie(tmp_path, dict(winner, epoch=8)) is None
    info = json.loads((tmp_path / "best.json").read_text())
    assert info["native_size"] == [256, 224]
    assert info["video_frames"] == (5 if pal else 6)
    cap = cv2.VideoCapture(str(target))
    try:
        assert cap.get(cv2.CAP_PROP_FPS) == (50 if pal else 60)
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == info["video_frames"]
        ok, image = cap.read()
        assert ok and image.shape == (1080, 1920, 3)
        assert image[500, 50].max() < 10
        assert image[500, 600, 2] > 220 and image[500, 600, 0] < 10
        assert image[500, 1200, 0] > 220 and image[500, 1200, 2] < 10
    finally:
        cap.release()


def test_desync_does_not_replace_existing_movie(tmp_path):
    winner = recording(tmp_path, True)
    game = ColorInput(False)
    source = directory(tmp_path, 7) / "samples.csv"
    source.write_text(source.read_text().replace("201,123", "205,123"))
    movie = tmp_path / "best.mp4"
    movie.write_bytes(b"previous record")
    with pytest.raises(ValueError, match="шаге 1"):
        export_best(game, tmp_path, winner)
    assert movie.read_bytes() == b"previous record"
    assert not (tmp_path / "best.json").exists()


def test_player_lock_keeps_both_movies(tmp_path, monkeypatch):
    winner = recording(tmp_path, False)
    current = tmp_path / "best.mp4"
    current.write_bytes(b"open player")
    replace_file = Path.replace

    def locked(path, dest):
        if dest == current:
            raise PermissionError("video open")
        return replace_file(path, dest)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(storage.time, "sleep", lambda _: None)
    path = export_best(ColorInput(False), tmp_path, winner)
    assert current.read_bytes() == b"open player"
    assert current_movie(tmp_path, winner) == path == tmp_path / "best_0007.mp4"
