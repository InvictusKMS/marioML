"""Multi-level selection, legacy compatibility and frozen-policy playback."""

import csv
import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from analyze import analyze_epoch
from mario_ai.models.pixel import PixelCNN
from mario_ai.perception.tracking import GameState, Pickups
from mario_ai.training.evolution import fitness, leaders
from mario_ai.training.replay import export_best
from mario_ai.training.session import directory, leader_weights, read_history, train
from play import play
from report import build_report

START = GameState(20, 0, 1, 0, 10, 20, 4, 99, False, 0, 9, 1, 0)
CONFIG = {
    "seed": 71,
    "limit": 2,
    "stall": 1,
    "version": 2,
    "levels": [{"name": "first.000"}, {"name": "second.001"}],
}


class TwoStarts:
    pal = False

    def __init__(self):
        self.index = 0
        self.seen = []

    def select_level(self, index):
        self.index = index

    def reset(self):
        self.seen.append(self.index)
        self.frame = 0
        self.state = replace(START, level=self.index)
        return self.image(), self.state

    def image(self):
        return np.full((84, 84), 60 + 90 * self.index + 17 * self.frame, np.uint8)

    def color_frame(self):
        frame = np.zeros((224, 256, 3), np.uint8)
        frame[:, :, self.index] = 180
        return frame

    def step(self, buttons, *, on_frame=None):
        self.frame += 1
        x = self.state.x + (5 if not self.index else 3)
        self.state = replace(
            self.state,
            x=x,
            coins=0 if self.index else 99,
            pink_berries=0 if self.index else 1,
            animation=9 if self.frame == 3 else 0,
        )
        if on_frame:
            for _ in range(2):
                on_frame(self.color_frame())
        return self.image(), self.state


def test_pickups_only_new_coins_and_swallowed_berries():
    raw = bytearray(0x18D7)
    raw[0x100] = 20
    raw[0xDBF] = 99
    raw[0x18D4:0x18D7] = bytes([9, 1, 1])
    start = GameState.from_wram(raw)
    assert (start.red_berries, start.pink_berries, start.eating_berry) == (9, 1, 1)
    score = Pickups()
    score.update(start, start)
    assert score == Pickups()
    red = replace(start, coins=0, red_berries=0, eating_berry=0)
    score.update(start, red)
    assert score == Pickups(1, 1)
    pink = replace(red, coins=1, pink_berries=0)
    score.update(red, pink)
    assert score == Pickups(2, 2)
    green = replace(pink, eating_berry=3)
    score.update(pink, green)
    score.update(green, green)
    assert score == Pickups(2, 2)
    end = replace(pink, coins=3)
    score.update(green, end)
    score.update(end, end)
    assert score == Pickups(4, 3)
    score.update(end, replace(end, coins=0))
    score.update(start, replace(red, room=1))
    score.update(start, replace(red, level=2))
    score.update(start, replace(red, mode=0x10))
    assert score == Pickups(4, 3)


def test_rewards_and_finish_priority(tmp_path):
    raw = train(TwoStarts(), tmp_path, 1, CONFIG)[0]
    a, b = raw["runs"]
    assert a["pickup_reward"] == 0
    assert b["coins_gained"] == b["berries_eaten"] == 1
    assert b["pickup_reward"] == 160
    assert b["fitness"] == pytest.approx(fitness(9, 0.1, "death") + 160)
    assert raw["fitness"] == pytest.approx(
        0.75 * (a["fitness"] + b["fitness"]) / 2 + 0.25 * a["fitness"]
    )
    assert leaders([raw, dict(raw, goals=1, fitness=-10)])[0]["goals"] == 1
    changed = {**CONFIG, "coin_reward": 5, "berry_reward": 7}
    with pytest.raises(ValueError, match="--out"):
        train(TwoStarts(), tmp_path, 2, changed)
    assert (
        train(TwoStarts(), tmp_path / "changed", 1, changed)[0]["pickup_reward"] == 12
    )
    legacy = TwoStarts()
    legacy.select_level(1)
    assert (
        train(
            legacy,
            tmp_path / "old",
            1,
            {"seed": 71, "limit": 2, "stall": 1, "version": 1},
        )[0]["pickup_reward"]
        == 0
    )


def test_existing_goals_rescored_before_selection_on_resume(tmp_path):
    old = {"distance_px": 500, "frames": 300, "reason": "goal", "fitness": 100499}
    other = {"distance_px": 200, "frames": 300, "reason": "timeout", "fitness": 199}
    second = dict(old, pickup_reward=160, fitness=100659)
    series = {
        "reason": "series",
        "goals": 1,
        "runs": [second, other],
        "fitness": 37871.5,
    }
    for epoch, row in enumerate([old, series], 1):
        path = directory(tmp_path, epoch)
        path.mkdir()
        (path / "summary.json").write_text(json.dumps(dict(row, epoch=epoch)))
    single, multi = read_history(tmp_path)
    assert single["fitness"] == 3499
    assert multi["runs"][0]["fitness"] == 3659
    assert multi["fitness"] == 0.75 * (3659 + 199) / 2 + 0.25 * 199
    assert leaders([single, multi])[0] == single
    assert json.loads((path / "summary.json").read_text())["runs"][0] == second


def test_warm_start_all_maps_resume_and_export(tmp_path):
    seed = tmp_path / "initial.npz"
    net = PixelCNN.random(np.random.default_rng(11))
    net.save(seed)
    cfg = dict(CONFIG, init_sha256="test")
    root = tmp_path / "multi"
    game = TwoStarts()
    first = train(game, root, 2, cfg, initial=seed)
    assert game.seen == [0, 1, 0, 1]
    resumed = train(game, root, 6, cfg)
    full = train(TwoStarts(), tmp_path / "whole", 6, cfg, initial=seed)
    assert resumed == full and first == full[:2]
    original = PixelCNN.load(directory(root, 1) / "weights.npz")
    child = PixelCNN.load(directory(root, 2) / "weights.npz")
    for key in net.params:
        np.testing.assert_array_equal(original.params[key], net.params[key])
    assert not np.array_equal(
        original.params["hidden.weight"], child.params["hidden.weight"]
    )
    assert (root / "best.npz").read_bytes() == leader_weights(root).read_bytes()
    assert len(read_history(root)) == 6
    row = resumed[0]
    movie = export_best(game, root, row)
    cap = cv2.VideoCapture(str(movie))
    try:
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 12
        frames = [cap.read()[1] for _ in range(12)]
        assert frames[0][550, 600, 2] > 160 and frames[-1][550, 600, 1] > 160
        assert frames[0][:120, 320:1600].max() > 200
        assert not np.array_equal(frames[0][:120], frames[5][:120])
    finally:
        cap.release()
    assert analyze_epoch(root, 1, level=2) == 3
    with (directory(root, 1) / "level_02" / "samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert int(samples[-1]["pickup_reward"]) == 160
    report = build_report(root, resumed).read_text(encoding="utf-8")
    assert "second.001" in report and '"gameplay": "best.mp4"' in report


def test_play_uses_frozen_weights_and_does_not_train(tmp_path):
    model = tmp_path / "net.npz"
    PixelCNN.random(np.random.default_rng(1)).save(model)
    original = model.read_bytes()
    target = tmp_path / "play"
    result = play(TwoStarts(), model, target, 1, 1)
    assert result["frames"] == 3
    assert json.loads((target / "summary.json").read_text()) == result
    assert model.read_bytes() == original == (target / "weights.npz").read_bytes()
    assert not list(tmp_path.rglob("history.csv"))
    assert (target / "play.mp4").stat().st_size > 0


def test_windows_fallback_publishes_all_levels(tmp_path, monkeypatch):
    from mario_ai.training import storage

    def locked(*_args):
        raise PermissionError("busy directory")

    monkeypatch.setattr(storage.time, "sleep", lambda _: None)
    monkeypatch.setattr(storage.os, "rename", locked)
    rows = train(TwoStarts(), tmp_path, 1, CONFIG)
    assert rows == read_history(tmp_path)
    folder = directory(tmp_path, 1) / "level_02"
    assert {x.name for x in folder.iterdir()} == {"samples.csv", "run.mkv"}


def test_resume_finds_only_original_start_in_subfolders(tmp_path):
    from train import digest, training_state

    original = tmp_path / "start.000"
    original.write_bytes(b"original")
    saved = {"state_sha256": digest(original)}
    levels = tmp_path / "levels"
    levels.mkdir()
    moved = original.rename(levels / "renamed.002")
    original.write_bytes(b"different level")
    assert training_state(None, saved, tmp_path) == moved
    assert training_state(None, {}, tmp_path) == original
    assert training_state(original, saved, tmp_path) == original
    moved.write_bytes(b"overwritten")
    with pytest.raises(ValueError, match="--state"):
        training_state(None, saved, tmp_path)
