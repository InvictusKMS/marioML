"""Integration tests with in-memory observations and a real FFV1 / H.264 round trip."""

import base64
import csv
import gzip
import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from analyze import analyze, analyze_epoch, effects, find_video, frame_stacks
from mario_ai.env.snes import Snes, snapshot
from mario_ai.models.pixel import (
    BUTTONS,
    LEGACY_BUTTONS,
    SHAPES,
    PixelCNN,
    contribution_parts,
    select_buttons,
)
from mario_ai.perception.tracking import GameState
from mario_ai.training.evolution import candidate, fitness, leaders
from mario_ai.training.session import directory, episode, read_history, train
from report import build_report

PLAY = GameState(0x14, 0, 1, 0, 200, 150, 5, 0, False, 0)
CONFIG = {"limit": 1, "stall": 1, "seed": 42}


class Observations:
    def __init__(self, end=6):
        self.end = end
        self.runs = []

    def reset(self):
        self.runs.append([])
        self.state = PLAY
        return np.zeros((84, 84), np.uint8), self.state

    def step(self, actions):
        self.runs[-1].append(tuple(map(int, actions)))
        i = len(self.runs[-1])
        self.state = replace(
            self.state,
            x=self.state.x + int(actions[0]),
            animation=9 if i == self.end else 0,
        )
        return np.full((84, 84), 20 * i, np.uint8), self.state


def test_edge_contributions_reconstruct_both_layers():
    rng = np.random.default_rng(2)
    net = PixelCNN.random(rng)
    pixels = rng.integers(0, 256, (4, 84, 84), dtype=np.uint8)
    maps, hidden, scores = net.trace(pixels)
    assert maps.shape == (8, 7, 7)
    assert hidden.shape == (12,)
    assert scores.shape == (4,)
    incoming, outgoing = contribution_parts(net, maps, hidden)
    h = np.tanh(incoming.sum(axis=1) + net.params["hidden.bias"])
    np.testing.assert_allclose(h, hidden, atol=1e-6)
    logits = outgoing.sum(axis=1) + net.params["buttons.bias"]
    np.testing.assert_allclose(1 / (1 + np.exp(-logits)), scores, atol=1e-6)
    delta = effects(net, outgoing)
    net.params["buttons.weight"][:, 5] = 0
    without = net.trace(pixels)[2]
    np.testing.assert_allclose(100 * (scores - without), delta[:, 5], atol=2e-5)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([0.6, 0.8, 0.5, 0.9], [0, 1, 1, 1]),
        ([0.8, 0.2, 0.7, 0.7], [1, 0, 1, 0]),
        ([0.7, 0.8, 0.2, 0.7], [0, 1, 0, 0]),
        ([0.4, 0.2, 0.4, 0.3], [0, 0, 0, 0]),
        ([0.1, 0.3, 0.2, 0.5], [0, 0, 0, 1]),
        ([0.5, 0.9, 0.1], [1, 1, 0]),
    ],
)
def test_direction_selection(scores, expected):
    assert select_buttons(scores).tolist() == expected


def legacy_model():
    rng = np.random.default_rng(42)
    old = PixelCNN.random(rng).params
    for key in ("buttons.weight", "buttons.bias"):
        old[key] = old[key][:3]
    return PixelCNN(old)


def test_old_weights_gain_a_mutable_left_output_only_for_training(tmp_path):
    path = tmp_path / "original.npz"
    legacy_model().save(path)
    saved = path.read_bytes()
    model = PixelCNN.load(path)
    assert model.buttons == LEGACY_BUTTONS
    rng = np.random.default_rng(123)
    pixels = rng.integers(0, 256, (4, 84, 84), dtype=np.uint8)
    previous = model.trace(pixels)[2]
    root = tmp_path / "new"
    train(Observations(), root, 2, dict(CONFIG, init_sha256="old"), initial=path)
    start, child = [PixelCNN.load(directory(root, i) / "weights.npz") for i in (1, 2)]
    scores = start.trace(pixels)[2]
    assert start.buttons == BUTTONS
    np.testing.assert_allclose(scores[:3], previous, atol=1e-6)
    assert not select_buttons(scores)[3]
    assert not start.params["buttons.weight"][3].any()
    assert child.params["buttons.weight"][3].any()
    assert path.read_bytes() == saved


def test_resume_old_series_and_replay_original_decisions(tmp_path):
    config = dict(CONFIG, init_sha256="old")
    (tmp_path / "experiment.json").write_text(json.dumps(config))
    first = directory(tmp_path, 1)
    first.mkdir()
    old = legacy_model()
    old.save(first / "weights.npz")
    metrics = episode(Observations(), old, first, 1, 1)
    (first / "summary.json").write_text(json.dumps(dict(metrics, epoch=1)))
    rows = train(Observations(), tmp_path, 2, config)
    assert PixelCNN.load(directory(tmp_path, 2) / "weights.npz").buttons == BUTTONS
    assert analyze_epoch(tmp_path, 1) == metrics["frames"]
    assert "left_pct" not in (first / "predictions.csv").read_text()
    assert "left_pct" in (directory(tmp_path, 2) / "samples.csv").read_text()
    report = build_report(tmp_path, rows).read_text(encoding="utf-8")
    assert "legacyEpochs=new Set([1])" in report


def test_evolution_selects_from_four_leaders_and_mutates():
    assert fitness(30, 12, "stalled") > fitness(30, 28, "stalled")
    assert fitness(30, 12, "stalled") > fitness(30, 12, "death")
    assert fitness(500, 30, "goal", 160) == 3000 + 500 - 3 + 160
    history = [
        {"epoch": i + 1, "fitness": f} for i, f in enumerate([2, 7, 4, 5, 1, 3, 6])
    ]
    assert [r["epoch"] for r in leaders(history)] == [2, 7, 4, 3]
    rng = np.random.default_rng(12)
    models = {r["epoch"]: PixelCNN.random(rng) for r in history}
    child, parents, sigma = candidate(8, 7, history, models.get)
    assert len(set(parents)) == 2 and set(parents) <= {2, 7, 4, 3}
    assert sigma > 0
    arr = child.params["hidden.weight"]
    a, b = (models[i].params["hidden.weight"] for i in parents)
    assert np.any(arr == a) and np.any(arr == b) and np.any((arr != a) & (arr != b))


def test_resume_and_parent_weights_are_reproducible(tmp_path):
    root = tmp_path / "split"
    train(Observations(), root, 5, CONFIG)
    old = (directory(root, 5) / "weights.npz").read_bytes()

    class Stop(Observations):
        def step(self, actions):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train(Stop(), root, 6, CONFIG)
    assert len(read_history(root)) == 5 and not directory(root, 6).exists()
    resumed = train(Observations(), root, 7, CONFIG)
    full = train(Observations(), tmp_path / "full", 7, CONFIG)
    assert resumed == full
    assert (directory(root, 5) / "weights.npz").read_bytes() == old
    for i in (6, 7):
        a, b = [
            PixelCNN.load(directory(d, i) / "weights.npz")
            for d in (root, tmp_path / "full")
        ]
        for key in SHAPES:
            np.testing.assert_array_equal(a.params[key], b.params[key])
    with pytest.raises(ValueError, match="--out"):
        train(Observations(), root, 8, {**CONFIG, "seed": 20})
    report = build_report(root, resumed).read_text(encoding="utf-8")
    lines = report.split("const blocks=[\n")[1].split("];")[0].splitlines()
    assert len(lines) == 7
    values = np.frombuffer(base64.b64decode(json.loads(lines[-1][:-1])), dtype="<f4")
    np.testing.assert_array_equal(
        values, np.concatenate([a.params[k].ravel() for k in SHAPES])
    )
    assert len(values) == 7536


def test_full_episode_to_analysis_is_one_to_one(tmp_path):
    game = Observations()
    root = tmp_path / "забег"
    row = train(game, root, 1, CONFIG)[0]
    folder = directory(root, 1)
    source = find_video(folder)
    before = source.read_bytes()
    assert row["frames"] == 6 and row["died"] and row["reason"] == "death"
    assert row["elapsed_s"] == 0.2 and row["distance_px"] == sum(
        a[0] for a in game.runs[0]
    )
    video = cv2.VideoCapture(str(source))
    inputs = np.stack(list(frame_stacks(video)))
    video.release()
    assert inputs[:, :, 0, 0].tolist() == [
        [0, 0, 0, 0],
        [0, 0, 0, 20],
        [0, 0, 20, 40],
        [0, 20, 40, 60],
        [20, 40, 60, 80],
        [40, 60, 80, 100],
    ]
    assert analyze_epoch(root, 1) == 6
    with (folder / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and int(rows[-1]["frame"]) == 6
    assert float(rows[-1]["video_s"]) == pytest.approx(5 / 30, abs=1e-6)
    model = PixelCNN.load(folder / "weights.npz")
    for row, pixels, actions in zip(rows, inputs, game.runs[0], strict=True):
        maps, hidden, scores = model.trace(pixels)
        for key, p, action in zip(BUTTONS, scores, actions, strict=True):
            assert float(row[key + "_pct"]) == pytest.approx(100 * p, abs=1e-4)
            assert int(row[key]) == action
        assert tuple(select_buttons(scores)) == actions
        assert not (actions[0] and actions[3])
        assert float(row["n03"]) == pytest.approx(hidden[2])
        delta = effects(model, contribution_parts(model, maps, hidden)[1])
        assert float(row["b_n03_pp"]) == pytest.approx(delta[2, 2], abs=1e-6)
        assert float(row["left_n03_pp"]) == pytest.approx(delta[3, 2], abs=1e-6)
    movie = cv2.VideoCapture(str(folder / "analysis.mp4"))
    assert movie.isOpened() and movie.get(cv2.CAP_PROP_FPS) == pytest.approx(30)
    assert movie.get(cv2.CAP_PROP_FRAME_COUNT) == 6
    assert movie.read()[1].shape == (1080, 1920, 3)
    movie.release()
    assert source.read_bytes() == before
    # Mismatched button logs must never yield a misleading replay.
    samples = folder / "samples.csv"
    lines = samples.read_text().splitlines()
    pieces = lines[1].split(",")
    pieces[lines[0].split(",").index("b_pct")] = "-1"
    lines[1] = ",".join(pieces)
    samples.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Кадр 1"):
        analyze_epoch(root, 1)


def test_manual_recording_keeps_fps_and_does_not_use_telemetry(tmp_path):
    source = tmp_path / "run.mkv"
    weights = tmp_path / "manual.npz"
    PixelCNN.random(np.random.default_rng(50)).save(weights)
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"FFV1"), 20, (84, 84), False
    )
    for i in range(3):
        writer.write(np.full((84, 84), i, np.uint8))
    writer.release()
    (tmp_path / "samples.csv").write_text("invalid statistics")
    assert analyze(source, tmp_path, weights) == 3
    movie = cv2.VideoCapture(str(tmp_path / "analysis.mp4"))
    assert movie.get(cv2.CAP_PROP_FPS) == 20
    movie.release()
    with pytest.raises(ValueError, match="исходник"):
        analyze(tmp_path / "analysis.mp4", tmp_path, weights)


def test_state_and_controller(tmp_path):
    path = tmp_path / "input.000"
    path.write_bytes(b"not a save")
    with pytest.raises(ValueError, match="Snes9x"):
        snapshot(path)
    raw = b"#!s9xsnp:test"
    for data in (raw, gzip.compress(raw)):
        path.write_bytes(data)
        assert snapshot(path) == raw
    snes = object.__new__(Snes)

    class Core:
        runs = 0

        def retro_run(self):
            self.runs += 1

    snes.core = Core()
    snes.pal = False
    snes.decision = 0
    snes.image = lambda: None
    snes.state = lambda: PLAY
    snes.step((True, False, True))
    assert snes.core.runs == 2 and snes.keys == 0b10000001
    snes.step((False, True, False))
    assert snes.keys == 2 and snes._input(0, 1, 0, 1) == 1
    assert snes._input(1, 1, 0, 1) == 0
    snes.step((False, True, True, True))
    assert snes.keys == 0b01000011
    assert snes._input(0, 1, 0, 6) == 1 and snes._input(0, 1, 0, 7) == 0
    with pytest.raises(ValueError, match="одновременно"):
        snes.step((True, False, False, True))

    snes.pal = True
    snes.decision = 0
    snes.core.runs = 0
    for _ in range(30):
        snes.step((False, False, False))
    assert snes.core.runs == 50


def test_recover_invalid_initial_state(tmp_path):
    class Invalid(Observations):
        def reset(self):
            raise ValueError("Invalid save state")

    with pytest.raises(ValueError, match="Invalid save"):
        train(Invalid(), tmp_path, 2, CONFIG)
    assert not read_history(tmp_path)
    assert (
        len(train(Observations(), tmp_path, 2, {**CONFIG, "state_sha256": "changed"}))
        == 2
    )


@pytest.mark.parametrize("failures", [2, 5])
def test_windows_access_denied_can_retry_or_copy(tmp_path, monkeypatch, failures):
    from mario_ai.training import storage

    real_rename = storage.os.rename
    attempts = []

    def locked(src, dest):
        if src.name == "attempt" and dest.name == "epoch_0002":
            attempts.append(1)
            if len(attempts) <= failures:
                raise PermissionError(13, "[WinError 5] Access is denied")
        return real_rename(src, dest)

    monkeypatch.setattr(storage.time, "sleep", lambda _: None)
    monkeypatch.setattr(storage.os, "rename", locked)
    rows = train(Observations(), tmp_path, 3, CONFIG)
    assert read_history(tmp_path) == rows and len(rows) == 3
    assert len(attempts) == min(failures + 1, 5)
    second = directory(tmp_path, 2)
    assert {p.name for p in second.iterdir()} == {
        "run.mkv",
        "samples.csv",
        "summary.json",
        "weights.npz",
    }
    PixelCNN.load(second / "weights.npz")
    assert train(Observations(), tmp_path, 4, CONFIG)[:3] == rows


def test_partial_publication_is_ignored_then_preserved(tmp_path, monkeypatch):
    from mario_ai.training import storage

    def denied(*args):
        raise PermissionError("locked")

    with monkeypatch.context() as patch:
        patch.setattr(storage.time, "sleep", lambda _: None)
        patch.setattr(storage.os, "rename", denied)
        patch.setattr(storage.shutil, "copyfile", denied)
        with pytest.raises(PermissionError):
            train(Observations(), tmp_path, 1, CONFIG)
    assert read_history(tmp_path) == []
    train(Observations(), tmp_path, 1, CONFIG)
    assert len(list(tmp_path.glob(".unfinished-epoch_0001-*"))) == 1
    assert len(read_history(tmp_path)) == 1


def test_record_hook_only_runs_for_new_or_resumed_leader(tmp_path):
    notified = []
    rows = train(Observations(), tmp_path, 7, CONFIG, on_leader=notified.append)
    expected = [r for i, r in enumerate(rows, 1) if r == leaders(rows[:i])[0]]
    assert notified == expected
    train(Observations(), tmp_path, 7, CONFIG, on_leader=notified.append)
    assert notified == expected + [leaders(rows)[0]]


def test_raw_rgb565_color_respects_row_padding():
    game = object.__new__(Snes)
    game.frame = (bytes.fromhex("00 f8 e0 07 00 00 1f 00 ff ff 00 00"), 2, 2, 6)
    assert game.color_frame().tolist() == [
        [[248, 0, 0], [0, 252, 0]],
        [[0, 0, 248], [248, 252, 248]],
    ]
