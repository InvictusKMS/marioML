import csv
import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from mario_ai.config import load_config
from mario_ai.perception.tracking import DistanceTracker, GameState
from mario_ai.recording import record

PLAY = GameState(
    mode=0x14,
    animation=0,
    level=3,
    room=0,
    x=200,
    y=160,
    lives=5,
    coins=0,
    paused=False,
    goal_timer=0,
)
MAP = replace(PLAY, mode=0x0E)
DEATH = replace(PLAY, animation=9)


def frame(value):
    return np.full((84, 84), value, dtype=np.uint8)


def summary(directory):
    return json.loads((directory / "summary.json").read_text())


def read_video(path, fps=30):
    video = cv2.VideoCapture(str(path))
    try:
        assert video.isOpened()
        assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(fps)
        frames = []
        while True:
            ok, image = video.read()
            if not ok:
                return frames
            assert image.shape == (84, 84, 3)
            np.testing.assert_array_equal(image[:, :, 0], image[:, :, 1])
            np.testing.assert_array_equal(image[:, :, 0], image[:, :, 2])
            frames.append(image[:, :, 0])
    finally:
        video.release()


def test_defaults_are_relative_to_repo(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = load_config().capture
    assert (cfg.frame_size, cfg.frame_stack, cfg.fps) == ((84, 84), 4, 30)


def test_wram_values_are_not_screen_coordinates():
    data = bytearray(0x1494)
    data[0x100], data[0x71], data[0x13BF], data[0x141A] = 0x14, 9, 3, 1
    data[0x94:0x98] = bytes([0x03, 0x01, 0xFE, 0xFF])
    data[0x0DBE], data[0x0DBF], data[0x13D4] = 4, 7, 1
    state = GameState.from_wram(data)
    assert state == replace(DEATH, x=259, y=-2, room=1, coins=7, paused=True)
    assert state.died
    assert not replace(state, mode=0x0E).died


def test_turning_back_and_crossing_a_page_boundary():
    tracker = DistanceTracker()
    xs = [250, 255, 256, 260, 260, 255, 253]
    for i, x in enumerate(xs):
        tracker.update(replace(PLAY, x=x), i / 30)
    assert (tracker.distance, tracker.progress, tracker.path) == (10, 3, 17)
    assert tracker.skipped_jumps == 0


def test_transitions_and_warps_do_not_inflate_distance():
    tracker = DistanceTracker()
    states = [
        PLAY,
        replace(PLAY, x=205),
        replace(PLAY, mode=0x11, x=0),
        replace(PLAY, x=500),
        replace(PLAY, x=510),
        replace(PLAY, room=1, x=20),
        replace(PLAY, room=1, x=23),
        replace(PLAY, room=1, x=1000),
        replace(PLAY, room=1, x=1002),
    ]
    assert [tracker.update(s, i / 30) for i, s in enumerate(states)] == [
        0,
        5,
        0,
        0,
        10,
        0,
        3,
        0,
        2,
    ]
    assert (tracker.distance, tracker.path, tracker.skipped_jumps) == (20, 20, 1)


def test_death_writes_last_four_frames_in_order_and_csv(tmp_path):
    samples = [(0, MAP, None), (1, PLAY, None)]
    for i in range(6):
        state = replace(DEATH if i == 5 else PLAY, x=200 + i * 2)
        samples.append((2.0 + i * 0.25, state, frame(i)))
    record(samples + [(4, DEATH, frame(6))], tmp_path, 4)
    (run,) = tmp_path.iterdir()
    stats = summary(run)
    assert stats["reason"] == "death" and stats["died"] is True
    assert stats["distance_px"] == 10 and stats["elapsed_s"] == 1.25
    assert stats["frame_numbers"] == [3, 4, 5, 6]
    assert stats["sample_hz"] == 4
    assert stats["video_file"] == "run.mkv"
    assert stats["video_fps"] == 30
    video = read_video(run / "run.mkv")
    np.testing.assert_array_equal(video, [frame(i) for i in range(6)])
    files = sorted((run / "frames").glob("*.png"))
    assert len(files) == 4
    for i, path in enumerate(files, 2):
        np.testing.assert_array_equal(cv2.imread(str(path), 0), frame(i))
    assert cv2.imread(str(run / "stack.png"), 0).shape == (252, 1008)
    with (run / "samples.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6
    assert rows[-1]["x"] == "210" and rows[-1]["animation"] == "9"


def test_multiple_attempts_and_goal(tmp_path):
    states = [MAP, PLAY, DEATH, DEATH, MAP, PLAY, replace(PLAY, x=207, goal_timer=255)]
    samples = [(i, s, frame(i) if s.in_level else None) for i, s in enumerate(states)]
    record(samples, tmp_path, 4)
    first, second = sorted(tmp_path.iterdir())
    assert summary(first)["frame_numbers"] == [1, 1, 1, 2]
    assert summary(first)["reason"] == "death"
    assert summary(second)["reason"] == "goal"
    assert summary(second)["distance_px"] == 7
    assert not summary(second)["died"]
    np.testing.assert_array_equal(read_video(first / "run.mkv"), [frame(1), frame(2)])
    np.testing.assert_array_equal(read_video(second / "run.mkv"), [frame(5), frame(6)])


def test_once_stops_on_map_but_not_a_pipe(tmp_path):
    states = [PLAY, replace(PLAY, mode=0x12), PLAY, MAP, PLAY, DEATH]
    record(
        [(i, s, frame(i) if s.in_level else None) for i, s in enumerate(states)],
        tmp_path,
        4,
        once=True,
    )
    (run,) = tmp_path.iterdir()
    assert summary(run)["reason"] == "level_exit"
    assert summary(run)["elapsed_s"] == 3
    assert summary(run)["frames_captured"] == 2


@pytest.mark.parametrize("reason", ["stopped", "window_closed", "error"])
def test_final_save_without_new_frame(tmp_path, reason):
    def source():
        yield 10, PLAY, frame(1)
        yield 10.5, replace(PLAY, x=208), None
        if reason == "stopped":
            raise KeyboardInterrupt
        if reason == "error":
            raise OSError("lost connection")

    if reason == "error":
        with pytest.raises(OSError, match="lost connection"):
            record(source(), tmp_path, 4)
    else:
        record(source(), tmp_path, 4)
    (run,) = tmp_path.iterdir()
    stats = summary(run)
    assert stats["reason"] == reason
    assert stats["distance_px"] == 8 and stats["elapsed_s"] == 0.5
    assert not stats["died"] and stats["frames_captured"] == 1
    np.testing.assert_array_equal(read_video(run / "run.mkv"), [frame(1)])


def test_video_preserves_pixels_and_skips_missing_frames(tmp_path):
    source = np.random.default_rng(7).integers(0, 256, (12, 84, 84), dtype=np.uint8)
    samples = [
        (i / 20, PLAY, image if i != 3 else None) for i, image in enumerate(source)
    ]
    root = tmp_path / "Забеги"
    record(samples, root, 4, fps=20)
    (run,) = root.iterdir()
    frames = read_video(run / "run.mkv", fps=20)
    np.testing.assert_array_equal(frames, np.delete(source, 3, axis=0))
    assert len(frames) == summary(run)["frames_captured"]


def test_mp4_is_playable(tmp_path):
    record(
        [(0, PLAY, frame(20)), (0.04, DEATH, frame(200))],
        tmp_path,
        4,
        video="mp4",
        fps=25,
    )
    (run,) = tmp_path.iterdir()
    assert not (run / "run.mkv").exists()
    video = read_video(run / "run.mp4", fps=25)
    assert len(video) == 2
    assert video[0].mean() < video[1].mean()


@pytest.mark.parametrize("mode", ["off", "mkv"])
def test_no_video_or_missing_encoder_keeps_logs(tmp_path, monkeypatch, capsys, mode):
    def unavailable(*args):
        assert mode != "off"
        raise cv2.error("encoder unavailable")

    monkeypatch.setattr(cv2, "VideoWriter", unavailable)
    record([(0, PLAY, frame(10)), (0.1, DEATH, frame(20))], tmp_path, 4, video=mode)
    (run,) = tmp_path.iterdir()
    stats = summary(run)
    assert stats["died"] and stats["video_file"] is None
    assert (run / "stack.png").exists() and not (run / "run.mkv").exists()
    assert capsys.readouterr().err.count("encoder unavailable") == int(mode == "mkv")
