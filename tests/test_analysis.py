"""Optional analysis suite. Run after installing requirements-analysis.txt."""

import csv

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("imageio_ffmpeg")
pytest.importorskip("PIL")

from analyze import analyze, find_video, frame_stacks, latest_run
from mario_ai.models.pixel import BUTTONS, PixelCNN
from mario_ai.training.robot import FINISH, Track
from mario_ai.visualization import contribution_parts
from train_demo import breed, fitness


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@torch.inference_mode()
def test_edge_contributions_reconstruct_both_layers():
    model = PixelCNN.load()
    pixels = torch.from_numpy(Track(7, 1).pixels)
    maps, hidden, logits = model.trace(pixels)
    assert maps.shape == (1, 8, 7, 7)
    assert hidden.shape == (1, 12)
    assert logits.shape == (1, 3)
    incoming, outgoing = contribution_parts(model, maps[0].numpy(), hidden[0].numpy())
    h = np.tanh(incoming.sum(axis=1) + model.hidden.bias.numpy())
    np.testing.assert_allclose(h, hidden[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(
        outgoing.sum(axis=1) + model.buttons.bias.numpy(), logits[0].numpy(), atol=1e-6
    )


@torch.inference_mode()
def test_demo_responds_to_pixel_policy():
    game = Track(7, 1)
    model = PixelCNN.load()
    actions = []
    while not game.done[0]:
        buttons = model(torch.from_numpy(game.pixels)).numpy() >= 0
        actions.append(buttons[0])
        game.step(buttons)
    assert game.x[0] >= FINISH
    assert len(np.unique(actions, axis=0)) > 2


def test_evolution_keeps_four_leaders_and_mutates_children():
    assert fitness(20, 12) > fitness(20, 28)
    assert fitness(21, 660) > fitness(20, 1)
    assert fitness(FINISH, 660) > fitness(FINISH - 1, 1)
    models = [PixelCNN() for _ in range(7)]
    population = torch.func.stack_module_state(models)[0]
    scores = np.array([2, 7, 4, 5, 1, 3, 6])
    children = breed(population, scores)
    for name, values in population.items():
        assert torch.equal(children[name][:4], values[[1, 6, 3, 2]])
        assert not torch.equal(children[name][4:], values[4:])


@pytest.mark.parametrize("fps", [30, 20])
def test_recording_to_analysis_is_one_to_one(tmp_path, fps):
    folder = tmp_path / "забег"
    folder.mkdir()
    source = folder / "run.mkv"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"FFV1"), fps, (84, 84), False
    )
    assert writer.isOpened()
    for i in range(6):
        writer.write(np.full((84, 84), 20 * i, np.uint8))
    writer.release()
    assert latest_run(tmp_path) == find_video(folder) == source
    before = source.read_bytes()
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
    # Nothing in the statistics file should affect the predicted values.
    (folder / "samples.csv").write_text("unrelated metrics")
    assert analyze(source, folder) == 6
    assert source.read_bytes() == before
    with (folder / "predictions.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6 and int(rows[-1]["frame"]) == 6
    assert float(rows[-1]["video_s"]) == pytest.approx(5 / fps, abs=1e-6)
    expected = PixelCNN.load()(torch.from_numpy(inputs)).sigmoid().detach().numpy()
    for row, values in zip(rows, expected, strict=True):
        for key, p in zip(BUTTONS, values, strict=True):
            assert float(row[key + "_pct"]) == pytest.approx(100 * p, abs=1e-4)
            assert int(row[key]) == int(p >= 0.5)
    movie = cv2.VideoCapture(str(folder / "analysis.mp4"))
    assert movie.isOpened()
    assert movie.get(cv2.CAP_PROP_FPS) == pytest.approx(fps)
    assert movie.get(cv2.CAP_PROP_FRAME_COUNT) == 6
    assert movie.read()[1].shape == (1080, 1920, 3)
    movie.release()


def test_no_recording_and_protect_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        latest_run(tmp_path)
    source = tmp_path / "analysis.mp4"
    source.write_bytes(b"unchanged")
    with pytest.raises(ValueError):
        analyze(source, tmp_path)
    assert source.read_bytes() == b"unchanged"
