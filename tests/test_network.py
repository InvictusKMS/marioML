import numpy as np
import pytest
from mario_ai.models.pixel import PixelCNN
from mario_ai.lab.network import Network, PRESETS, plan, observe


def test_v1(tmp_path):
    old = PixelCNN.random(np.random.default_rng(4))
    p = tmp_path / "weights.npz"
    old.save(p)
    model = Network.load(p)
    x = np.random.default_rng(7).integers(256, size=(4, 84, 84), dtype="uint8")
    assert model.info["parameters"] == 7536
    np.testing.assert_array_equal(old.trace(x)[2], model.trace(x)[2])
    model.save(p)
    np.testing.assert_array_equal(old.trace(x)[2], Network.load(p).trace(x)[2])


def test_custom():
    a = dict(
        PRESETS["Medium"],
        color=True,
        frames=2,
        width=75,
        norm="center",
        pulse=1,
        conv=[dict(PRESETS["Small"]["conv"][0], pool="avg")],
        dense=[],
        outputs=[dict(key=k, threshold=0.4) for k in ("up", "down", "y")],
    )
    net = Network.random(a, np.random.default_rng(1))
    frame = observe(np.zeros((224, 256, 3), "uint8"), a)
    assert net.trace(np.concatenate([frame] * 2))[2].shape == (3,)
    assert [net.actions([0.6, 0.8, 0.7], i) for i in range(3)] == [
        ["down", "y"],
        ["down"],
        ["down", "y"],
    ]
    with pytest.raises(ValueError):
        plan(dict(a, outputs=a["outputs"] * 2))
    with pytest.raises(ValueError):
        plan(dict(a, conv=[], dense=[dict(units=2048, activation="linear", init="he")]))


@pytest.mark.parametrize("position", ["before", "after"])
def test_memory(position):
    a = dict(PRESETS["Recurrent"], position=position)
    n = Network.random(a, np.random.default_rng(0))
    x = np.ones((4, 84, 84), "uint8") * 127
    y = n.trace(x)[-1]
    assert not np.array_equal(n.trace(x)[-1], y)
    n.reset()
    np.testing.assert_array_equal(n.trace(x)[-1], y)
