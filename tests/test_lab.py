from dataclasses import replace
from mario_ai.lab.rewards import Events, REWARDS
from mario_ai.perception.tracking import GameState

START = GameState(20, 0, 1, 0, 20, 80, 5, 99, False, 0, sprites=123)


def test_events():
    e = Events(START)
    assert not e.result("timeout", 0, REWARDS)["fitness"]
    s = replace(START, riding=True, coins=0, lives=6, red_berries=1, power=1)
    e.tick(s)
    for i in range(1, 11):
        e.tick(replace(s, x=20 + 10 * i))
    e.tick(replace(s, riding=False, x=119))
    e.tick(replace(s, x=120))
    for room in range(1, 5):
        e.tick(replace(START, room=room, riding=True))
        for i in range(1, 11):
            e.tick(replace(s, room=room, x=20 + 10 * i))
    r = e.result("death", 10, REWARDS)
    assert r["fitness"] == 100 + 300 + 50 + 200 + 250 + 100 + 30 - 100 - 150 - 1
    assert r["counts"]["mounts"] == 2
    assert e.result("goal", 0, REWARDS)["rewards"]["goal"] == 3000


def test_wram():
    ram = bytearray(0x18D7)
    for addr in [0x187A, 0x19, 0xDC2, 0xCE, 0x14A3]:
        ram[addr] = 1
    s = GameState.from_wram(ram)
    assert s.riding and s.power == s.reserve == s.sprites == s.tongue == 1
    assert Events(s).result("timeout", 0, REWARDS)["fitness"] == 0


def test_population():
    import numpy as np
    import pytest
    from collections import Counter
    from mario_ai.lab.network import Network, PRESETS
    from mario_ai.lab.population import GA, size, individual, breed

    a = PRESETS["Small"]
    rng = np.random.default_rng(1)
    pool = [Network.random(a, rng) for i in range(size(GA))]

    def get(i, stale=0):
        return individual(GA, a, 42, 2, i, list(range(32)), pool.__getitem__, stale, 1)

    assert Counter(get(i)[1]["kind"] for i in range(32)) == dict(
        elite=4, neuron=6, weight=6, light=8, strong=4, random=4
    )
    for i in range(4):
        assert get(i)[0] is pool[i]
    for k, v in get(6)[0].params.items():
        np.testing.assert_array_equal(get(6)[0].params[k], v)
    assert get(6, 8)[1]["rate"] > get(6)[1]["rate"]
    with pytest.raises(ValueError):
        breed(pool[0], Network.random(PRESETS["Large"], rng), "weight", 1, 0, rng)


def test_program():
    from mario_ai.lab.program import initial, schedule, advance

    s = dict(levels=["a"], criterion="coin", target=2, percent=50, generations=5)
    cfg = dict(stages=[s, dict(s, levels=["b"])], repeat=1)
    rows = [
        dict(epoch=i, counts={"coin": i}, fitness=i, reason="timeout", split="train")
        for i in [1, 2]
    ]
    state, summary = advance(cfg, initial(), rows, 0.2)
    assert summary["passed"] and state["previous"] == [2, 1]
    assert [l for l, _, _ in schedule(cfg, state)] == ["b", "a"]


def test_library(tmp_path):
    import numpy as np
    from mario_ai.lab.store import Store
    from mario_ai.lab.network import Network, PRESETS

    store = Store(tmp_path)
    model = store.model(
        "Проба", "Описание", Network.random(PRESETS["Small"], np.random.default_rng(2))
    )
    copy = store.model("Копия", "", weights=model["weights"])
    assert copy["id"] != model["id"] and copy["a"] == model["a"]
    assert Store(tmp_path).get("model", model["id"]) == model


def test_reserve_cannot_be_farmed():
    s = replace(START, power=1, reserve=1)
    events = Events(s)
    for _ in range(20):
        events.tick(replace(s, reserve=0))
        events.tick(s)
    assert events.result("timeout", 0, REWARDS)["fitness"] == 0


def test_gamepad_pulses_and_directions():
    import pytest
    from mario_ai.env.snes import Snes
    from mario_ai.lab.network import Network, PRESETS
    import numpy as np

    game = object.__new__(Snes)
    game._advance = lambda *_: game.keys
    n = Network.random(PRESETS["PixelCNN v2"], np.random.default_rng(0))
    assert [game.play_keys(n.actions([0, 1, 0, 0], i), None) for i in (9, 10, 11)] == [
        2,
        0,
        2,
    ]
    assert game.play_keys(["right", "up", "x", "a", "l", "r", "b"], None) == sum(
        1 << i for i in [7, 4, 9, 8, 10, 11, 0]
    )
    with pytest.raises(ValueError):
        game.play_keys(["up", "down"], None)
