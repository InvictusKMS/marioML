from dataclasses import replace
import numpy as np
import pytest
from mario_ai.lab.engine import Engine, experiment
from mario_ai.lab.network import PRESETS, Network
from mario_ai.lab.population import GA
from mario_ai.lab.store import Store
from mario_ai.lab.rewards import REWARDS
from mario_ai.perception.tracking import GameState


class Fake:
    def select_level(self, i):
        self.level = i

    def reset(self):
        self.i = 0
        self.s = GameState(20, 0, 1, 0, 0, 30, 5, 12, False, 0)
        return None, self.s

    def color_frame(self):
        return np.full((80, 96, 3), [self.i * 2, 100, 53], np.uint8)

    def play_keys(self, keys, tick):
        self.i += 1
        self.s = replace(
            self.s,
            x=self.i * (1 + int("right" in keys)),
            animation=9 if self.i == 6 else 0,
        )
        tick(self.s)
        return self.s


LEVELS = ["train/a.000", "train/b.000", "validation/c.000", "test/d.000"]
STAGE = dict(
    name="Карта",
    levels=LEVELS[:2],
    generations=2,
    limit=1,
    rewards=REWARDS,
    criterion="goal",
    target=1,
    percent=100,
)
CFG = dict(
    ga=dict(GA, elite=1, cross=1, light=0, strong=0, random=0, parents=2),
    seed=42,
    stages=[STAGE],
    repeat=0,
    validate=1,
    validation=[LEVELS[2]],
    stall=1,
    record="all",
    checkpoint=1,
)


def setup(tmp_path):
    store = Store(tmp_path)
    model = store.model(
        "Модель", "", Network.random(PRESETS["Recurrent"], np.random.default_rng(3))
    )
    exp = experiment(store, "Пример", [model["id"]], CFG, {})
    return store, exp


def test_batch_and_resume(tmp_path):
    store, exp = setup(tmp_path)
    key = exp["id"]

    def stop():
        if exp["runs"] == 1:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        Engine(store, exp, Fake(), LEVELS, stop).run(4)
    assert len(store.rows(key)) == 1 and exp["epochs"] == 0
    for batch in [1, 2, 1]:
        old = exp["epochs"]
        exp = store.get("experiment", key)
        Engine(store, exp, Fake(), LEVELS).run(batch)
        assert exp["epochs"] == old + batch
    assert exp["state"]["done"] and exp["runs"] == 10
    assert [r["split"] for r in store.rows(key)].count("validation") == 2
    assert not any(r["start"].startswith("test") for r in store.rows(key))
    other, full = setup(tmp_path / "again")
    Engine(other, full, Fake(), LEVELS).run(4)
    for i in range(1, 5):
        for k, v in Engine(store, exp, None, []).load(i).params.items():
            np.testing.assert_array_equal(
                v, Engine(other, full, None, []).load(i).params[k]
            )
    assert len(store.all("model")) == 3
    test = experiment(
        store,
        "Замер",
        [m["id"] for m in store.all("model")],
        dict(CFG, stages=[dict(STAGE, levels=LEVELS[-1:])]),
        {},
        True,
    )
    Engine(store, test, Fake(), LEVELS).run(3)
    assert len(store.rows(test["id"])) == 3
    assert all(
        r["weights"] == store.get("model", r["model"])["weights"]
        and r["split"] == "test"
        for r in store.rows(test["id"])
    )


@pytest.mark.parametrize("color,memory", [(False, 16), (True, 0)])
def test_seek(tmp_path, color, memory):
    import cv2
    from mario_ai.lab.inspect import frames, render

    store, exp = setup(tmp_path)
    m = store.model(
        "Цвет",
        "",
        Network.random(
            dict(PRESETS["Small"], color=color, memory=memory), np.random.default_rng(2)
        ),
    )
    exp["models"] = [m["id"]]
    Engine(store, exp, Fake(), LEVELS).run(1)
    row = store.rows(exp["id"])[0]
    seq = frames(store, row, 0, 6)
    assert frames(store, row, 5, 1)["steps"][0] == seq["steps"][5]
    if memory:
        render(store, row, lambda: None)
        v = cv2.VideoCapture(str(store.file(row["id"], ".mp4")))
        assert v.read()[1].shape == (1080, 1920, 3)
        assert v.get(cv2.CAP_PROP_FRAME_COUNT) == 6
        v.release()
