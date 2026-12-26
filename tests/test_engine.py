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


def test_service(tmp_path, monkeypatch):
    from mario_ai.studio import Studio
    from mario_ai.lab import service
    import base64

    class Game(Fake):
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(service, "Snes", Game)
    for name in LEVELS + ["one.sfc", "core.dll"]:
        p = tmp_path / "game" / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(name)
    studio = Studio(tmp_path, core=tmp_path / "game/core.dll")
    lab = studio.lab
    m = lab.post("model", dict(name="Новая", a=PRESETS["Small"], seed=3))
    other = lab.post(
        "model",
        dict(
            name="Копия",
            file=base64.b64encode(lab.get("download", m)).decode(),
        ),
    )
    assert m["a"] == other["a"]
    cfg = dict(CFG, rom="one.sfc")
    args = dict(models=[m["id"]], cfg=cfg, batch=1, name="Серия")
    with pytest.raises(ValueError):
        lab.post(
            "train", dict(args, cfg=dict(cfg, stages=[dict(STAGE, levels=LEVELS[3:])]))
        )
    task = lab.post("train", args)
    studio.worker.join()
    assert not lab.job["error"]
    assert len(lab.get("history", task)["rows"]) == 2
    lab.post("resume", dict(task, batch=1))
    studio.worker.join()
    assert len(lab.get("history", task)["rows"]) == 5
    assert len(lab.get("weight", dict(task, name="buttons.weight", index=0))) == 2
    (studio.game / LEVELS[0]).write_text("изменение")
    with pytest.raises(ValueError):
        lab.post("resume", dict(task, batch=1))
    assert LEVELS[3] not in studio.catalog()["states"]


def test_comparison(tmp_path):
    from mario_ai.lab.compare import compare

    store, exp = setup(tmp_path)
    Engine(store, exp, Fake(), LEVELS).run(4)
    ids = [m["id"] for m in store.all("model")]
    results = compare(store, ids, None)
    assert results[0]["runs"] and all(r["fitness"] is None for r in results)
    test = experiment(
        store, "Тест", ids, dict(CFG, stages=[dict(STAGE, levels=LEVELS)]), {}, True
    )
    Engine(store, test, Fake(), LEVELS).run(3)
    results = compare(store, ids, test["id"])
    assert all(r["unseen"]["n"] == 1 and r["fitness"] is not None for r in results)


def test_rehearsal_and_no_recordings(tmp_path):
    store, exp = setup(tmp_path)
    exp["cfg"] = dict(
        CFG,
        stages=[
            dict(STAGE, generations=1),
            dict(STAGE, levels=LEVELS[:1], generations=1),
        ],
        repeat=1,
        record="off",
    )
    Engine(store, exp, Fake(), LEVELS).run(100)
    rows = store.rows(exp["id"])
    assert len(rows) == 12 and exp["epochs"] == 4
    assert all(r["recorded"] == (r["split"] == "validation") for r in rows)
    assert sum(r["split"] == "repeat" for r in rows) == 4
    assert store.candidate(exp["id"], 3)["parents"] == [
        store.history(exp["id"])["generations"][0]["winner"]
    ]


def test_pause_and_stop(tmp_path):
    from threading import Event
    from mario_ai.studio import Studio

    studio = Studio(tmp_path)
    started, ready, done = Event(), Event(), Event()

    def worker():
        started.set()
        ready.wait(3)
        studio.lab.control()
        done.set()

    for route in ("continue", "stop"):
        started.clear()
        ready.clear()
        done.clear()
        studio.lab.launch({}, worker)
        assert started.wait(2)
        studio.lab.post("pause", {})
        ready.set()
        assert not done.wait(0.15)
        studio.lab.post(route, {})
        studio.worker.join(3)
        assert done.is_set() == (route == "continue") and not studio.worker.is_alive()


def test_resume_during_validation(tmp_path):
    store, exp = setup(tmp_path)

    def interrupt():
        if exp["epochs"] == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        Engine(store, exp, Fake(), LEVELS, interrupt).run(2)
    assert exp["runs"] == 4
    exp = store.get("experiment", exp["id"])
    Engine(store, exp, Fake(), LEVELS).run(1)
    assert (
        exp["runs"] == 7
        and exp["epochs"] == 3
        and len(store.history(exp["id"])["generations"]) == 1
    )


def test_card_and_integrity(tmp_path):
    import base64
    from mario_ai.studio import Studio
    from mario_ai.lab.inspect import frames

    store, exp = setup(tmp_path / "logs" / "lab")
    Engine(store, exp, Fake(), LEVELS).run(2)
    lab = Studio(tmp_path).lab
    m = store.all("model")[0]
    payload = lab.get("download", m)
    imported = lab.post(
        "model", dict(name="Перенос", file=base64.b64encode(payload).decode())
    )
    info = lab.get("provenance", imported)
    assert info["cfg"] == CFG and info["id"] == m["id"]
    assert len(info["videos"]) == 3 and info["results"]["validation"]["n"] == 1
    assert not lab.get("card", imported)["videos"]
    row = store.rows(exp["id"])[0]
    with store.file(row["id"], ".bin").open("r+b") as log:
        log.write(b"\x00" * 90)
    with pytest.raises(ValueError):
        frames(store, row, 0, 1)
