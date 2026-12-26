"""Проверка потока через HTTP, включая обрыв журнала после начала ответа."""

import json
from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Thread

from test_engine import LEVELS, Engine, Fake, setup

from mario_ai.lab.episode import layout
from mario_ai.lab.inspect import frames
from mario_ai.server import make_server
from mario_ai.studio import Studio


@contextmanager
def client(root):
    with make_server(Studio(root), 0) as srv:
        worker = Thread(target=srv.serve_forever)
        worker.start()
        conn = HTTPConnection("127.0.0.1", srv.server_port, timeout=15)
        try:
            yield conn
        finally:
            conn.close()
            srv.shutdown()
            worker.join()


def record(root):
    store, exp = setup(root / "logs" / "lab")
    engine = Engine(store, exp, Fake(), LEVELS)
    engine.run(1)
    row = store.rows(exp["id"])[0]
    return store, row, layout(engine.load(1))


def test_http_stream_matches_full_stacks_and_seek(tmp_path):
    store, row, _ = record(tmp_path)
    path = f"/api/lab/playback?id={row['id']}"
    reference = frames(store, row, 0, 6)
    with client(tmp_path) as conn:
        for start in (0, 4, 2):
            conn.request("GET", f"{path}&start={start}&count=60")
            response = conn.getresponse()
            assert response.status == 200
            assert response.headers.get_content_type() == "application/x-ndjson"
            stack = []
            for index in range(start, 6):
                packet = json.loads(response.readline())
                assert packet["frame"] == index
                assert packet["buttons"] == reference["buttons"]
                assert packet["bias"] == reference["bias"]
                step = packet["step"]
                assert len(step["inputs"]) == (4 if index == start else 1)
                stack = stack[1:] + step["inputs"]
                assert dict(step, inputs=stack) == reference["steps"][index]
            assert not response.read()
        for start, count in ((-1, 1), (6, 1), (0, 61)):
            conn.request("GET", f"{path}&start={start}&count={count}")
            response = conn.getresponse()
            assert response.status == 400 and json.loads(response.read())["error"]


def test_stream_never_displays_unverified_frame(tmp_path):
    store, row, dtype = record(tmp_path)
    with store.file(row["id"], ".bin").open("r+b") as log:
        log.truncate(dtype.itemsize * 2)
    with client(tmp_path) as conn:
        conn.request("GET", f"/api/lab/playback?id={row['id']}&start=0&count=6")
        response = conn.getresponse()
        assert response.status == 200
        packets = [json.loads(line) for line in response]
        assert [p["frame"] for p in packets[:-1]] == [0, 1]
        assert "журнала" in packets[-1]["error"]


def test_milestones_across_batches_and_starts(tmp_path):
    import numpy as np
    from test_engine import CFG, STAGE

    from mario_ai.lab.network import PRESETS, Network
    from mario_ai.lab.program import validate

    store, exp = setup(tmp_path)
    a = dict(PRESETS["Small"], conv=[], dense=[], width=8, height=8)
    model = store.model("Сеть", "", Network.random(a, np.random.default_rng(7)))
    exp["models"] = [model["id"]]
    exp["cfg"] = dict(
        CFG,
        stages=[dict(STAGE, generations=120)],
        validate=0,
        checkpoint=100,
        record="milestones",
    )
    validate(exp["cfg"], LEVELS[:2], LEVELS[2:3])
    Engine(store, exp, Fake(), LEVELS).run(99)
    saved = store.get("experiment", exp["id"])
    Engine(store, saved, Fake(), LEVELS).run(102)
    recorded = [r for r in store.rows(exp["id"]) if r["recorded"]]
    assert [(r["epoch"], r["start"]) for r in recorded] == [
        (i, level) for i in (1, 101, 201) for level in LEVELS[:2]
    ]
    for r in recorded:
        assert frames(store, r, 0, 1)["graph"] == []


def test_graph_order_and_grouped_contributions(tmp_path):
    import numpy as np

    from mario_ai.lab.network import PRESETS, Network
    from mario_ai.lab.preview import output_terms, topology

    for changes, names in [
        (
            {"color": True, "memory": 5, "position": "before"},
            ["conv1", "conv2", "gru", "hidden"],
        ),
        ({"dense": []}, ["conv1", "conv2"]),
        ({"conv": [], "dense": [], "color": True}, []),
        (
            {"conv": [], "memory": 6, "dense": PRESETS["Small"]["dense"] * 2},
            ["hidden", "hidden2", "gru"],
        ),
    ]:
        a = dict(PRESETS["Small"], **changes)
        net = Network.random(a, np.random.default_rng(4))
        graph = topology(net)
        assert [layer["name"] for layer in graph] == names
        groups = a["frames"]
        for layer in graph:
            assert all(0 <= j < groups for ids in layer["incoming"] for j in ids)
            groups = len(layer["incoming"])
        h = np.random.default_rng(1).random(net.params["buttons.weight"].shape[1])
        terms = output_terms(net, h, groups)
        assert terms.shape == (len(net.buttons), groups)
        assert np.allclose(terms.sum(axis=1), net.params["buttons.weight"] @ h)


def test_http_comparison_matches_decisions_and_freezes_shorter_run(tmp_path):
    from dataclasses import replace

    from test_engine import CFG, STAGE

    class Short(Fake):
        def play_keys(self, keys, tick):
            self.i += 1
            self.s = replace(self.s, x=self.i, animation=9 if self.i == 2 else 0)
            tick(self.s)
            return self.s

    store, exp = setup(tmp_path / "logs" / "lab")
    exp["cfg"] = dict(CFG, stages=[dict(STAGE, generations=8)], validate=0)
    Engine(store, exp, Short(), LEVELS).run(1)
    Engine(store, exp, Fake(), LEVELS).run(10)
    rows = store.rows(exp["id"])
    same = rows[::2]
    assert [r["frames"] for r in same][:2] == [2, 6]
    reference = [frames(store, r, 0, r["frames"]) for r in same[:10]]
    with client(tmp_path) as conn:

        def request(items, start=0, stride=1):
            keys = ",".join(r["id"] for r in items)
            conn.request(
                "GET",
                f"/api/lab/comparison?id={keys}&start={start}&count=60&stride={stride}",
            )
            return conn.getresponse()

        for start, stride in ((0, 1), (4, 1), (0, 2), (1, 2)):
            response = request(same[:10], start, stride)
            assert response.status == 200
            tracks = [None] * 10
            for i in [*range(start, 5, stride), 5]:
                packet = json.loads(response.readline())
                assert packet["frame"] == i and len(packet["tracks"]) == 10
                for j, item in enumerate(packet["tracks"]):
                    if i == start:
                        assert item["graph"] == reference[j]["graph"]
                    if item is not None:
                        tracks[j] = item
                    frame = min(i, same[j]["frames"] - 1)
                    assert tracks[j]["frame"] == frame
                    step = tracks[j]["step"]
                    ref = reference[j]["steps"][frame]
                    for field in (
                        "activity",
                        "hidden",
                        "scores",
                        "pressed",
                        "distance",
                    ):
                        assert step[field] == ref[field]
                    for terms, top in zip(ref["terms"], step["strongest"]):
                        assert all(terms[k] == value for k, value in top)
                    assert "maps" not in step and "inputs" not in step
            assert not response.read()
        for items in (same, rows[:2], same[:1] * 2):
            bad = request(items)
            assert bad.status == 400 and json.loads(bad.read())["error"]
        # Damage only the second decision. Even at reduced preview frequency
        # a mismatched decision must stop the stream before showing frame 3.
        dtype = layout(Engine(store, exp, Fake(), LEVELS).load(2))
        with store.file(same[1]["id"], ".bin").open("r+b") as log:
            log.seek(dtype.itemsize)
            log.write(bytes(dtype.itemsize))
        response = request(same[:2], stride=2)
        assert json.loads(response.readline())["frame"] == 0
        assert "журнала" in json.loads(response.readline())["error"]


def test_preview_matches_replay_and_survives_missing_cache(tmp_path, monkeypatch):
    import pytest

    from mario_ai.lab.inspect import preview_packets
    from mario_ai.lab.preview import cached_range

    store, row, dtype = record(tmp_path)
    cached = cached_range(store, row, 1, 6, 2)
    assert cached and [p["frame"] for p in cached] == [1, 3, 5]
    assert cached == list(preview_packets(store, dict(row, preview=None), 1, 5, 2))
    path = store.file(row["id"], ".preview")
    path.write_bytes(b"broken")
    assert cached_range(store, row, 1, 6, 2) is None
    assert cached == list(preview_packets(store, row, 1, 5, 2))
    store, row, dtype = record(tmp_path / "changed")
    assert row["preview"]
    with store.file(row["id"], ".bin").open("r+b") as out:
        out.truncate(dtype.itemsize)
    with pytest.raises(ValueError, match="журнала"):
        list(preview_packets(store, row, 0, 6, 2))

    monkeypatch.setattr("mario_ai.lab.preview.LIMIT", 1)
    store, row, dtype = record(tmp_path / "small")
    assert "preview" not in row
    assert len(list(preview_packets(store, row, 0, 6, 1))) == 6
