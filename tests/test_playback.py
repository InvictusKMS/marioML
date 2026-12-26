"""Проверка потока через HTTP, включая обрыв журнала после начала ответа."""

import json
from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Thread

from mario_ai.lab.inspect import frames
from mario_ai.lab.episode import layout
from mario_ai.server import make_server
from mario_ai.studio import Studio
from test_engine import Engine, Fake, LEVELS, setup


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
