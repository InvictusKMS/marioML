"""Browser-facing data stays aligned with the episode and the original checkpoint."""

import base64
import json
import threading
from dataclasses import replace
from http.client import HTTPConnection

import numpy as np
import pytest

from mario_ai.inspection import PAGE
from mario_ai.models.pixel import PixelCNN, select_buttons
from mario_ai.perception.tracking import GameState
from mario_ai.server import make_server
from mario_ai.studio import Studio
from mario_ai.training.session import directory, train
from train import digest


class Frames:
    def reset(self):
        self.state = GameState(20, 0, 1, 0, 0, 20, 4, 0, False, 0)
        return np.zeros((84, 84), np.uint8), self.state

    def step(self, buttons):
        x = self.state.x + 1
        self.state = replace(self.state, x=x, animation=9 if x == PAGE + 4 else 0)
        return np.full((84, 84), x, np.uint8), self.state


@pytest.fixture
def studio(tmp_path):
    game = tmp_path / "game"
    (game / "levels").mkdir(parents=True)
    (game / "demo.sfc").write_bytes(b"test fixture")
    (game / "levels" / "start.000").touch()
    return Studio(tmp_path)


def test_seek_is_exact_and_preserves_the_input_stack(studio):
    root = studio.logs / "sample"
    config = {"limit": 6, "stall": 1, "seed": 2}
    train(Frames(), root, 1, config)
    params = {"series": "sample", "epoch": "1", "level": "1"}
    first = studio.get("/api/frames", dict(params, page=0))
    assert len(first["steps"]) == PAGE
    assert base64.b64decode(first["images"])[: 4 * 84 * 84] == bytes(4 * 84 * 84)
    data = studio.get("/api/frames", dict(params, page=1))
    assert len(data["steps"]) == 4
    assert data["start"] == PAGE
    stack = np.frombuffer(base64.b64decode(data["images"]), np.uint8).reshape(
        -1, 84, 84
    )
    assert stack[:, 0, 0].tolist() == list(range(PAGE - 3, PAGE + 4))
    net = PixelCNN.load(directory(root, 1) / "weights.npz")
    for i, step in enumerate(data["steps"]):
        _, hidden, scores = net.trace(stack[i : i + 4])
        np.testing.assert_allclose(step["hidden"], hidden)
        np.testing.assert_allclose(step["scores"], scores)
        assert step["pressed"] == select_buttons(scores).tolist()
        assert step["distance"] == PAGE + i + 1
    with pytest.raises(ValueError):
        studio.get("/api/frames", dict(params, page=2))
    block, legacy = studio.get("/api/weights", params)[0]
    assert not legacy and len(base64.b64decode(block)) == 7536 * 4
    expected = studio.snapshot("sample")
    assert studio.get("/api/series", dict(params, revision=expected["revision"])) == {
        "unchanged": True
    }
    stop = studio.logs / "stop"
    stop.touch()
    assert len(train(Frames(), root, 3, config, stop_file=stop)) == 1
    train(Frames(), root, 2, config)
    assert len(studio.snapshot("sample")["rows"]) == 2


def test_new_resume_transfer_and_stop(studio, tmp_path):
    args = {
        "series": "Моя серия",
        "new": True,
        "epochs": "5",
        "state": "@levels",
        "rom": "demo.sfc",
    }
    cmd = studio.command("train", args)
    assert "--levels" in cmd and "--state" not in cmd
    assert cmd[cmd.index("--coin-reward") + 1] == "40"
    assert cmd[cmd.index("--berry-reward") + 1] == "120"
    dest = studio.logs / args["series"]
    dest.mkdir(parents=True)
    (dest / "experiment.json").write_text(
        json.dumps({"rom_sha256": digest(studio.game / "demo.sfc")})
    )
    with pytest.raises(ValueError, match="занято"):
        studio.command("train", args)
    second = studio.command(
        "train", dict(args, series="B", state="levels/start.000", source=args["series"])
    )
    assert "--state" in second and "--from-training" in second
    resume = studio.command("train", {"series": args["series"], "epochs": 1000})
    assert "--limit" not in resume and "--rom" in resume
    studio.job = {"task": "train", "running": True}
    studio.stop_file = tmp_path / "stop"
    with pytest.raises(ValueError, match="Дождитесь"):
        studio.launch("train", args)
    studio.stop()
    assert studio.stop_file.is_file() and studio.job["stopping"]


def test_local_panel_accepts_only_project_inputs(studio):
    args = {
        "series": "s",
        "new": True,
        "epochs": 1,
        "rom": "demo.sfc",
        "state": "@levels",
    }
    for key, value in [
        ("series", "../logs"),
        ("state", "../start.000"),
        ("epochs", -1),
        ("rom", "../demo.sfc"),
        ("series", "CON"),
        ("source", "unknown"),
    ]:
        with pytest.raises(ValueError):
            studio.command("train", {**args, key: value})


def test_http_dashboard_video_ranges_and_origin(studio):
    root = studio.logs / "test"
    base = directory(root, 1)
    base.mkdir(parents=True)
    row = {"epoch": 1, "fitness": 12, "reason": "timeout"}
    (root / "experiment.json").write_text("{}")
    (base / "summary.json").write_text(json.dumps(row))
    (root / "best.json").write_text(
        json.dumps(dict(row, video="best.mp4", bytes=10, decisions=True))
    )
    (root / "best.mp4").write_bytes(b"0123456789")
    with make_server(studio, 0) as server:
        runner = threading.Thread(target=server.serve_forever)
        runner.start()

        def request(method, path, headers=None):
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                client.request(
                    method,
                    path,
                    headers=headers or {},
                    body=b"{}" if method == "POST" else None,
                )
                response = client.getresponse()
                return response.status, response.read(), response.headers
            finally:
                client.close()

        try:
            code, page, _ = request("GET", "/")
            assert code == 200 and b'id="root"' in page and b"/*EXPERIMENT*/" in page
            assert request("GET", "/api/catalog")[0] == 200
            path = "/api/movie?series=test&epoch=1"
            status, chunk, headers = request("GET", path, {"Range": "bytes=3-5"})
            assert (
                status == 206
                and chunk == b"345"
                and headers["Content-Range"] == "bytes 3-5/10"
            )
            assert request("GET", path, {"Range": "bytes=-3"})[1] == b"789"
            assert request("GET", path, {"Range": "bytes=19-"})[0] == 416
            assert request("HEAD", path)[1] == b""
            assert request("GET", "/game/demo.sfc")[0] == 404
            assert request("POST", "/api/stop")[0] == 403
            assert (
                request(
                    "POST",
                    "/api/stop",
                    {"X-MarioML": "studio", "Origin": "https://example.org"},
                )[0]
                == 403
            )
            assert request("POST", "/api/stop", {"X-MarioML": "studio"})[0] == 200
        finally:
            server.shutdown()
            runner.join()
