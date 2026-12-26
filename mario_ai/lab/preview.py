"""Optional indexed previews for simultaneous playback of training milestones."""

import base64
import json
import zlib
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import cv2
import numpy as np

from .store import dump


def topology(net):
    """Strongest inbound weight groups per unit, in actual inference order.

    Group input pixels by frame, convolutional activations by feature map and
    the external weights of the three GRU gates by memory unit. Hidden edges
    describe connectivity, not a decomposition of a nonlinear activation.
    """
    previous = net.a["frames"]
    graph = []
    for layer in net.info["layers"][1:-1]:
        name = layer["name"]
        size = layer["shape"][0]
        weights = net.params[name + ".weight"]
        if name == "gru":
            weights = weights[:, :-size].reshape(3, size, -1).transpose(1, 0, 2)
            weights = weights.reshape(size, 3, previous, -1).transpose(0, 2, 1, 3)
        strength = np.abs(weights.reshape(size, previous, -1)).sum(axis=2)
        n = min(previous, 4)
        top = np.argpartition(-strength, n - 1, axis=1)[:, :n]
        incoming = [
            [
                int(j)
                for j in sorted(ids, key=lambda j: -strength[i, j])
                if strength[i, j] > 0
            ]
            for i, ids in enumerate(top)
        ]
        graph.append(dict(name=name, incoming=incoming))
        previous = size
    return graph


def signals(stack, layers):
    # One value per input frame / filter. Dense and GRU values are in hidden.
    return {
        "input": [float(x.mean() / 255) for x in stack],
        **{k: v.mean(axis=(1, 2)).tolist() for k, v in layers.items() if v.ndim == 3},
    }


def output_terms(net, h, groups):
    """Exact signed contributions before the output bias, grouped like the graph."""
    terms = (net.params["buttons.weight"] * h).reshape(len(net.buttons), groups, -1)
    return terms.sum(axis=2) if terms.shape[2] > 1 else terms[:, :, 0]


def preview_image(rgb):
    if rgb.shape[1] > 160:
        rgb = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return base64.b64encode(
        cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 84])[1]
    ).decode()


def decision(i, net, rgb, stack, layers, h, scores, keys, distance, preview):
    groups = len(next(reversed(layers.values()))) if layers else len(stack)
    terms = output_terms(net, h, groups)
    step = dict(
        activity=signals(stack, layers),
        hidden={k: v.tolist() for k, v in layers.items() if v.ndim == 1},
        scores=scores.tolist(),
        pressed=keys,
        distance=distance,
    )
    if preview:
        top = np.argpartition(-abs(terms), min(4, groups) - 1, axis=1)[:, :4]
        step["strongest"] = [
            [[int(j), float(values[j])] for j in ids] for values, ids in zip(terms, top)
        ]
        step["image"] = preview_image(rgb)
    else:
        step["terms"] = terms.tolist()
    return dict(frame=i, buttons=net.buttons, step=step)


# Each ZIP member has a CRC and covers half a second. The cache is dispensable:
# the MKV, journal and weights remain the source for the full decision view.
CHUNK = 15
LIMIT = 32 * 1024**2


def preview_signature(path, weights):
    items = [path, path.with_suffix(".bin"), weights, path.with_suffix(".preview")]
    return [[v.st_size, str(v.st_mtime_ns)] for v in (p.stat() for p in items)]


class Preview:
    def __init__(self, path):
        self.path = path.with_suffix(".preview")
        self.batch = []
        self.archive = None
        self.ready = False

    def __enter__(self):
        try:
            self.archive = ZipFile(
                self.path, "w", compression=ZIP_DEFLATED, compresslevel=1
            )
        except OSError:
            pass
        return self

    def flush(self):
        if self.batch:
            self.archive.writestr(
                str(self.batch[0]["frame"] // CHUNK), dump(self.batch)
            )
            self.batch.clear()

    def capture(self, i, net, *data):
        if not self.archive or self.archive.fp is None:
            return
        try:
            if not i:
                self.archive.writestr("graph", dump(topology(net)))
            self.batch.append(decision(i, net, *data, preview=True))
            if len(self.batch) == CHUNK:
                self.flush()
                if self.archive.fp.tell() > LIMIT:
                    self.archive.close()
        except OSError:
            self.close()

    def close(self):
        if self.archive:
            try:
                self.archive.close()
            except OSError:
                pass

    def __exit__(self, exc_type, *_):
        try:
            if not exc_type and self.archive and self.archive.fp:
                self.flush()
                self.archive.close()
                self.ready = self.path.stat().st_size <= LIMIT
        except OSError:
            pass
        finally:
            self.close()


def cached_range(store, row, start, end, stride):
    if not row.get("preview"):
        return None
    path = store.file(row["id"], ".mkv")
    try:
        if row["preview"] != preview_signature(path, store.file(row["weights"])):
            return None
        result = []
        with ZipFile(path.with_suffix(".preview")) as archive:
            for offset in range(start // CHUNK, (end - 1) // CHUNK + 1):
                data = json.loads(archive.read(str(offset)))
                for packet in data:
                    i = packet["frame"]
                    if start <= i < end and ((i - start) % stride == 0 or i == end - 1):
                        result.append(packet)
            result[0]["graph"] = json.loads(archive.read("graph"))
        if [v["frame"] for v in result] == [*range(start, end - 1, stride), end - 1]:
            return result
    except (
        OSError,
        BadZipFile,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        zlib.error,
    ):
        pass
    return None
