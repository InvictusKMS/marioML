"""A small pixel policy. Evolution only needs forward passes, so NumPy suffices."""

from pathlib import Path

import numpy as np

BUTTONS = ("right", "y", "b")
SIZE, STACK = 84, 4
MAPS, GRID, HIDDEN = 8, 7, 12
LAYERS = {
    "conv1": (8, STACK, 6, 6),
    "conv2": (MAPS, 8, 5, 5),
    "hidden": (HIDDEN, MAPS * GRID * GRID),
    "buttons": (len(BUTTONS), HIDDEN),
}
SHAPES = {
    f"{name}.{param}": dims
    for name, shape in LAYERS.items()
    for param, dims in (("weight", shape), ("bias", shape[:1]))
}


def _conv(x, w, b, stride):
    # One-pixel zero padding. Each row of patches is one receptive field.
    size = w.shape[-1]
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size), axis=(1, 2)
    )
    windows = windows[:, ::stride, ::stride]
    patches = windows.transpose(1, 2, 0, 3, 4).reshape(-1, w[0].size)
    result = patches @ w.reshape(len(w), -1).T + b
    return np.maximum(result, 0).T.reshape(len(w), *windows.shape[1:3])


class PixelCNN:
    def __init__(self, params):
        if params.keys() != SHAPES.keys():
            raise ValueError("Нужен файл весов PixelCNN для Super Mario World.")
        self.params = {}
        for key, shape in SHAPES.items():
            values = np.asarray(params[key], dtype=np.float32)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Некорректные веса {key}")
            self.params[key] = values

    @classmethod
    def random(cls, rng):
        params = {}
        for name, shape in LAYERS.items():
            params[name + ".weight"] = rng.normal(
                0, (2 / np.prod(shape[1:])) ** 0.5, shape
            ).astype("f")
            params[name + ".bias"] = np.zeros(shape[0], "f")
        return cls(params)

    def trace(self, pixels):
        if pixels.shape != (STACK, SIZE, SIZE):
            raise ValueError("Нужны четыре последовательных кадра 84×84.")
        p = self.params
        x = pixels.astype("f") / 255
        first = _conv(x, p["conv1.weight"], p["conv1.bias"], 4)
        maps = _conv(first, p["conv2.weight"], p["conv2.bias"], 3)
        hidden = np.tanh(p["hidden.weight"] @ maps.ravel() + p["hidden.bias"])
        logits = p["buttons.weight"] @ hidden + p["buttons.bias"]
        scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        return maps, hidden, scores

    def save(self, path: Path):
        np.savez_compressed(path, **self.params)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            return cls(dict(data))


def contribution_parts(net, maps, hidden):
    """Each edge is an additive term before the respective nonlinearity."""
    weights = net.params["hidden.weight"].reshape(HIDDEN, MAPS, GRID, GRID)
    incoming = np.einsum("nmij,mij->nm", weights, maps)
    outgoing = net.params["buttons.weight"] * hidden
    return incoming, outgoing
