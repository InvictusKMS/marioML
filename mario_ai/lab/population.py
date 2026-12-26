"""Детерминированный отбор только по завершённому поколению."""

import math

import numpy as np

from .network import Network, check, integer

GA = dict(
    elite=4,
    cross=12,
    light=8,
    strong=4,
    random=4,
    parents=12,
    mode="mixed",
    rate=0.2,
    sigma=0.08,
    strongFactor=4,
    patience=4,
    growth=1.5,
    maxFactor=6,
    diversity=0.025,
)


def size(g):
    n = sum(
        integer(g[k], 0, 512) for k in ("elite", "cross", "light", "strong", "random")
    )
    integer(n, 2, 512)
    integer(g["elite"], 1, n)
    integer(g["parents"], 2, n)
    integer(g["patience"], 1, 1000)
    check(g["mode"] in ("mixed", "neuron", "weight"))
    for k, lo, hi in [
        ("rate", 0, 1),
        ("sigma", 0, 5),
        ("strongFactor", 1, 50),
        ("growth", 1, 10),
        ("maxFactor", 1, 50),
        ("diversity", 0, 10),
    ]:
        check(lo <= g[k] <= hi, "Проверьте параметры мутации.")
    return n


def signature(net):
    # Bounded deterministic sample, equally represented layers.
    return np.concatenate(
        [v.ravel()[:: max(1, v.size // 64)][:64] for v in net.params.values()]
    )


def breed(a, b, mode, rate, sigma, rng):
    check(a.a == b.a, "Нельзя скрещивать разные архитектуры.")
    data = {}
    for key, x in a.params.items():
        y = b.params[key]
        if key.endswith(".weight"):
            fan = math.prod(x.shape[1:])
            n = len(x) // 3 if key.startswith("gru") else len(x)
            group = np.tile(rng.random(n) < 0.5, len(x) // n)
        if a is b:
            child = x.copy()
        elif mode == "weight":
            child = np.where(rng.random(x.shape) < 0.5, x, y)
        else:
            child = np.where(group.reshape(-1, *([1] * (x.ndim - 1))), x, y)
        if rate and sigma:
            mask = rng.random(x.shape) < rate
            child[mask] += rng.normal(0, sigma / math.sqrt(fan), mask.sum())
        data[key] = child
    return Network(a.a, data)


def individual(
    g, a, seed, generation, slot, previous, load, stale, diversity, source=None
):
    rng = np.random.default_rng([seed, generation, slot])
    info = dict(parents=[], kind="random", rate=0, sigma=0)
    if not previous:
        if source is not None and slot == 0:
            return source, dict(info, kind="source")
        return Network.random(a, rng), info
    # previous is sorted by goals, then multi-level fitness.
    if slot < g["elite"]:
        parent = previous[slot]
        return load(parent), dict(info, kind="elite", parents=[parent])
    offset = slot - g["elite"]
    for kind in ("cross", "light", "strong", "random"):
        if offset < g[kind]:
            break
        offset -= g[kind]
    if kind == "random":
        return Network.random(a, rng), info
    count = 2 if kind == "cross" else 1
    parents = rng.choice(previous[: g["parents"]], count, replace=False).tolist()
    mode = g["mode"]
    if mode == "mixed":
        mode = "weight" if offset % 2 else "neuron"
    factor = min(
        g["maxFactor"],
        g["growth"]
        ** min(20, stale // g["patience"] + int(diversity < g["diversity"])),
    )
    rate = min(1, g["rate"] * factor)
    sigma = g["sigma"] * factor * (g["strongFactor"] if kind == "strong" else 1)
    first = load(parents[0])
    second = load(parents[1]) if count == 2 else first
    return breed(first, second, mode, rate, sigma, rng), dict(
        parents=parents, kind=mode if count == 2 else kind, rate=rate, sigma=sigma
    )
