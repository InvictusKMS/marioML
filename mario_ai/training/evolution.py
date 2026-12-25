"""Steady-state evolution. One candidate plays one complete episode per epoch."""

import numpy as np

from mario_ai.models.pixel import LAYERS, PixelCNN

ELITES = 4


def fitness(distance, seconds, reason):
    # A goal outranks all unfinished runs. Compare progress before elapsed time.
    bonus = 100000 if reason == "goal" else 0
    penalty = 15 if reason == "death" else 0
    return bonus + distance - penalty - 0.1 * seconds


def leaders(history):
    return sorted(history, key=lambda row: row["fitness"], reverse=True)[:ELITES]


def candidate(epoch, seed, history, load):
    """Recreate the exact offspring on resume using an epoch-specific RNG."""
    rng = np.random.default_rng([seed, epoch])
    if len(history) < ELITES:
        return PixelCNN.random(rng), [], 0.0
    parents = rng.choice(
        [r["epoch"] for r in leaders(history)], 2, replace=False
    ).tolist()
    a, b = [load(i).params for i in parents]
    sigma = float(rng.choice([0.03, 0.08, 0.18, 0.35]))
    new = {}
    for name, shape in LAYERS.items():
        # Inherit each filter (or neuron) and its bias as one unit.
        use_a = rng.random(shape[0]) < 0.5
        for kind in ("weight", "bias"):
            key = name + "." + kind
            mask = use_a.reshape(-1, *([1] * (a[key].ndim - 1)))
            child = np.where(mask, a[key], b[key])
            noise = rng.normal(0, sigma / np.sqrt(np.prod(shape[1:])), child.shape)
            child += noise * (rng.random(child.shape) < 0.2)
            new[key] = child
    return PixelCNN(new), parents, sigma
