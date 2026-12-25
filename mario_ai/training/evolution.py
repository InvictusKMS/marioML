"""Steady-state evolution. Each candidate plays the same list of levels."""

import numpy as np

from mario_ai.models.pixel import LAYERS, PixelCNN

ELITES = 4
COIN_REWARD = 40
BERRY_REWARD = 120
GOAL_BONUS = 3000


def fitness(distance, seconds, reason, pickup_reward=0):
    # Also rank by completed levels so large custom bonuses cannot erase a goal.
    bonus = GOAL_BONUS if reason == "goal" else 0
    penalty = 15 if reason == "death" else 0
    return bonus + distance + pickup_reward - penalty - 0.1 * seconds


def leaders(history):
    def rank(row):
        return row.get("goals", int(row.get("reason") == "goal")), row["fitness"]

    return sorted(history, key=rank, reverse=True)[:ELITES]


def candidate(epoch, seed, history, load, *, warm=False):
    """Recreate the exact offspring on resume using an epoch-specific RNG."""
    rng = np.random.default_rng([seed, epoch])
    if len(history) < ELITES:
        if not warm:
            return PixelCNN.random(rng), [], 0.0
        # The transferred model is evaluated unchanged in epoch 1. Its three
        # mutated siblings start the population on the same set of levels.
        parents = [1, 1]
    else:
        parents = rng.choice(
            [r["epoch"] for r in leaders(history)], 2, replace=False
        ).tolist()
    a, b = [load(i).with_left().params for i in parents]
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
