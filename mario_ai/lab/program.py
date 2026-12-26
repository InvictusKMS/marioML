"""Проверка программ и переходы между этапами."""

from .network import check, integer
from .population import size
from .rewards import REWARDS

CRITERIA = (
    "pixel",
    "coin",
    "mount",
    "ride",
    "berry",
    "mushroom",
    "life",
    "goal",
    "fitness",
)


def validate(cfg, train, validation):
    integer(cfg["seed"], 0, 2**32 - 1)
    integer(cfg["stall"], 1, 3600)
    integer(cfg["repeat"], 0, 10000)
    integer(cfg["validate"], 0, 10000)
    integer(cfg["checkpoint"], 1, 10000)
    check(cfg["record"] in ("all", "milestones", "first", "off"))
    size(cfg["ga"])
    check(
        set(cfg["validation"]) <= set(validation),
        "Для валидации нужны старты из game/validation.",
    )
    check(1 <= len(cfg["stages"]) <= 50, "Добавьте этап.")
    for stage in cfg["stages"]:
        check(
            isinstance(stage["name"], str) and 0 < len(stage["name"].strip()) <= 100,
            "Укажите название этапа.",
        )
        check(
            stage["levels"]
            and set(stage["levels"]) <= set(train)
            and len(set(stage["levels"])) == len(stage["levels"]),
            "Выберите уникальные тренировочные старты.",
        )
        integer(stage["limit"], 1, 3600)
        integer(stage["generations"], 1, 1000000)
        check(
            stage["criterion"] in CRITERIA
            and 0 <= stage["percent"] <= 100
            and abs(stage["target"]) <= 1e10
        )
        check(
            stage["rewards"].keys() == REWARDS.keys()
            and all(abs(v) <= 1e6 for v in stage["rewards"].values()),
            "Проверьте коэффициенты наград.",
        )


def schedule(cfg, state):
    index = state["stage"]
    active = cfg["stages"][index]
    runs = [(level, active, "train") for level in active["levels"]]
    if index and cfg["repeat"] and state["local"] % cfg["repeat"] == 0:
        earlier = cfg["stages"][(state["local"] // cfg["repeat"] - 1) % index]
        runs.extend((level, earlier, "repeat") for level in earlier["levels"])
    return runs


def rank(runs):
    scores = [r["fitness"] for r in runs]
    return (
        sum(r["reason"] == "goal" for r in runs),
        round(0.75 * sum(scores) / len(scores) + 0.25 * min(scores), 6),
    )


def initial():
    return dict(
        stage=0,
        local=1,
        generation=1,
        previous=[],
        stale=0,
        best=None,
        diversity=0,
        done=False,
    )


def advance(cfg, state, rows, diversity):
    stage = cfg["stages"][state["stage"]]
    active = [r for r in rows if r["split"] == "train"]
    k = stage["criterion"]
    success = (
        100
        * sum(
            (r["fitness"] if k == "fitness" else r["counts"][k]) >= stage["target"]
            for r in active
        )
        / len(active)
    )
    groups = {}
    for row in rows:
        groups.setdefault(row["epoch"], []).append(row)
    ranked = sorted(groups, key=lambda i: rank(groups[i]), reverse=True)
    # Compare only the core levels when rehearsal changes the task.
    score = max(
        rank([r for r in runs if r["split"] == "train"]) for runs in groups.values()
    )
    improved = state["best"] is None or tuple(state["best"]) < score
    new = dict(
        state,
        generation=state["generation"] + 1,
        local=state["local"] + 1,
        previous=ranked,
        diversity=diversity,
        stale=0 if improved else state["stale"] + 1,
        best=score if improved else state["best"],
    )
    passed = success >= stage["percent"]
    if passed or state["local"] >= stage["generations"]:
        if state["stage"] + 1 < len(cfg["stages"]):
            new.update(stage=state["stage"] + 1, local=1, stale=0, best=None)
        else:
            new["done"] = True
    return new, dict(
        generation=state["generation"],
        stage=state["stage"],
        winner=ranked[0],
        success=success,
        passed=passed,
        diversity=diversity,
        stale=new["stale"],
        score=rank(groups[ranked[0]]),
    )
