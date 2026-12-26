"""Сравнение неизменяемых весов с отдельным срезом истории обучения."""

from statistics import fmean, pstdev
from .network import check


def summary(rows):
    if not rows:
        return {}
    c = [r["counts"] for r in rows]
    distances = [v["pixel"] for v in c]
    return dict(
        n=len(rows),
        mean=fmean(distances),
        best=max(distances),
        std=pstdev(distances),
        goal=fmean(v["goal"] for v in c) * 100,
        coins=fmean(v["coin"] for v in c),
        berries=fmean(v["berry"] for v in c),
        ms=sum(r["ms"] * r["frames"] for r in rows) / sum(r["frames"] for r in rows),
    )


def compare(store, ids, test):
    check(0 < len(ids) <= 32, "Выберите от 1 до 32 моделей.")
    results = []
    tests = []
    if test:
        exp = store.get("experiment", test)
        check(
            exp["test"] and exp["state"]["done"] and set(ids) <= set(exp["models"]),
            "Нужен общий завершённый тест.",
        )
        tests = store.rows(test)
    for key in ids:
        m = store.get("model", key)
        origin = m["origin"]
        train = []
        if origin:
            train = [
                r
                for r in store.rows(origin["exp"], end=origin["epoch"])
                if r["split"] == "train"
            ]
        frozen = [r for r in tests if r["model"] == key]
        exact = [r for r in train if r["weights"] == m["weights"]]
        wall = sum(r["wall"] for r in train)
        stats = summary(frozen or exact)
        values = [r["counts"]["pixel"] for r in (frozen or exact)]
        results.append(
            dict(
                id=key,
                stats=stats,
                values=values,
                seconds=wall,
                runs=len(train),
                efficiency=(max(values) - train[0]["counts"]["pixel"]) / len(train)
                if train and values and not test
                else None,
                familiar=summary(
                    [
                        r
                        for r in frozen
                        if r["start"].split("/")[0].lower()
                        not in ("test", "validation")
                    ]
                ),
                unseen=summary(
                    [r for r in frozen if r["start"].lower().startswith("test/")]
                ),
                fitness=fmean(r["fitness"] for r in frozen) if frozen else None,
            )
        )
    return results
