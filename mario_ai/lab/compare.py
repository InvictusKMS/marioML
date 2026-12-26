"""Сравнение неизменяемых весов с отдельным срезом истории обучения."""

import json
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
        exact = []
        wall = runs = 0
        baseline = None
        if origin:
            with store.db() as db:
                args = (origin["exp"], origin["epoch"])
                where = " FROM runs WHERE exp=? AND epoch<=? AND split='train'"
                runs, wall = db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(json_extract(data,'$.wall')),0)"
                    + where,
                    args,
                ).fetchone()
                first = db.execute(
                    "SELECT AVG(json_extract(data,'$.counts.pixel')) FROM runs WHERE exp=? AND epoch=1 AND split='train'",
                    (origin["exp"],),
                ).fetchone()
                baseline = first[0]
                exact = [
                    json.loads(data)
                    for (data,) in db.execute(
                        "SELECT data" + where + " AND epoch=? ORDER BY rowid",
                        (*args, origin["epoch"]),
                    )
                ]
        else:
            with store.db() as db:
                exact = [
                    json.loads(data)
                    for (data,) in db.execute(
                        "SELECT data FROM runs WHERE json_extract(data,'$.weights')=? AND split='train' ORDER BY rowid",
                        (m["weights"],),
                    )
                ]
        frozen = [r for r in tests if r["model"] == key]
        stats = summary(frozen or exact)
        values = [r["counts"]["pixel"] for r in (frozen or exact)]
        results.append(
            dict(
                id=key,
                stats=stats,
                values=values,
                seconds=wall,
                runs=runs,
                efficiency=(fmean(values) - baseline) / runs
                if runs and values and not test and baseline is not None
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
