"""Метаданные и неизменяемые снимки. В индекс попадают только закрытые файлы."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from uuid import uuid4

from mario_ai.training.storage import retry_locked

from .network import Network, check, plan


def uid():
    return uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def title(s):
    check(
        isinstance(s, str) and 0 < len(s.strip()) <= 100,
        "Введите название до 100 знаков.",
    )
    return s.strip()


class Store:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS documents(kind TEXT,id TEXT PRIMARY KEY,data TEXT);
            CREATE TABLE IF NOT EXISTS candidates(exp TEXT,epoch INTEGER,weights TEXT,data TEXT,PRIMARY KEY(exp,epoch));
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,exp TEXT,epoch INTEGER,split TEXT,level TEXT,data TEXT,
                 UNIQUE(exp,epoch,split,level));
            CREATE INDEX IF NOT EXISTS run_pages ON runs(exp);
            CREATE INDEX IF NOT EXISTS by_weights ON runs(json_extract(data,'$.weights'));
            CREATE TABLE IF NOT EXISTS generations(exp TEXT,num INTEGER,data TEXT,PRIMARY KEY(exp,num));
            """)

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.root / "index.db", timeout=15)) as conn, conn:
            yield conn

    def file(self, key, suffix=".npz"):
        check(
            len(key) == 32 and all(c in "0123456789abcdef" for c in key),
            "Неверный идентификатор.",
        )
        folder = self.root / key[:2]
        folder.mkdir(exist_ok=True)
        return folder / (key + suffix)

    def weights(self, net):
        key = uid()
        path = self.file(key)
        tmp = path.with_suffix(".part.npz")
        net.save(tmp)
        retry_locked(tmp.replace, path)
        return key

    def get(self, kind, key):
        with self.db() as db:
            row = db.execute(
                "SELECT data FROM documents WHERE kind=? AND id=?", (kind, key)
            ).fetchone()
        check(row, "Объект не найден.")
        return json.loads(row[0])

    def all(self, kind):
        with self.db() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT data FROM documents WHERE kind=? ORDER BY rowid DESC",
                    (kind,),
                )
            ]

    def put(self, kind, obj, db=None):
        if db is None:
            with self.db() as conn:
                return self.put(kind, obj, conn)
        db.execute(
            "INSERT INTO documents VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data WHERE kind=excluded.kind",
            (kind, obj["id"], dump(obj)),
        )
        return obj

    def model(
        self, name, description, net=None, weights=None, origin=None, imported=None
    ):
        name = title(name)
        if net is None:
            net = Network.load(self.file(weights))
        if weights is None:
            weights = self.weights(net)
        if imported:
            self.put("provenance", dict(id=weights, card=imported))
        return self.put(
            "model",
            dict(
                id=uid(),
                name=name,
                description=str(description)[:2000],
                created=now(),
                a=net.a,
                parameters=net.info["parameters"],
                weights=weights,
                origin=origin,
                imported=bool(imported),
                archived=False,
            ),
        )

    def save_architecture(self, body):
        plan(body["a"])
        key = self.get("architecture", body["id"])["id"] if body.get("id") else uid()
        return self.put(
            "architecture", dict(id=key, name=title(body["name"]), a=body["a"])
        )

    def candidate(self, exp, epoch):
        with self.db() as db:
            row = db.execute(
                "SELECT weights,data FROM candidates WHERE exp=? AND epoch=?",
                (exp, epoch),
            ).fetchone()
            return dict(json.loads(row[1]), weights=row[0]) if row else None

    def rows(self, exp, start=0, end=2**53):
        with self.db() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT data FROM runs WHERE exp=? AND epoch BETWEEN ? AND ? ORDER BY epoch,rowid",
                    (exp, start, end),
                )
            ]

    def run(self, key):
        with self.db() as db:
            row = db.execute("SELECT data FROM runs WHERE id=?", (key,)).fetchone()
            check(row, "Нет такого забега.")
            return json.loads(row[0])

    def history(self, key, after=0, generation=0):
        with self.db() as db:
            rows = [
                dict(json.loads(data), cursor=i)
                for i, data in db.execute(
                    "SELECT rowid,data FROM runs WHERE exp=? AND rowid>? ORDER BY rowid LIMIT 1000",
                    (key, after),
                )
            ]
            generations = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT data FROM generations WHERE exp=? AND num>? ORDER BY num",
                    (key, generation),
                )
            ]
        return dict(rows=rows, generations=generations)
