"""Независимый от политики журнал событий. Один вызов на такт SNES."""

from collections import Counter, defaultdict

from mario_ai.perception.tracking import Pickups

REWARDS = dict(
    pixel=1,
    coin=50,
    mount=300,
    ride=30,
    berry=250,
    loss=-100,
    mushroom=100,
    life=200,
    death=-150,
    goal=3000,
    second=-0.1,
)


class Events:
    def __init__(self, start):
        self.prev = start
        self.mounted = start.riding
        self.dropped_mushrooms = 0
        self.high = {}
        self.visits = defaultdict(Counter)
        self.current = Counter()
        self.counts = Counter()
        self.max_lives = start.lives
        self.high[(start.level, start.sprites)] = start.x

    def tick(self, s):
        p, self.prev = self.prev, s
        key = (s.level, s.sprites)
        if (
            not s.in_level
            or not p.in_level
            or (p.level, p.sprites, p.room) != (s.level, s.sprites, s.room)
        ):
            if s.in_level:
                self.high[key] = max(self.high.get(key, s.x), s.x)
            self.current.clear()
            self.max_lives = max(self.max_lives, s.lives)
            self.mounted |= s.riding
            return
        if s.paused:
            return
        c = self.counts
        dx = s.x - p.x
        if 0 < dx <= 16:
            gain = max(0, s.x - max(p.x, self.high[key]))
            c["pixel"] += gain
            if s.riding and p.riding:
                c["mounted_px"] += gain
        self.high[key] = max(self.high[key], s.x)
        if not p.riding and s.riding:
            c["mounts"] += 1
            if not self.mounted:
                c["mount"] = 1
            self.mounted = True
        if p.riding and not s.riding:
            c["loss"] += 1
        if s.riding and s.tongue > p.tongue:
            c["tongues"] += 1
        if s.lives > self.max_lives:
            c["life"] += int(s.lives == p.lives + 1)
            self.max_lives = s.lives
        items = Pickups()
        items.update(p, s)
        mushroom = (p.power == 0 and s.power == 1) or (
            s.reserve == 1 and p.reserve != 1 and s.power == p.power
        )
        # Don't pay for dropping and catching a reserve item repeatedly.
        if p.reserve == 1 and s.reserve == 0:
            self.dropped_mushrooms += 1
        if mushroom and self.dropped_mushrooms:
            self.dropped_mushrooms -= 1
            mushroom = False
        # A second visit can only improve the highest count for this room.
        for name, n in [
            ("coin", items.coins),
            ("berry", items.berries),
            ("mushroom", int(mushroom)),
            ("upgrades", int(mushroom or (s.power in (2, 3) and s.power != p.power))),
        ]:
            if n:
                self.current[name] += n
                best = self.visits[key]
                c[name] += max(0, self.current[name] - best[name])
                best[name] = max(best[name], self.current[name])

    def result(self, reason, seconds, coefficients):
        counts = dict.fromkeys(
            [*REWARDS, "mounted_px", "mounts", "tongues", "upgrades"], 0
        )
        counts.update(self.counts)
        counts.update(
            goal=int(reason == "goal"),
            death=int(reason == "death"),
            second=seconds,
            ride=counts["mounted_px"] // 100,
        )
        contributions = {k: round(v * counts[k], 6) for k, v in coefficients.items()}
        return dict(
            counts=counts,
            rewards=contributions,
            fitness=round(sum(contributions.values()), 6),
            level=self.prev.level,
            room=self.prev.sprites,
            x=self.prev.x,
            y=self.prev.y,
            reason=reason,
        )
