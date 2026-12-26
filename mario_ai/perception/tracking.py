"""Coordinates and lifecycle of one Super Mario World attempt."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GameState:
    mode: int
    animation: int
    level: int
    room: int
    x: int
    y: int
    lives: int
    coins: int
    paused: bool
    goal_timer: int
    red_berries: int = 0
    pink_berries: int = 0
    eating_berry: int = 0
    riding: bool = False
    power: int = 0
    reserve: int = 0
    sprites: int = 0
    tongue: int = 0

    @classmethod
    def from_wram(cls, data: bytes) -> "GameState":
        # SMW Central RAM map. Offsets are relative to SNES bank $7E.
        return cls(
            riding=bool(data[0x187A]) if len(data) > 0x187A else False,
            power=data[0x19],
            reserve=data[0xDC2],
            sprites=int.from_bytes(data[0xCE:0xD1], "little"),
            tongue=data[0x14A3] if len(data) > 0x14A3 else 0,
            mode=data[0x0100],
            animation=data[0x71],
            level=data[0x13BF],
            room=data[0x141A],
            x=int.from_bytes(data[0x94:0x96], "little", signed=True),
            y=int.from_bytes(data[0x96:0x98], "little", signed=True),
            lives=(data[0x0DBE] + 1) % 256,
            coins=data[0x0DBF],
            paused=bool(data[0x13D4]),
            goal_timer=data[0x1493],
            # Short manual capture buffers from the original recorder end at $1493.
            red_berries=data[0x18D4] if len(data) > 0x18D4 else 0,
            pink_berries=data[0x18D5] if len(data) > 0x18D5 else 0,
            eating_berry=data[0x18D6] if len(data) > 0x18D6 else 0,
        )

    @property
    def in_level(self) -> bool:
        return self.mode == 0x14

    @property
    def died(self) -> bool:
        return self.in_level and self.animation == 0x09

    @property
    def finish_reason(self) -> str | None:
        if self.died:
            return "death"
        if self.in_level and self.goal_timer:
            return "goal"
        # $0F..$13 includes loading another room through a door or pipe.
        if not 0x0F <= self.mode <= 0x14:
            return "level_exit"
        return None


class DistanceTracker:
    """Accumulate local horizontal motion without bridging unrelated coordinates."""

    def __init__(self):
        self.progress = 0
        self.distance = 0
        self.path = 0
        self.skipped_jumps = 0
        self._last: GameState | None = None
        self._last_time = 0.0

    def update(self, state: GameState, elapsed: float) -> int:
        prev = self._last
        dt = elapsed - self._last_time
        self._last = state if state.in_level else None
        self._last_time = elapsed
        if (
            not self._last
            or not prev
            or (state.level, state.room) != (prev.level, prev.room)
        ):
            return 0

        dx = state.x - prev.x
        # Allow dropped samples at normal SNES speed, but not a warp/save load.
        if abs(dx) > min(128, 16 + 600 * dt):
            self.skipped_jumps += 1
            return 0
        self.progress += dx
        self.distance = max(self.distance, self.progress)
        self.path += abs(dx)
        return dx


@dataclass
class Pickups:
    """Changes since reset, never rewards for the contents of the save state."""

    coins: int = 0
    berries: int = 0

    def update(self, previous: GameState, current: GameState):
        if not (previous.in_level and current.in_level) or (
            previous.level,
            previous.room,
        ) != (current.level, current.room):
            return
        # One coin can reach the HUD per SNES tick (two ticks per decision).
        # In particular 99 -> 0 means an extra life, not a loss of coins.
        earned = (current.coins - previous.coins) % 100
        if 0 < earned <= 2 and max(previous.coins, current.coins) < 100:
            self.coins += earned
        # The red and pink counters wrap on the tenth and second berry.
        # Green fruit adds time instead and clears the in-mouth type on swallow.
        for a, b, mod in (
            (previous.red_berries, current.red_berries, 10),
            (previous.pink_berries, current.pink_berries, 2),
        ):
            if a < mod and b < mod and (b - a) % mod == 1:
                self.berries += 1
        if (
            previous.eating_berry == 3
            and current.eating_berry == 0
            and not current.died
        ):
            self.berries += 1
