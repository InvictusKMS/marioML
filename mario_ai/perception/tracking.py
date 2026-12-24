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

    @classmethod
    def from_wram(cls, data: bytes) -> "GameState":
        # SMW Central RAM map. Offsets are relative to SNES bank $7E.
        return cls(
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
