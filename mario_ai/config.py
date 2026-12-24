from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CaptureConfig:
    window_title: str
    frame_size: tuple[int, int]
    frame_stack: int
    fps: int

    def __post_init__(self):
        if len(self.frame_size) != 2 or not all(
            isinstance(n, int) and n > 0 for n in self.frame_size
        ):
            raise ValueError("frame_size должен содержать ширину и высоту в пикселях")
        if not 1 <= self.fps <= 120 or not 1 <= self.frame_stack <= 32:
            raise ValueError(
                "Допустимые значения fps от 1 до 120, frame_stack от 1 до 32"
            )


@dataclass
class RewardConfig:
    distance_scale: float
    death_penalty: float
    time_penalty: float


@dataclass
class EnvConfig:
    actions: list
    reward: RewardConfig


@dataclass
class Config:
    capture: CaptureConfig
    env: EnvConfig


def load_config(path: str | Path = ROOT / "configs/default.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    capture = raw["capture"]
    capture["frame_size"] = tuple(capture["frame_size"])
    return Config(
        capture=CaptureConfig(**capture),
        env=EnvConfig(
            actions=raw["env"]["actions"],
            reward=RewardConfig(**raw["env"]["reward"]),
        ),
    )
