from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class CaptureConfig:
    window_title: str
    frame_size: tuple
    frame_stack: int
    fps: int

@dataclass
class TrackingConfig:
    grass_roi: tuple
    min_response: float
    max_shift: float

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
    tracking: TrackingConfig
    env: EnvConfig

def load_config(path: str) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    return Config(
        capture=CaptureConfig(
            window_title=raw["capture"]["window_title"],
            frame_size=tuple(raw["capture"]["frame_size"]),
            frame_stack=raw["capture"]["frame_stack"],
            fps=raw["capture"]["fps"],
        ),
        tracking=TrackingConfig(
            grass_roi=tuple(raw["tracking"]["grass_roi"]),
            min_response=raw["tracking"]["min_response"],
            max_shift=raw["tracking"]["max_shift"],
        ),
        env=EnvConfig(
            actions=raw["env"]["actions"],
            reward=RewardConfig(**raw["env"]["reward"]),
        ),
    )