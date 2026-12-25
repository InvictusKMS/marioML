"""Run a frozen policy on a fresh Snes9x state with no selection or training."""

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import cv2

from mario_ai.config import ROOT
from mario_ai.env.snes import Snes, default_core
from mario_ai.models.pixel import PixelCNN
from mario_ai.training.replay import replay
from mario_ai.training.session import episode, leader_weights
from train import STATES, input_file, positive


def play(game, weights, folder, limit, stall):
    net = PixelCNN.load(weights)
    folder.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(weights, folder / "weights.npz")
    row = episode(game, net, folder, limit, stall)
    (folder / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    replay(game, folder / "samples.csv", row, folder / "play.mp4")
    return row


def main():
    parser = argparse.ArgumentParser(
        description="Запустить обученную сеть на одном уровне без обучения"
    )
    parser.add_argument("--rom", type=Path)
    parser.add_argument("--core", type=Path)
    parser.add_argument(
        "--state", type=Path, help="Новое состояние или единственный файл в game/test"
    )
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--weights", type=Path)
    model.add_argument("--training", type=Path, default=ROOT / "logs" / "multi")
    parser.add_argument("--limit", type=positive, default=300)
    parser.add_argument("--stall", type=positive, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / "play")
    parser.add_argument(
        "--watch", action="store_true", help="Открыть готовое видео в Windows"
    )
    args = parser.parse_args()
    try:
        state = input_file(args.state, STATES, "--state", ROOT / "game" / "test")
        rom = input_file(args.rom, (".sfc", ".smc"), "--rom")
        weights = args.weights or leader_weights(args.training)
        folder = args.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        print("Веса —", weights, "  |  Старт —", state, flush=True)
        with Snes(args.core or default_core(), rom, state) as game:
            row = play(game, weights, folder, args.limit, args.stall)
        print(
            f"{row['reason']}  |  {row['distance_px']} px  |  {row['elapsed_s']:.2f} с  |  монет {row['coins_gained']}  |  ягод {row['berries_eaten']}"
        )
        movie = folder / "play.mp4"
        print("Видео —", movie)
        if args.watch and os.name == "nt":
            os.startfile(movie.resolve())
    except (ValueError, OSError, RuntimeError, ImportError, cv2.error) as exc:
        parser.exit(1, f"Ошибка — {exc}\n")


if __name__ == "__main__":
    main()
