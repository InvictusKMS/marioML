"""Build a portable, offline comparison of every saved network."""

import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mario_ai.config import ROOT
from mario_ai.models.pixel import LEGACY_BUTTONS, SHAPES, PixelCNN
from mario_ai.training.evolution import leaders
from mario_ai.training.replay import current_movie
from mario_ai.training.session import directory, read_history


def build_report(root, rows):
    if not rows:
        raise ValueError("Пока нет завершённых забегов.")
    winner = leaders(rows)[0]
    gameplay = current_movie(root, winner)
    config = root / "experiment.json"
    data = {
        "transferred": config.is_file()
        and "init_sha256" in json.loads(config.read_text(encoding="utf-8")),
        "rows": rows,
        "best": winner["epoch"],
        "gameplay": gameplay.name if gameplay else None,
        "shapes": SHAPES,
        "commandSuffix": ""
        if root.resolve() == (ROOT / "logs" / "training").resolve()
        else f' --training "{root.resolve()}"',
    }
    template = (ROOT / "mario_ai" / "report.html").read_text(encoding="utf-8")
    before, after = template.split("/*EXPERIMENT*/")
    # Embed one float32 block per epoch. File URLs cannot fetch adjacent files
    # in all browsers. Stream the report to keep peak memory independent of runs.
    with TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "report.html"
        with target.open("w", encoding="utf-8") as output:
            output.write(before)
            output.write(
                "const data=" + json.dumps(data).replace("<", "\\u003c") + ";\n"
            )
            output.write("const blocks=[\n")
            legacy_epochs = []
            for row in rows:
                net = PixelCNN.load(directory(root, row["epoch"]) / "weights.npz")
                if net.buttons == LEGACY_BUTTONS:
                    legacy_epochs.append(row["epoch"])
                    net = net.with_left()
                values = np.concatenate([net.params[k].ravel() for k in SHAPES]).astype(
                    "<f4"
                )
                output.write('"' + base64.b64encode(values).decode("ascii") + '",\n')
            output.write(
                "];\nconst legacyEpochs=new Set("
                + json.dumps(legacy_epochs)
                + ");\n"
                + after
            )
        target.replace(root / target.name)
    return root / "report.html"


def main():
    p = argparse.ArgumentParser(
        description="Сравнить все завершённые забеги и веса моделей"
    )
    p.add_argument("--training", type=Path, default=ROOT / "logs" / "training")
    args = p.parse_args()
    try:
        print(build_report(args.training, read_history(args.training)))
    except (OSError, ValueError) as exc:
        p.exit(1, f"Ошибка — {exc}\n")


if __name__ == "__main__":
    main()
