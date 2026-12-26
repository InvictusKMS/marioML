"""Local training studio and optional self-contained React snapshots."""

import argparse
import os
import json
import webbrowser
from pathlib import Path
from tempfile import TemporaryDirectory

# Small per-decision matrix products are faster without a thread pool.
if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

from mario_ai.config import ROOT
from mario_ai.inspection import weight_block
from mario_ai.models.pixel import SHAPES
from mario_ai.server import TEMPLATE, make_server
from mario_ai.studio import Studio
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
        "name": root.name,
        "config": json.loads(config.read_text(encoding="utf-8"))
        if config.is_file()
        else {},
        "rows": rows,
        "best": winner["epoch"],
        "gameplay": gameplay.name if gameplay else None,
        "shapes": SHAPES,
    }
    before, after = TEMPLATE.read_text(encoding="utf-8").split("/*EXPERIMENT*/")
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
                block, legacy = weight_block(
                    directory(root, row["epoch"]) / "weights.npz"
                )
                if legacy:
                    legacy_epochs.append(row["epoch"])
                output.write('"' + block + '",\n')
            output.write(
                "];\nconst legacyEpochs=new Set("
                + json.dumps(legacy_epochs)
                + ");\nwindow.snapshot={...data,blocks,legacyEpochs};\n"
                + after
            )
        target.replace(root / target.name)
    return root / "report.html"


def main():
    p = argparse.ArgumentParser(description="Локальная панель обучения marioML")
    p.add_argument("--training", type=Path, help="Выбрать папку серии")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--core", type=Path, help="Путь к своему ядру Snes9x")
    p.add_argument(
        "--export", action="store_true", help="Сохранить автономный снимок report.html"
    )
    args = p.parse_args()
    try:
        if args.export:
            root = args.training or ROOT / "logs" / "training"
            print(build_report(root, read_history(root)))
            return
        if args.training and not (args.training / "experiment.json").is_file():
            raise ValueError("Укажите папку серии с experiment.json.")
        studio = Studio(
            training=args.training, core=args.core.resolve() if args.core else None
        )
        with make_server(studio, args.port) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(
                f"marioML   {url}   Для остановки сервера нажмите Ctrl+C.", flush=True
            )
            if not args.no_browser:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                studio.stop()
                if studio.worker and studio.worker.is_alive():
                    print("Завершаю текущую операцию…")
                    studio.worker.join()
    except (OSError, ValueError, OverflowError) as exc:
        p.exit(1, f"Ошибка — {exc}\n")


if __name__ == "__main__":
    main()
