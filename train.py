"""Run sequential Snes9x attempts. One epoch is one complete attempt."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from mario_ai.config import ROOT
from mario_ai.env.snes import Snes, default_core
from mario_ai.training.evolution import leaders
from mario_ai.training.replay import export_best
from mario_ai.training.session import directory, read_history, train


def input_file(value, pattern, flag):
    if value is None:
        files = sorted(
            p for p in (ROOT / "game").glob("*") if p.suffix.lower() in pattern
        )
        if len(files) != 1:
            raise ValueError(
                f"Положите один файл {', '.join(pattern)} в папку game или укажите {flag}."
            )
        value = files[0]
    if not value.is_file():
        raise FileNotFoundError(f"Файл не найден — {value}")
    return value


def positive(s):
    value = int(s)
    if value < 1:
        raise argparse.ArgumentTypeError("Нужно целое число больше нуля")
    return value


def main():
    p = argparse.ArgumentParser(
        description="Обучение Super Mario World в Snes9x. Одна эпоха — один забег."
    )
    p.add_argument("--rom", type=Path, help="Ваша копия игры .sfc или .smc")
    p.add_argument("--state", type=Path, help="Состояние Snes9x в начале уровня (.000)")
    p.add_argument(
        "--core",
        type=Path,
        help="Ядро snes9x_libretro. В Windows x64 загружается автоматически.",
    )
    p.add_argument(
        "--epochs",
        default=1000,
        type=positive,
        help="Целевое число завершённых попыток",
    )
    p.add_argument("--limit", type=positive, help="Лимит игровых секунд на попытку")
    p.add_argument("--stall", type=positive, help="Лимит секунд без продвижения")
    p.add_argument("--seed", type=positive, help="Начальное значение генератора")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "logs" / "training",
        help="Папка эксперимента",
    )
    rendering = p.add_mutually_exclusive_group()
    rendering.add_argument(
        "--best-only",
        action="store_true",
        help="Создать цветное видео лидера из готовых забегов без обучения",
    )
    rendering.add_argument(
        "--no-render",
        action="store_true",
        help="Отложить рендер MP4. Кадры и веса всё равно сохраняются.",
    )
    args = p.parse_args()
    try:
        metadata = args.out / "experiment.json"
        saved = {}
        if metadata.is_file() and any(args.out.glob("epoch_*/summary.json")):
            saved = json.loads(metadata.read_text(encoding="utf-8"))
        if args.best_only and not saved:
            raise ValueError(
                f"Нет завершённых забегов с experiment.json в {args.out}. Укажите прежнюю папку через --out."
            )
        rom = input_file(args.rom, (".sfc", ".smc"), "--rom")
        state = input_file(args.state, tuple(f".00{i}" for i in range(10)), "--state")
        core = args.core or default_core()
        config = {
            "version": 1,
            "limit": args.limit or saved.get("limit", 30),
            "stall": args.stall or saved.get("stall", 3),
            "seed": args.seed or saved.get("seed", 42),
        }
        for name, path in [("rom", rom), ("state", state), ("core", core)]:
            config[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"Super Mario World  |  {rom.name}  |  {state.name}  |  {args.out}")
        if args.best_only:
            if any(
                config[k] != saved.get(k)
                for k in ("rom_sha256", "state_sha256", "core_sha256", "version")
            ):
                raise ValueError(
                    "Для повтора нужны те же игра, стартовое сохранение и версия ядра, что при обучении."
                )
            rows = read_history(args.out)
            with Snes(core, rom, state) as game:
                export_best(game, args.out, leaders(rows)[0], force=True)
            return

        def record_leader(winner):
            try:
                export_best(game, args.out, winner)
            except (
                OSError,
                ValueError,
                RuntimeError,
                cv2.error,
                ImportError,
                KeyError,
                TypeError,
            ) as exc:
                print(
                    f"Не удалось сохранить видео лидера — {exc}. Продолжаю обучение. Для повтора используйте --best-only."
                )

        print("Для остановки нажмите Ctrl+C. Повторная команда продолжит обучение.")
        try:
            with Snes(core, rom, state) as game:
                rows = train(
                    game,
                    args.out,
                    args.epochs,
                    config,
                    on_leader=None if args.no_render else record_leader,
                )
        except KeyboardInterrupt:
            print("Остановлено. Все завершённые попытки сохранены.")
            rows = read_history(args.out)
            args.no_render = True
        if not rows:
            return
        from report import build_report

        build_report(args.out, rows)
        best = leaders(rows)[0]
        print(
            f"Лидер №{best['epoch']}  |  {best['distance_px']} px  |  {best['elapsed_s']:.2f} с"
        )
        print("Сравнение весов —", args.out / "report.html")
        if not args.no_render:
            from analyze import analyze_epoch

            for i in dict.fromkeys((best["epoch"], 1, rows[-1]["epoch"])):
                if not (directory(args.out, i) / "analysis.mp4").exists():
                    print(f"Создаю видео для эпохи {i}…", flush=True)
                    analyze_epoch(args.out, i)
                print("Видео —", directory(args.out, i) / "analysis.mp4")
    except PermissionError as exc:
        p.exit(
            1,
            f"Windows не даёт записать или открыть файл — {exc}. Закройте программы, которые держат его открытым, проверьте права и повторите команду. Завершённые забеги сохранены.\n",
        )
    except (
        ValueError,
        RuntimeError,
        OSError,
        cv2.error,
        ImportError,
        KeyError,
        TypeError,
    ) as exc:
        p.exit(1, f"Ошибка — {exc}\n")


if __name__ == "__main__":
    main()
