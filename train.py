"""Run sequential Snes9x attempts. One epoch evaluates the same policy on all levels."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from mario_ai.config import ROOT
from mario_ai.env.snes import Snes, default_core
from mario_ai.training.evolution import BERRY_REWARD, COIN_REWARD, leaders
from mario_ai.training.replay import export_best
from mario_ai.training.session import (
    directory,
    leader_weights,
    publish_weights,
    read_history,
    train,
)

STATES = tuple(f".00{i}" for i in range(10))


def input_file(value, pattern, flag, folder=ROOT / "game"):
    if value is None:
        files = sorted(
            p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in pattern
        )
        if len(files) != 1:
            raise ValueError(
                f"Положите один файл {', '.join(pattern)} в папку {folder} или укажите {flag}."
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


def reward(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("Бонус должен быть неотрицательным")
    return n


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_state(value, saved, folder=ROOT / "game"):
    expected = saved.get("state_sha256")
    if value is not None or not expected:
        return input_file(value, STATES, "--state", folder)
    # A moved or renamed start is safe only if the original bytes match.
    for path in sorted(folder.rglob("*")):
        if (
            path.suffix.lower() in STATES
            and path.is_file()
            and digest(path) == expected
        ):
            print("Старт прежней серии —", path)
            return path
    raise ValueError(
        f"В {folder} и подпапках нет исходного сохранения Snes9x (.000 … .009). "
        "Укажите его через --state или перенесите веса на другой старт "
        "через --from-training с новой папкой --out."
    )


def training_inputs(args, saved):
    rom = input_file(args.rom, (".sfc", ".smc"), "--rom")
    version = saved.get("version", 2)
    if version not in (1, 2):
        raise ValueError("Неизвестный формат эксперимента.")
    config = {
        "version": version,
        "seed": args.seed or saved.get("seed", 42),
        "limit": args.limit or saved.get("limit", 30),
        "stall": args.stall or saved.get("stall", 3),
    }
    if version == 1:
        if (
            args.coin_reward is not None
            or args.berry_reward is not None
            or args.weights
            or args.from_training
            or args.levels
        ):
            raise ValueError(
                "Старая серия использует прежние награды. Для переноса укажите --from-training и другую папку --out."
            )
        if not args.best_only:
            print(
                "В этой серии нет бонусов за монеты и ягоды. Чтобы включить их, запустите обучение с --from-training в отдельной папке."
            )
    else:
        for key, default in (
            ("coin_reward", COIN_REWARD),
            ("berry_reward", BERRY_REWARD),
        ):
            value = getattr(args, key)
            config[key] = saved.get(key, default) if value is None else value
    levels = args.levels or saved.get("levels_dir")
    if levels:
        if args.state:
            raise ValueError("В серии с несколькими уровнями используйте --levels.")
        folder = Path(levels).resolve()
        states = sorted(
            (p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in STATES),
            key=lambda p: p.name.casefold(),
        )
        if not states:
            raise ValueError(f"В {folder} нужны сохранения Snes9x (.000 … .009).")
        config["levels"] = [{"name": p.name, "sha256": digest(p)} for p in states]
        if len({x["sha256"] for x in config["levels"]}) != len(states):
            raise ValueError(
                "Найдены копии одного сохранения. Оставьте разные стартовые позиции."
            )
        config["levels_dir"] = str(folder)
        print("Карты —", ", ".join(p.name for p in states))
    else:
        states = [training_state(args.state, saved)]
        config["state_sha256"] = digest(states[0])
    if not args.best_only:
        for section in ("test", "validation"):
            reserved = (ROOT / "game" / section).resolve()
            protected = {
                digest(p)
                for p in reserved.rglob("*")
                if p.is_file() and p.suffix.lower() in STATES
            }
            if any(
                path.resolve().is_relative_to(reserved) or digest(path) in protected
                for path in states
            ):
                raise ValueError(
                    "Тестовые и проверочные старты нельзя использовать для обучения."
                )
    initial = leader_weights(args.from_training) if args.from_training else args.weights
    if initial:
        config["init_sha256"] = digest(initial)
    elif "init_sha256" in saved:
        config["init_sha256"] = saved["init_sha256"]
    core = args.core or default_core()
    config.update(rom_sha256=digest(rom), core_sha256=digest(core))
    if args.best_only:
        for key in ("rom_sha256", "core_sha256", "state_sha256", "levels"):
            if config.get(key) != saved.get(key):
                raise ValueError(
                    "Для повтора нужны прежние игра, сохранения и версия ядра."
                )
    return rom, core, states, initial, config


def main():
    p = argparse.ArgumentParser(
        description="Обучение Super Mario World в Snes9x. Одна эпоха — одна сеть на всех выбранных уровнях."
    )
    p.add_argument("--rom", type=Path, help="Ваша копия игры .sfc или .smc")
    starts = p.add_mutually_exclusive_group()
    starts.add_argument(
        "--levels",
        type=Path,
        nargs="?",
        const=ROOT / "game" / "levels",
        help="Папка стартовых состояний. По умолчанию game/levels.",
    )
    transfer = p.add_mutually_exclusive_group()
    transfer.add_argument(
        "--from-training", type=Path, help="Начать с лидера другой серии"
    )
    transfer.add_argument("--weights", type=Path, help="Начать с указанных весов NPZ")
    p.add_argument(
        "--coin-reward", type=reward, help="Очков за монету, по умолчанию 40"
    )
    p.add_argument(
        "--berry-reward",
        type=reward,
        help="Дополнительные очки за ягоду, по умолчанию 120",
    )
    starts.add_argument(
        "--state", type=Path, help="Состояние Snes9x в начале уровня (.000)"
    )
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
    p.add_argument("--dashboard-stop", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.out is None:
        args.out = ROOT / "logs" / ("multi" if args.levels else "training")
    if args.best_only and (args.weights or args.from_training):
        p.error("Для повторного просмотра используйте --out без переноса весов.")
    try:
        metadata = args.out / "experiment.json"
        saved = {}
        if metadata.is_file() and any(args.out.glob("epoch_*/summary.json")):
            saved = json.loads(metadata.read_text(encoding="utf-8"))
        if args.best_only and not saved:
            raise ValueError(
                f"Нет завершённых забегов с experiment.json в {args.out}. Укажите прежнюю папку через --out."
            )
        rom, core, states, initial, config = training_inputs(args, saved)
        print(f"Super Mario World  |  {rom.name}  |  {len(states)} ур.  |  {args.out}")
        if args.best_only:
            rows = read_history(args.out)
            winner = leaders(rows)[0]
            publish_weights(args.out, winner)
            with Snes(core, rom, states) as game:
                export_best(game, args.out, winner, force=True)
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
            with Snes(core, rom, states) as game:
                rows = train(
                    game,
                    args.out,
                    args.epochs,
                    config,
                    initial=initial,
                    stop_file=args.dashboard_stop,
                    on_leader=None if args.no_render else record_leader,
                )
        except KeyboardInterrupt:
            print("Остановлено. Все завершённые попытки сохранены.")
            rows = read_history(args.out)
            args.no_render = True
        if not rows or args.dashboard_stop:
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
