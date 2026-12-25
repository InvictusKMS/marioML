"""Publish complete attempts despite Windows sharing violations."""

import os
import shutil
import time
from pathlib import Path
from uuid import uuid4


def retry_locked(operation, *args):
    """Wait briefly for scanners, indexers and video handles to release a file."""
    for delay in (0.05, 0.15, 0.4, 0.8):
        try:
            return operation(*args)
        except PermissionError:
            time.sleep(delay)
    return operation(*args)


def prepare_destination(dest: Path):
    if not dest.exists():
        return
    if (dest / ".publishing").is_file() and not (dest / "summary.json").exists():
        # A previous file-by-file publication was interrupted. Preserve the
        # incomplete files outside the numbered history and replay that epoch.
        backup = dest.with_name(f".unfinished-{dest.name}-{uuid4().hex}")
        retry_locked(dest.rename, backup)
        print(f"Незавершённая копия сохранена в {backup}. Повторяю забег.")
        return
    raise FileExistsError(f"Папка {dest} уже существует. Её содержимое сохранено.")


def publish_attempt(folder: Path, dest: Path):
    try:
        retry_locked(os.rename, folder, dest)
        return
    except PermissionError:
        # Windows may allow reading a directory but refuse renaming it while
        # another process holds it open. Never merge with an existing attempt.
        print(f"Папка попытки занята. Сохраняю {dest.name} по файлам.")
    retry_locked(dest.mkdir)
    marker = dest / ".publishing"
    marker.touch(exist_ok=False)
    for name in ("weights.npz", "samples.csv", "run.mkv"):
        retry_locked(shutil.copyfile, folder / name, dest / name)
    for level in folder.glob("level_*"):
        target = dest / level.name
        retry_locked(target.mkdir)
        for name in ("samples.csv", "run.mkv"):
            retry_locked(shutil.copyfile, level / name, target / name)
    # read_history and report.py only see the attempt after this final rename.
    partial = dest / "summary.tmp"
    retry_locked(shutil.copyfile, folder / "summary.json", partial)
    retry_locked(partial.replace, dest / "summary.json")
    try:
        marker.unlink()
    except PermissionError:
        pass  # summary.json already marks the attempt as complete
