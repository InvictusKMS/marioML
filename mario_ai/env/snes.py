"""Headless Snes9x 1.63. Use the official libretro callbacks, no desktop input."""

import ctypes as c
import gzip
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from mario_ai.config import ROOT
from mario_ai.models.pixel import SIZE
from mario_ai.perception.tracking import GameState

URL = "https://github.com/snes9xgit/snes9x/releases/download/1.63/snes9x-1.63-libretro-x64.zip"
DLL = "snes9x_libretro.dll"
DLL_SHA256 = "f00db5bd97bbe0e80761e590449eb14716bd9ab5785a1b50725c55e10505c343"


def default_core() -> Path:
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise RuntimeError(
            "Автоустановка ядра рассчитана на Windows x64. Укажите --core."
        )
    path = ROOT / "game" / DLL
    if not path.is_file():
        print("Загружаю официальное ядро Snes9x 1.63 x64…")
        with urllib.request.urlopen(URL, timeout=60) as r:
            binary = zipfile.ZipFile(io.BytesIO(r.read())).read(DLL)
        if hashlib.sha256(binary).hexdigest() != DLL_SHA256:
            raise ValueError("Не совпала контрольная сумма ядра Snes9x.")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(binary)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DLL_SHA256:
        raise ValueError(
            "Неизвестная версия ядра. Для другого ядра укажите --core явно."
        )
    return path


def snapshot(path: Path) -> bytes:
    with path.open("rb") as file:
        compressed = file.read(2) == b"\x1f\x8b"
        file.seek(0)
        stream = gzip.GzipFile(fileobj=file) if compressed else file
        data = stream.read(8 * 1024 * 1024)
    if not data.startswith(b"#!s9xsnp:") or len(data) >= 8 * 1024 * 1024:
        raise ValueError(
            "Нужно сохранение состояния Snes9x 1.63 (.000), а не файл .srm."
        )
    return data


class GameInfo(c.Structure):
    _fields_ = [
        ("path", c.c_char_p),
        ("data", c.c_void_p),
        ("size", c.c_size_t),
        ("meta", c.c_char_p),
    ]


class Snes:
    """A single loaded ROM. Callback references must live as long as the core."""

    def __init__(self, library: Path, rom: Path, state: Path | list[Path]):
        paths = state if isinstance(state, list) else [state]
        self.snapshots = [snapshot(path) for path in paths]
        self.select_level(0)
        data = rom.read_bytes()
        if not 65536 <= len(data) <= 8 * 1024 * 1024 + 512:
            raise ValueError("Нужен распакованный файл игры .sfc или .smc.")
        self.rom = c.create_string_buffer(data)
        self.info = GameInfo(
            rom.name.encode(), c.cast(self.rom, c.c_void_p), len(data), None
        )
        self.core = c.CDLL(str(library.resolve()))
        self.keys = 0
        self.frame = None
        self.loaded = False
        self.callbacks = []

    def _callback(self, name, func, result, *args):
        callback = c.CFUNCTYPE(result, *args)(func)
        self.callbacks.append(callback)
        setter = getattr(self.core, "retro_set_" + name)
        setter.argtypes = [type(callback)]
        setter.restype = None
        setter(callback)

    @staticmethod
    def _environment(command, ptr):
        if command == 10:  # SET_PIXEL_FORMAT
            return c.c_int.from_address(ptr).value == 2  # RGB565
        if command == (47 | 0x10000):  # GET_AUDIO_VIDEO_ENABLE
            c.c_int.from_address(ptr).value = 1  # Video only
            return True
        return False

    def _video(self, ptr, width, height, pitch):
        if ptr:
            # Copy inside the callback. The core may reuse the buffer on return.
            self.frame = (c.string_at(ptr, height * pitch), width, height, pitch)

    def _input(self, port, device, index, button):
        if port == 0 and device == 1 and index == 0:
            return (self.keys >> button) & 1
        return 0

    def __enter__(self):
        lib = self.core
        ptr, u, size = c.c_void_p, c.c_uint, c.c_size_t
        self._callback("environment", self._environment, c.c_bool, u, ptr)
        self._callback("video_refresh", self._video, None, ptr, u, u, size)
        self._callback("input_poll", lambda: None, None)
        self._callback("input_state", self._input, c.c_int16, u, u, u, u)
        self._callback("audio_sample", lambda l, r: None, None, c.c_int16, c.c_int16)
        self._callback("audio_sample_batch", lambda data, n: n, size, ptr, size)
        lib.retro_get_region.argtypes = []
        lib.retro_get_region.restype = u
        lib.retro_set_controller_port_device.argtypes = [u, u]
        lib.retro_set_controller_port_device.restype = None
        lib.retro_load_game.argtypes = [c.POINTER(GameInfo)]
        lib.retro_load_game.restype = c.c_bool
        lib.retro_unserialize.argtypes = [ptr, size]
        lib.retro_unserialize.restype = c.c_bool
        lib.retro_get_memory_data.argtypes = [u]
        lib.retro_get_memory_data.restype = ptr
        lib.retro_get_memory_size.argtypes = [u]
        lib.retro_get_memory_size.restype = size
        for func in (
            lib.retro_init,
            lib.retro_run,
            lib.retro_unload_game,
            lib.retro_deinit,
        ):
            func.argtypes = []
            func.restype = None
        lib.retro_init()
        try:
            self.loaded = lib.retro_load_game(c.byref(self.info))
            if not self.loaded:
                raise RuntimeError("Snes9x не загрузил игру.")
            lib.retro_set_controller_port_device(0, 1)
            self.pal = lib.retro_get_region() == 1
            self.ram = lib.retro_get_memory_data(2)  # RETRO_MEMORY_SYSTEM_RAM
            if not self.ram or lib.retro_get_memory_size(2) < 0x18D7:
                raise RuntimeError("Ядро не предоставило память SNES.")
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self.loaded:
            self.core.retro_unload_game()
        self.core.retro_deinit()
        self.callbacks.clear()

    def __exit__(self, *_):
        self.close()

    def select_level(self, index):
        self.initial = self.snapshots[index]

    def reset(self):
        self.decision = 0
        self.keys = 0
        self.frame = None
        if not self.core.retro_unserialize(self.initial, len(self.initial)):
            raise ValueError(
                "Не удалось восстановить состояние. Сохраните уровень в Snes9x 1.63."
            )
        # Render a fresh neutral frame. Never feed pixels from a previous attempt.
        self.core.retro_run()
        state = self.state()
        if not state.in_level or state.paused or state.finish_reason:
            raise ValueError("Сохраните начало уровня без паузы, до смерти или финиша.")
        return self.image(), state

    def state(self):
        return GameState.from_wram(c.string_at(self.ram, 0x18D7))

    def _pixels(self):
        if self.frame is None:
            raise RuntimeError("Не получен кадр от Snes9x.")
        raw, w, h, pitch = self.frame
        return (
            np.frombuffer(raw, np.uint8).reshape(h, pitch)[:, : 2 * w].reshape(h, w, 2)
        )

    def image(self):
        gray = cv2.cvtColor(self._pixels(), cv2.COLOR_BGR5652GRAY)
        return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    def color_frame(self):
        """Full framebuffer from the core, before grayscale and downsampling."""
        return cv2.cvtColor(self._pixels(), cv2.COLOR_BGR5652RGB)

    def play_keys(self, keys, on_tick):
        bits = dict(b=0, y=1, up=4, down=5, left=6, right=7, a=8, x=9, l=10, r=11)
        keys = set(keys)
        if {"left", "right"} <= keys or {"up", "down"} <= keys:
            raise ValueError("Конфликт направлений.")
        self.keys = sum(1 << bits[k] for k in keys)
        return self._advance(None, on_tick)

    def step(self, buttons, *, on_frame=None):
        # Libretro joypad IDs for Right, Y, B, Left. Old recordings omit Left.
        if len(buttons) == 3:
            buttons = (*buttons, False)
        right, _, _, left = buttons
        if right and left:
            raise ValueError("Нельзя нажать одновременно влево и вправо.")
        self.keys = sum(
            1 << bit for bit, down in zip((7, 1, 0, 6), buttons, strict=True) if down
        )
        return self.image_after_step(on_frame)

    def image_after_step(self, on_frame):
        state = self._advance(on_frame, None)
        return self.image(), state

    def _advance(self, on_frame, on_tick):
        # NTSC uses 60 nominal ticks/s. PAL uses 50 (2, 2, 1 per 3 decisions).
        self.decision += 1
        ticks = 1 if self.pal and self.decision % 3 == 0 else 2
        for _ in range(ticks):
            self.core.retro_run()
            if on_frame is not None:
                on_frame(self.color_frame())
            state = self.state()
            if on_tick:
                on_tick(state)
            if state.finish_reason:
                break
        return state
