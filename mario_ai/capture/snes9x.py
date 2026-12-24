"""Read-only Super Mario World telemetry for official Windows Snes9x builds."""

from contextlib import contextmanager
from pathlib import Path

import win32api
import win32con
import win32process

from mario_ai.perception.tracking import GameState

# Windows PE SizeOfImage -> (WRAM pointer RVA, pointer width).
# Build data: github.com/Spiraster/ASLScripts/blob/master/LiveSplit.SMW/LiveSplit.SMW.asl
# Offsets are relative to the actual module base, including under ASLR.
_BUILDS = {
    11_124_736: (0x663DF0, 4),  # 1.63 x86
    16_994_304: (0xBC1CA0, 8),  # 1.63 x64
}


def _image_size(executable: Path) -> int:
    with executable.open("rb") as stream:
        stream.seek(0x3C)
        pe_offset = int.from_bytes(stream.read(4), "little")
        stream.seek(pe_offset + 0x50)  # PE optional header, SizeOfImage
        return int.from_bytes(stream.read(4), "little")


@contextmanager
def open_game(hwnd: int):
    """Bind to the selected emulator window. Never send inputs or write memory."""
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    rights = win32con.PROCESS_QUERY_INFORMATION | win32con.PROCESS_VM_READ
    process = win32api.OpenProcess(rights, False, pid)
    try:
        module = win32process.EnumProcessModulesEx(process, 3)[0]  # LIST_MODULES_ALL
        exe = Path(win32process.GetModuleFileNameEx(process, module))
        layout = _BUILDS.get(_image_size(exe))
        if exe.name.lower() not in {"snes9x.exe", "snes9x-x64.exe"} or not layout:
            raise RuntimeError(
                "Неизвестная сборка. Нужен официальный Snes9x 1.63 для Windows (x64 или x86)."
            )
        offset, size = layout

        def read_state() -> GameState:
            pointer = win32process.ReadProcessMemory(process, module + offset, size)
            ram = int.from_bytes(pointer, "little")
            if not ram:
                raise RuntimeError("Загрузите Super Mario World в Snes9x.")
            # Take one snapshot so X, Y and game state refer to the same tick.
            data = win32process.ReadProcessMemory(process, ram, 0x1494)
            return GameState.from_wram(data)

        yield read_state
    finally:
        process.Close()
