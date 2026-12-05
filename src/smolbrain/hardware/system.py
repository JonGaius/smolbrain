"""``what_can_i_afford()``: how much memory and how many cores this computer has.

Read with Python's own tools only: ``/proc/meminfo`` on Linux, ``sysctl`` and
``vm_stat`` on macOS, ``GlobalMemoryStatusEx`` on Windows. If none of them works,
smolbrain says "unknown" instead of guessing.

Dictionary, section 6.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Machine", "in_words", "system_info", "what_can_i_afford"]


@dataclass(frozen=True)
class Machine:
    """What :func:`what_can_i_afford` found."""

    #: All the memory (RAM) of the computer, in bytes, or ``None`` if unknown.
    memory: int | None
    #: The memory free for new things right now, in bytes, or ``None`` if unknown.
    free_memory: int | None
    #: How many cores the processor has (how many things it can do at once).
    cores: int
    #: The system: ``"Darwin"`` (macOS), ``"Linux"``, ``"Windows"``.
    system: str

    def __str__(self) -> str:
        memory = in_words(self.memory) if self.memory is not None else "unknown"
        free = in_words(self.free_memory) if self.free_memory is not None else "unknown"
        return "\n".join(
            [
                f"this computer ({_system_name(self.system)}):",
                f"  memory:     {memory}, {free} free right now",
                f"  processor:  {self.cores} core{'s' * (self.cores != 1)}",
                "  graphics card: not used (smolbrain computes with the processor)",
            ]
        )


def what_can_i_afford(*, quiet: bool = False) -> Machine:
    """How much memory and how many cores this computer has. Prints it, and returns it."""
    system = platform.system()
    memory, free = _memory(system)
    machine = Machine(memory=memory, free_memory=free, cores=os.cpu_count() or 1, system=system)
    if not quiet:
        print(machine)
    return machine


#: Serious alias of :func:`what_can_i_afford`.
system_info = what_can_i_afford


def in_words(count: int) -> str:
    """1536 bytes becomes "1.5 KB" (1 KB = 1,024 bytes)."""
    size = float(count)
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


# ---------------------------------------------------------------- each system


def _memory(system: str) -> tuple[int | None, int | None]:
    try:
        if system == "Linux":
            return _linux()
        if system == "Darwin":
            return _macos()
        if system == "Windows":
            return _windows()
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None, None


def _linux(meminfo: Path = Path("/proc/meminfo")) -> tuple[int | None, int | None]:
    values = {}
    for line in meminfo.read_text().splitlines():
        name, _, rest = line.partition(":")
        number = rest.split()
        if number:
            values[name] = int(number[0]) * 1024  # written in KB
    return values.get("MemTotal"), values.get("MemAvailable", values.get("MemFree"))


def _macos() -> tuple[int | None, int | None]:
    total = int(_run(["sysctl", "-n", "hw.memsize"]).strip())
    stats = _run(["vm_stat"])
    page = int(re.search(r"page size of (\d+) bytes", stats).group(1))  # type: ignore[union-attr]
    pages = {
        name.strip(): int(value.strip().rstrip("."))
        for name, value in re.findall(r"^Pages ([^:]+):\s+(\d+\.?)$", stats, re.MULTILINE)
    }
    # Free pages, plus pages macOS keeps "just in case" but gives back when asked.
    reusable = sum(pages.get(name, 0) for name in ("free", "inactive", "speculative", "purgeable"))
    return total, reusable * page


def _windows() -> tuple[int | None, int | None]:  # pragma: no cover - tested on Windows only
    class Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("total", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("total_page", ctypes.c_ulonglong),
            ("free_page", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("free_virtual", ctypes.c_ulonglong),
            ("free_extended", ctypes.c_ulonglong),
        ]

    status = Status()
    status.length = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return None, None
    return int(status.total), int(status.free)


def _run(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True, timeout=5).stdout


def _system_name(system: str) -> str:
    return {"Darwin": "macOS"}.get(system, system or "unknown system")
