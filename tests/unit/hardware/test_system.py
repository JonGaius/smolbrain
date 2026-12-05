"""What this computer has: what_can_i_afford."""

import subprocess
from pathlib import Path
from typing import Any

import pytest

import smolbrain as sb
from smolbrain.hardware import Machine, in_words, system
from smolbrain.hardware.system import _linux


def test_what_can_i_afford_says_what_it_found(capsys: pytest.CaptureFixture[str]) -> None:
    machine = sb.what_can_i_afford()
    assert machine.cores >= 1
    text = capsys.readouterr().out
    assert text.startswith("this computer (")
    assert "core" in text
    assert "not used (smolbrain computes with the processor)" in text
    assert sb.system_info is sb.what_can_i_afford


def test_unknown_memory_is_said_unknown() -> None:
    text = str(Machine(memory=None, free_memory=None, cores=1, system=""))
    assert "memory:     unknown, unknown free right now" in text
    assert "1 core\n" in text
    assert "unknown system" in text


def test_linux_memory(tmp_path: Path) -> None:
    info = tmp_path / "meminfo"
    info.write_text("MemTotal:       8000000 kB\nMemFree:  100 kB\nMemAvailable:   4000000 kB\n")
    assert _linux(info) == (8000000 * 1024, 4000000 * 1024)
    info.write_text("MemTotal:       8000000 kB\nMemFree:  100 kB\nHugePages:\n")
    assert _linux(info) == (8000000 * 1024, 100 * 1024)


def test_each_system(monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = {
        "sysctl": "17179869184\n",
        "vm_stat": "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
        "Pages free:      100.\nPages active:      5.\nPages inactive:      50.\n"
        "Pages speculative:      10.\nPages purgeable:      1.\n",
    }

    def run(command: list[str], **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(command, 0, stdout=outputs[command[0]])

    monkeypatch.setattr(subprocess, "run", run)
    assert system._memory("Darwin") == (17179869184, 161 * 4096)
    monkeypatch.setattr(system, "_linux", lambda: (1, 2))
    assert system._memory("Linux") == (1, 2)
    monkeypatch.setattr(system, "_windows", lambda: (3, 4))
    assert system._memory("Windows") == (3, 4)
    assert system._memory("Plan9") == (None, None)

    def broken() -> Any:
        raise OSError("nope")

    monkeypatch.setattr(system, "_linux", broken)
    assert system._memory("Linux") == (None, None)


def test_in_words() -> None:
    assert in_words(512) == "512 bytes"
    assert in_words(1536) == "1.5 KB"
    assert in_words(3 * 1024**3) == "3.0 GB"
    assert in_words(5 * 1024**4) == "5.0 TB"
