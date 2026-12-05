"""``why()``: every decision the brain made by itself, in plain words.

A brain that guesses things for you must be able to say what it guessed, and
why. Each decision is written down when it's made; ``why()`` reads them back.
"""

from __future__ import annotations

__all__ = ["Diary"]


class Diary:
    """The decisions behind a brain, one line per topic. A newer line replaces an older one."""

    def __init__(self) -> None:
        self._lines: dict[str, str] = {}

    def write(self, topic: str, line: str) -> None:
        """Note a decision about ``topic`` (``"looks"``, ``"judge"``...)."""
        self._lines[topic] = line

    def forget(self, topic: str) -> None:
        """Take back the decision about ``topic``, if there is one."""
        self._lines.pop(topic, None)

    @property
    def lines(self) -> dict[str, str]:
        """Every decision, by topic (a copy: changing it doesn't change the diary)."""
        return dict(self._lines)

    def read(self, name: str, order: list[str]) -> str:
        """Every decision, in the given order of topics, then any others."""
        topics = [t for t in order if t in self._lines]
        topics += [t for t in self._lines if t not in order]
        lines = [f'brain "{name}": what it decided, and why', ""]
        lines += [f"- {self._lines[topic]}" for topic in topics]
        return "\n".join(lines)
