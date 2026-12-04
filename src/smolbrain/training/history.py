"""``History``: how wrong the brain was, round after round."""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["History"]


@dataclass
class History:
    """What ``be_wrong_less`` returns: the loss of every round."""

    #: The average loss of each round, in order.
    losses: list[float] = field(default_factory=list)
    #: The loss on the check data after each round, if ``check_with`` was given.
    check_losses: list[float] = field(default_factory=list)
    #: True if ``stop_when_bored`` ended training before the last round.
    stopped_early: bool = False

    @property
    def rounds(self) -> int:
        """How many rounds were done."""
        return len(self.losses)

    @property
    def first(self) -> float:
        return self.losses[0]

    @property
    def last(self) -> float:
        return self.losses[-1]

    @property
    def best(self) -> float:
        return min(self.losses)

    def __repr__(self) -> str:
        if not self.losses:
            return "History(no rounds)"
        early = ", stopped early" if self.stopped_early else ""
        check = f" ({self.check_losses[-1]:.4f} on the check data)" if self.check_losses else ""
        return (
            f"History({self.rounds} rounds: wrong by {self.first:.4f} at first, "
            f"{self.last:.4f} at the end{check}{early})"
        )
