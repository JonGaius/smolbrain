"""``LittleChange``: two thin tables that, multiplied, change a big one (LoRA, chapter 12).

``x @ down @ up x strength``: ``down`` is (inputs, rank), ``up`` is (rank, outputs).
Together they make a change the size of a big table, from far fewer numbers.
``up`` starts at zero: at first, the change changes nothing.

How a brain uses them is in :mod:`smolbrain.llm.lora`. Dictionary, section 10.
"""

from __future__ import annotations

import math

from smolbrain.core import Numbers, random, zeros
from smolbrain.layers.base import Layer

__all__ = ["LittleChange"]


class LittleChange(Layer):
    """Two thin tables that, multiplied, change a big one: ``x @ down @ up x strength``."""

    def __init__(self, inputs: int, outputs: int, rank: int) -> None:
        self.rank = rank
        #: (inputs, rank): random, so that each of its ``rank`` columns sees something.
        self.down = Numbers(random(inputs, rank).data / math.sqrt(inputs), blame_me=True)
        #: (rank, outputs): zeros, so that at first nothing changes.
        self.up = zeros(rank, outputs, blame_me=True)
        #: How much the change counts: 16 / rank (what the LoRA paper calls alpha / r).
        self.strength = 16 / rank

    def think(self, x: Numbers) -> Numbers:
        return x @ self.down @ self.up * self.strength

    def as_table(self) -> Numbers:
        """The change, as a big table of the same size as the one it changes."""
        return self.down @ self.up * self.strength

    def __repr__(self) -> str:
        return f"little_change(rank={self.rank})"
