"""``budget``: how much memory learning will take, before it starts.

While a brain learns, five things sit in memory:

1. **its numbers** (the weights): 4 bytes each, in ``float32``;
2. **their blame**: one blame per number, the same size again;
3. **the steps' memory**: ``smart_steps`` remembers 2 more numbers for each one
   (its rolling direction and its jumpiness), ``plain_steps`` 1;
4. **one step**: computing a step makes a few numbers for a moment, for each
   number of one layer at a time (5 for ``smart_steps``). The biggest layer counts;
5. **one bite**: while the brain thinks about a bite, every number it computes is
   kept, because ``find_who_to_blame()`` needs them to share the blame. Then each
   of them gets its blame, the same size, and the calculations in between need
   about as much again: 3 times what it keeps. This part grows with the bite size;
6. **the data**: all the examples, waiting their turn.

Items 1 to 4 depend on the brain, 5 on the bite size, 6 on the data. To know
item 5, smolbrain pushes **one** example of zeros through the brain and counts
every number it keeps: one example is cheap. The "3 times" and "5 for a step"
were measured on smolbrain itself, with Python's ``tracemalloc``.

Dictionary, section 6.
"""

from __future__ import annotations

from dataclasses import dataclass

from smolbrain.backend import get_backend
from smolbrain.core import Numbers, zeros
from smolbrain.core.autograd import walk_backwards
from smolbrain.hardware import Machine, in_words
from smolbrain.layers import Layer, learning_mode

__all__ = ["Budget", "thinking_memory"]

#: Operations that only look at the same numbers differently: they keep nothing new.
SAME_NUMBERS = frozenset({"reshape", "transpose"})
#: While learning, each number kept for a bite needs 3 times its room: itself, its
#: blame, and the calculations in between (measured with tracemalloc).
BLAMING = 3


@dataclass
class Budget:
    """What ``bro.budget()`` found. Every size is in bytes."""

    name: str
    #: How many numbers the brain learns.
    numbers: int
    #: Room for the numbers, their blame, and the steps' memory.
    weights: int
    blame: int
    steps: int
    #: The name of the way it learns, and how many numbers it remembers for each one.
    steps_name: str
    steps_per_number: int
    #: Room taken for a moment while computing one step.
    step: int
    #: Examples per bite, and how many bites make one step (``pretend_bigger_bites``).
    bite_size: int
    bites_per_step: int
    #: Room for one bite while learning: thinking, then blaming.
    bite: int
    #: How many examples, and the room they take (``None`` if there's no data yet).
    examples: int | None
    data: int | None
    #: The computer it runs on.
    machine: Machine

    @property
    def total(self) -> int:
        """Everything together, while learning."""
        return self.weights + self.blame + self.steps + self.step + self.bite + (self.data or 0)

    def __str__(self) -> str:
        bites = (
            f"bites of {self.bite_size}"
            if self.bites_per_step == 1
            else f"bites of {self.bite_size}, {self.bites_per_step} per step "
            f"(it feels like {self.bite_size * self.bites_per_step})"
        )
        rows = [
            ("its numbers", f"{self.numbers:,} numbers", self.weights),
            ("their blame", "one per number", self.blame),
            (
                f"{self.steps_name}' memory",
                f"{self.steps_per_number} per number",
                self.steps,
            ),
            ("one step", "working it out", self.step),
            (f"one bite of {self.bite_size}", "thinking, then blaming", self.bite),
        ]
        if self.examples is not None and self.data is not None:
            rows.append(("the data", f"{self.examples:,} examples", self.data))
        width = max(len(row[0]) for row in rows) + 2
        middle = max(len(row[1]) for row in rows) + 2
        lines = [f'brain "{self.name}": memory needed to learn, in {bites}', ""]
        lines += [f"  {a:<{width}}{b:<{middle}}{in_words(c):>10}" for a, b, c in rows]
        lines.append(f"  {'total':<{width + middle}}{in_words(self.total):>10}")
        if self.data is None:
            lines.append("  (plus the data: bro.budget(data) counts it)")
        lines += ["", self._verdict()]
        return "\n".join(lines)

    def _verdict(self) -> str:
        free = self.machine.free_memory
        if free is None:
            return "how much memory this computer has free is unknown: compare yourself."
        if self.total <= free:
            share = self.total / free
            return (
                f"it fits: {share:.0%} of the {in_words(free)} free on this computer."
                if share >= 0.005
                else f"it fits easily: the {in_words(free)} free on this computer are plenty."
            )
        return (
            f"it doesn't fit in the {in_words(free)} free on this computer. try smaller bites "
            "(bite_size=), with pretend_bigger_bites() to keep big steps."
        )


def thinking_memory(layer: Layer, example: tuple[int, ...]) -> int:
    """Bytes needed for one example while learning: what it keeps, its blame, the work.

    One example of zeros goes through ``layer``, recording everything, as when
    learning. Every number made along the way is counted (once), then tripled:
    during ``find_who_to_blame()``, each of them also gets its blame, and the
    calculations in between need about as much again.
    """
    backend = get_backend()
    with learning_mode(), backend.quiet_overflow():
        out = layer(zeros(1, *example))
    kept = 0
    for node in walk_backwards(out):
        if node._parents and node._op not in SAME_NUMBERS:
            kept += _room(node)
    return BLAMING * kept


def _room(numbers: Numbers) -> int:
    bits = "".join(c for c in numbers.dtype if c.isdigit())
    return numbers.size * (int(bits) // 8 if bits else 1)
