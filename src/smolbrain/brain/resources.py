"""What a brain costs, and how to make it cheaper: ``budget``, ``squeeze``, ``fit_in``.

These are methods of :class:`~smolbrain.brain.Brain`. The general tools (the
memory count, the squeezed numbers) are in :mod:`smolbrain.efficiency`, and the
computer's memory in :mod:`smolbrain.hardware`.

Dictionary, section 6.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from smolbrain.core import Numbers
from smolbrain.data import Dataset
from smolbrain.efficiency import BITS, Budget, Squeezed, squeeze_layer, squeezed_bytes
from smolbrain.efficiency import thinking_memory as memory_for_one
from smolbrain.errors import BadDataError, NoDataError, TooBigError, WrongThingError
from smolbrain.hardware import in_words, what_can_i_afford
from smolbrain.training.optimizers import memory_per_number

if TYPE_CHECKING:
    from smolbrain.brain.brain import Brain

__all__ = ["budget", "fit_in", "in_bytes", "is_squeezed", "squeeze"]

#: Words for sizes, and how many bytes each one is (1 KB = 1,024 bytes).
UNITS = {"": 1, "B": 1, "BYTES": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}


def budget(
    bro: Brain, data: Dataset | None = None, *, bite_size: int | None = None, quiet: bool = False
) -> Budget:
    """How much memory learning will take, before it starts. Prints it, and returns it."""
    from smolbrain.brain.brain import AUTO_BITE_SIZE, AUTO_BITES_ABOVE

    data = data if data is not None else bro._stuff
    example = _one_example_shape(bro, data)
    if data is not None:
        bro._guess_what_is_missing(data.inputs, data.answers, data, quiet=True)
    bro._needs_answers()

    count = len(data) if data is not None else None
    if bite_size is None:
        if count is None:
            bite_size = AUTO_BITE_SIZE
        else:
            bite_size = AUTO_BITE_SIZE if count > AUTO_BITES_ABOVE else count
    per_example = memory_for_one(bro, example)
    numbers = bro.learnable()
    weights = sum(_room(n) for n in numbers)
    how = bro._learns_like
    steps_name = how if isinstance(how, str) else "your own steps"
    per_number, per_step = memory_per_number(how)
    biggest = max((_room(n) for n in numbers), default=0)
    found = Budget(
        name=bro.name,
        numbers=sum(n.size for n in numbers),
        weights=weights,
        blame=weights,
        steps=weights * per_number,
        steps_name=steps_name,
        steps_per_number=per_number,
        step=biggest * per_step,
        bite_size=bite_size,
        bites_per_step=bro._bites_per_step,
        bite=per_example * bite_size,
        examples=count,
        data=None if data is None else _room(data.inputs) + _room(data.answers),
        machine=what_can_i_afford(quiet=True),
    )
    if not quiet:
        print(found)
    return found


def squeeze(bro: Brain, bits: int = 8, *, quiet: bool = False) -> None:
    """Keep the brain's weights in ``bits`` bits (16 or 8), to take less room."""
    bro._needs_answers()
    if not bro.what_it_knows():
        raise NoDataError(
            f'brain "{bro.name}" has no numbers yet: there\'s nothing to squeeze.',
            try_this="squeeze a brain after it learned: bro.be_wrong_less(...), then bro.squeeze()",
        )
    before = bro.weigh().in_memory
    squeeze_layer(bro, bits)
    after = bro.weigh().in_memory
    line = (
        f"its weights were squeezed to {bits} bits: {in_words(before)} became "
        f"{in_words(after)}. it can answer, but not learn anymore."
    )
    bro.diary.write("squeezed", line)
    if not quiet:
        print(
            f'brain "{bro.name}" squeezed to {bits} bits: {in_words(before)} -> '
            f"{in_words(after)} in memory."
        )


def fit_in(bro: Brain, size: str | int, *, quiet: bool = False) -> int:
    """Squeeze the brain just enough to fit in ``size`` ("64KB", "4GB"...). Returns the bits."""
    room = in_bytes(size)
    numbers = list(bro.what_it_knows().values())
    if not numbers:
        raise NoDataError(
            f'brain "{bro.name}" has no numbers yet: there\'s nothing to fit.',
            try_this="fit a brain after it learned: bro.be_wrong_less(...), then bro.fit_in()",
        )
    sizes = {bits: sum(squeezed_bytes(n, bits) for n in numbers) for bits in (32, *BITS)}
    if sizes[32] <= room and not is_squeezed(bro):
        if not quiet:
            print(
                f'brain "{bro.name}" already fits in {in_words(room)}: it takes '
                f"{in_words(sizes[32])}. nothing to squeeze."
            )
        return 32
    for bits in BITS:
        if sizes[bits] <= room:
            squeeze(bro, bits, quiet=True)
            if not quiet:
                print(
                    f'brain "{bro.name}" squeezed to {bits} bits to fit in {in_words(room)}: '
                    f"{in_words(sizes[32])} -> {in_words(sizes[bits])} in memory."
                )
            return bits
    raise TooBigError(
        f'brain "{bro.name}" doesn\'t fit in {in_words(room)}, even squeezed to {BITS[-1]} bits: '
        f"it still takes {in_words(sizes[BITS[-1]])}.",
        try_this="a smaller brain: fewer neurons, or pattern finders and shrinks before them",
    )


def is_squeezed(bro: Brain) -> bool:
    return any(isinstance(n, Squeezed) for n in bro.what_it_knows().values())


def in_bytes(size: str | int) -> int:
    """``"64KB"`` is 65,536 bytes, ``"1.5 GB"`` is 1,610,612,736. A number is bytes."""
    if isinstance(size, int) and not isinstance(size, bool) and size > 0:
        return size
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*", str(size))
    unit = found.group(2).upper() if found else None
    if found is None or unit not in UNITS or float(found.group(1)) <= 0:
        raise BadDataError(
            f"{size!r} is not a size I understand.",
            try_this='a number and a unit, like "64KB", "500MB" or "4GB"',
        )
    return int(float(found.group(1)) * UNITS[str(unit)])


def _one_example_shape(bro: Brain, data: Dataset | None) -> tuple[int, ...]:
    if data is not None:
        return tuple(data.inputs.shape[1:])
    if bro.input is not None:
        return bro.input.shape
    if bro._seen_shape is not None:
        return bro._seen_shape
    raise WrongThingError(
        f'brain "{bro.name}" doesn\'t know what it looks at yet, so its size is unknown.',
        try_this="bro.budget(data), or bro.looks_at(...) first",
    )


def _room(numbers: Numbers) -> int:
    bits = "".join(c for c in numbers.dtype if c.isdigit())
    return numbers.size * (int(bits) // 8 if bits else 1)
