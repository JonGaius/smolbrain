"""How the brain takes its steps.

Once every number knows its share of the blame, it has to move. Chapter 1 did it
by hand: ``w.data -= 0.1 * w.blame``. That's ``PlainSteps``. ``SmartSteps`` adds
two ideas that make learning much faster in practice:

- **momentum**: keep some of the previous steps' direction, like a ball rolling
  downhill, so small bumps don't stop it;
- **a step size per number**: numbers whose blame jumps around get smaller steps,
  numbers with steady blame get bigger ones.

``SmartSteps`` is the method known as *Adam*. It's the default.

Dictionary, section 5.
"""

from __future__ import annotations

import difflib
import functools
from collections.abc import Callable, Iterable

from smolbrain.backend import Array
from smolbrain.core import Numbers
from smolbrain.errors import NotFoundError, NothingToBlameError

__all__ = [
    "SGD",
    "Adam",
    "Optimizer",
    "PlainSteps",
    "SmartSteps",
    "find_optimizer",
    "make_optimizer",
    "memory_per_number",
]


class Optimizer:
    """Moves numbers against their blame. Subclasses decide how big each step is."""

    #: The step size used when none is given.
    default_step = 0.01
    #: How many numbers it remembers for each number it moves (for ``bro.budget()``).
    memory_per_number = 0
    #: While computing a step, how many numbers it makes for a moment, for each number
    #: of the layer it's moving (one layer at a time).
    room_per_step = 2

    def __init__(self, numbers: Iterable[Numbers], *, step: float | None = None) -> None:
        self.numbers = list(numbers)
        if not self.numbers:
            raise NothingToBlameError(
                "there is nothing to learn: the list of numbers is empty.",
                try_this="pass brain.learnable(), after the brain has thought once "
                "(or build its layers with inputs=)",
            )
        #: How far each step goes. Called the *learning rate* elsewhere.
        self.step_size = self.default_step if step is None else step
        self.steps_taken = 0

    def take_step(self) -> None:
        """Move every number a little, against its blame."""
        self.steps_taken += 1
        for i, number in enumerate(self.numbers):
            if number.blame is not None:
                number.data = number.data - self._move(i, number.data, number.blame)

    def _move(self, i: int, value: Array, blame: Array) -> Array:
        """How much to subtract from number ``i``."""
        raise NotImplementedError

    def forget_blame(self) -> None:
        """Clear the blame of every number."""
        for number in self.numbers:
            number.forget_blame()

    #: Serious alias of :meth:`take_step`.
    step = take_step
    #: Serious alias of :meth:`forget_blame`.
    zero_grad = forget_blame


class PlainSteps(Optimizer):
    """The simplest way: step size x blame, for every number.

    ``keep_rolling`` (between 0 and 1) adds momentum: 0.9 means each step keeps 90%
    of the previous one's direction. Its serious name is SGD, *stochastic gradient
    descent*.
    """

    default_step = 0.1
    memory_per_number = 1  # its last move, for keep_rolling

    def __init__(
        self, numbers: Iterable[Numbers], *, step: float | None = None, keep_rolling: float = 0.0
    ) -> None:
        super().__init__(numbers, step=step)
        self.keep_rolling = keep_rolling
        self._speed: list[Array | None] = [None] * len(self.numbers)

    def _move(self, i: int, value: Array, blame: Array) -> Array:
        speed = self._speed[i]
        speed = blame if speed is None else self.keep_rolling * speed + blame
        self._speed[i] = speed
        return self.step_size * speed


class SmartSteps(Optimizer):
    """Momentum, plus a step size adapted to each number. Its serious name is Adam.

    - ``step``: the base step size (0.01 by default).
    - ``shrink_weights``: also pull every number a little towards 0 at each step,
      which keeps the brain from relying on a few huge weights. 0.01 is common.
      (Adam with this is called *AdamW*.)
    """

    default_step = 0.01
    memory_per_number = 2  # its rolling direction, and its jumpiness
    room_per_step = 5  # the new direction, jumpiness, their corrections, the move

    def __init__(
        self,
        numbers: Iterable[Numbers],
        *,
        step: float | None = None,
        shrink_weights: float = 0.0,
        keep_rolling: float = 0.9,
        remember_jumps: float = 0.999,
    ) -> None:
        super().__init__(numbers, step=step)
        self.shrink_weights = shrink_weights
        self.keep_rolling = keep_rolling
        self.remember_jumps = remember_jumps
        self._direction: list[Array | None] = [None] * len(self.numbers)
        self._jumpiness: list[Array | None] = [None] * len(self.numbers)

    def _move(self, i: int, value: Array, blame: Array) -> Array:
        # 1. The rolling direction: mostly the previous direction, a bit of the new blame.
        direction = self._direction[i]
        direction = (1 - self.keep_rolling) * blame + (
            0 if direction is None else self.keep_rolling * direction
        )
        # 2. How jumpy this number's blame is: a rolling average of blame squared.
        jumpiness = self._jumpiness[i]
        jumpiness = (1 - self.remember_jumps) * blame**2 + (
            0 if jumpiness is None else self.remember_jumps * jumpiness
        )
        self._direction[i], self._jumpiness[i] = direction, jumpiness

        # Both averages start at 0, so they're too small for the first steps: correct that.
        t = self.steps_taken
        direction_now = direction / (1 - self.keep_rolling**t)
        jumpiness_now = jumpiness / (1 - self.remember_jumps**t)

        # 3. Step along the direction, smaller where the blame is jumpy.
        move = self.step_size * direction_now / (jumpiness_now**0.5 + 1e-8)
        return move + self.step_size * self.shrink_weights * value


#: Serious alias of :class:`PlainSteps`.
SGD = PlainSteps
#: Serious alias of :class:`SmartSteps`.
Adam = SmartSteps

OptimizerMaker = Callable[..., Optimizer]

OPTIMIZERS: dict[str, tuple[OptimizerMaker, dict[str, float]]] = {
    "smart_steps": (SmartSteps, {}),
    "adam": (SmartSteps, {}),
    "adamw": (SmartSteps, {"shrink_weights": 0.01}),
    "plain_steps": (PlainSteps, {}),
    "sgd": (PlainSteps, {}),
}


def find_optimizer(how: str | OptimizerMaker) -> OptimizerMaker:
    """The way of learning called ``how`` (``"smart_steps"``, ``"adam"``, ``"sgd"``...).

    Gives back something to call with ``(numbers, step=...)``. A class is returned as is.
    """
    if callable(how):
        return how
    if how in OPTIMIZERS:
        maker, options = OPTIMIZERS[how]
        return functools.partial(maker, **options)
    close = difflib.get_close_matches(how, OPTIMIZERS, n=1)
    raise NotFoundError(
        f'there is no way of learning called "{how}".'
        + (f' did you mean "{close[0]}"?' if close else ""),
        try_this="one of: " + ", ".join(OPTIMIZERS),
    )


def memory_per_number(how: str | OptimizerMaker) -> tuple[int, int]:
    """For each number it moves: how many it remembers, and how many it makes for a moment."""
    maker = find_optimizer(how)
    made = getattr(maker, "func", maker)  # a name gives a functools.partial of a class
    return int(getattr(made, "memory_per_number", 0)), int(getattr(made, "room_per_step", 2))


def make_optimizer(
    how: str | OptimizerMaker, numbers: Iterable[Numbers], *, step: float | None = None
) -> Optimizer:
    """An optimizer from its name (``"smart_steps"``, ``"adam"``, ``"sgd"``...) or its class."""
    return find_optimizer(how)(numbers, step=step)
