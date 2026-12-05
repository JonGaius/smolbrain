"""``forger_and_detective``: two brains that learn against each other (chapter 17).

A forger turns random numbers into pictures. A detective looks at a picture and
says: real, or fake? They take turns:

1. the detective looks at real pictures and at the forger's latest fakes, and
   learns to tell them apart;
2. the forger learns to fool the detective: its blame flows back *through* the
   detective, who says exactly what made a fake look fake.

Neither ever sees what the other learned, only how well it worked. At the start,
both are bad. As the detective gets sharper, the forger has to get better, and
the other way around. Nobody tells the forger what a digit looks like: it finds
out from what gets it caught.

Its serious name is a *generative adversarial network* (GAN): the forger is the
*generator*, the detective the *discriminator*.
"""

from __future__ import annotations

from smolbrain.backend import get_backend
from smolbrain.brain.brain import Brain
from smolbrain.brain.inputs import columns
from smolbrain.brain.outputs import Drawing, yes_or_no
from smolbrain.core import Numbers, no_blame, ones, random, zeros
from smolbrain.data import Dataset
from smolbrain.errors import NoDataError, WrongShapeError, WrongThingError
from smolbrain.layers import learning_mode
from smolbrain.training import History
from smolbrain.training.losses import yes_no_surprise
from smolbrain.training.optimizers import SmartSteps

__all__ = ["GAN", "ForgerAndDetective", "forger_and_detective"]

#: The detective learns to say "real" at 90%, never 100%: a detective too sure of
#: itself gives the forger no hint at all (its blame fades to almost nothing).
SURE = 0.9


class ForgerAndDetective:
    """A forger and a detective, learning against each other. ``sb.forger_and_detective()``."""

    def __init__(
        self, forger: Brain, detective: Brain, *, ideas: int = 16, step: float = 0.0002
    ) -> None:
        for name, brain in (("forger", forger), ("detective", detective)):
            if not isinstance(brain, Brain):
                raise WrongThingError(
                    f"forger_and_detective() needs two brains, but the {name} is a "
                    f"{type(brain).__name__}.",
                    try_this='forger = sb.Brain("forger"); forger.thinks_with(128, 256)',
                )
        if forger is detective:
            raise WrongThingError(
                "the forger and the detective are the same brain: it would be fooling itself.",
                try_this="make two brains",
            )
        if not isinstance(ideas, int) or isinstance(ideas, bool) or ideas < 1:
            raise WrongShapeError(
                f"ideas= is how many random numbers the forger starts from, at least 1. "
                f"got {ideas!r}.",
                try_this="ideas=16",
            )
        #: Turns ``ideas`` random numbers into a picture.
        self.forger = forger
        #: Says how sure it is that a picture is real.
        self.detective = detective
        #: How many random numbers each fake starts from.
        self.ideas = ideas
        #: How wrong each one was, round after round.
        self.forger_history = History()
        self.detective_history = History()
        #: How big each brain's steps are.
        self.step = step
        self._steps: tuple[SmartSteps, SmartSteps] | None = None

    def _set_up(self, shape: tuple[int, ...]) -> tuple[SmartSteps, SmartSteps]:
        """Give each brain its first and last layers, once we know what a picture looks like."""
        if self._steps is not None:
            return self._steps
        self.forger.looks_at(columns(self.ideas))
        self.forger.output = Drawing(shape)
        self.forger.answer_layer = self.forger.output.last_layer()
        self.detective.answers(yes_or_no())
        with no_blame():
            self.forger(zeros(1, self.ideas))
            self.detective(zeros(1, *shape))
        # Slower steps, and less momentum, than usual: each brain's ground keeps moving.
        self._steps = (
            SmartSteps(self.forger.learnable(), step=self.step, keep_rolling=0.5),
            SmartSteps(self.detective.learnable(), step=self.step, keep_rolling=0.5),
        )
        return self._steps

    def be_wrong_less(
        self, data: Dataset, *, times: int = 10, bite_size: int = 64, quiet: bool = False
    ) -> History:
        """Learn against each other, ``times`` rounds through the real pictures of ``data``.

        At each bite, the detective learns once, then the forger. Returns the
        forger's history (the detective's is in ``detective_history``).
        """
        if not isinstance(data, Dataset) or len(data) == 0:
            raise NoDataError(
                "forger_and_detective learns from real pictures: give it a dataset.",
                try_this="duel.be_wrong_less(sb.datasets.digits())",
            )
        shape = tuple(data.inputs.shape[1:])
        forger_steps, detective_steps = self._set_up(shape)
        backend = get_backend()
        count, width = len(data), len(str(times))
        for done in range(1, times + 1):
            order = backend.shuffled_order(count)
            forger_total = detective_total = 0.0
            for start in range(0, count, bite_size):
                rows = order[start : start + bite_size]
                real = Numbers(backend.take(data.inputs.data, rows))
                size = real.shape[0]
                with learning_mode():
                    # 1. The detective: real ones are real (1), fakes are fakes (0).
                    with no_blame():
                        fakes = self.forger(random(size, self.ideas))
                    detective_steps.forget_blame()
                    caught = (
                        yes_no_surprise(self.detective(real), ones(size, 1) * SURE)
                        + yes_no_surprise(self.detective(fakes), zeros(size, 1))
                    ) * 0.5
                    caught.find_who_to_blame()
                    detective_steps.take_step()
                    # 2. The forger: it wants its fakes called real. The blame goes
                    # through the detective, who doesn't move this time.
                    forger_steps.forget_blame()
                    fooled = yes_no_surprise(
                        self.detective(self.forger(random(size, self.ideas))), ones(size, 1)
                    )
                    fooled.find_who_to_blame()
                    forger_steps.take_step()
                    detective_steps.forget_blame()
                forger_total += fooled.item() * size
                detective_total += caught.item() * size
            self.forger_history.losses.append(forger_total / count)
            self.detective_history.losses.append(detective_total / count)
            if not quiet and (done % max(1, times // 10) == 0 or done in (1, times)):
                print(
                    f"round {done:>{width}}/{times}  detective wrong by "
                    f"{detective_total / count:.4f}, forger wrong by {forger_total / count:.4f}"
                )
        self.forger.diary.write(
            "duel",
            f"it learned against a detective for {len(self.forger_history.losses)} rounds, "
            f"starting from {self.ideas} random numbers.",
        )
        return self.forger_history

    def dream(self, count: int = 8) -> Dataset:
        """``count`` fakes, from new random numbers: pictures nobody drew."""
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise WrongShapeError(
                f"dream() needs how many pictures to invent, at least 1. got {count!r}.",
                try_this="duel.dream(8)",
            )
        if self._steps is None:
            raise NoDataError(
                "the forger has never learned: its fakes would be noise.",
                try_this="duel.be_wrong_less(data) first",
            )
        with no_blame():
            fakes = self.forger(random(count, self.ideas))
        return Dataset(fakes, zeros(count), name="dreams", choices=["dream"])

    #: Serious alias of :meth:`dream`.
    sample = dream

    def __repr__(self) -> str:
        return f'forger_and_detective("{self.forger.name}", "{self.detective.name}")'


def forger_and_detective(
    forger: Brain, detective: Brain, *, ideas: int = 16, step: float = 0.0002
) -> ForgerAndDetective:
    """Two brains that learn against each other: a forger, and a detective.

    Give them their thinking layers only (``thinks_with``): the forger gets
    ``ideas`` random numbers in, and a picture out; the detective answers yes or
    no, "is it real?". Then ``be_wrong_less(data)`` and ``dream(8)``.
    """
    return ForgerAndDetective(forger, detective, ideas=ideas, step=step)


#: Serious alias of :class:`ForgerAndDetective`.
GAN = ForgerAndDetective
