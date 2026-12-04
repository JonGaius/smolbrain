"""``Brain``: a whole brain, described like a book.

    brain = sb.Brain("zones")
    brain.looks_at(sb.columns(2))
    brain.thinks_with(sb.neurons(16))
    brain.answers(sb.one_of("top", "left", "right"))

    brain.be_wrong_less(points, zones, times=100)
    brain.guess([0.5, -0.5])    # "right"

A ``Brain`` is a layer like any other: it runs its layers in order, then a last
layer made for its kind of answer. On top of that, it picks the right judge,
checks the data it gets, and remembers how its training went.

Dictionary, sections 2 and 5.
"""

from __future__ import annotations

import re
from typing import Any

from smolbrain import layers
from smolbrain.brain.inputs import LooksAt, as_looks_at, looks_at_from_data
from smolbrain.brain.outputs import Answers, answers_from_data, one_of
from smolbrain.core import Numbers, no_blame, zeros
from smolbrain.errors import NoAnswerError, WrongJudgeError, WrongShapeError, WrongThingError
from smolbrain.layers import Layer, Neurons, forget_on_purpose
from smolbrain.training import History
from smolbrain.training import be_wrong_less as train_layer
from smolbrain.training import how_wrong as judge_layer
from smolbrain.training.losses import Judge, find_judge
from smolbrain.training.optimizers import OptimizerMaker, find_optimizer

__all__ = ["Brain", "Model"]


class Brain(Layer):
    """A whole brain: what it looks at, how it thinks, what it answers."""

    def __init__(self, name: str = "brain") -> None:
        self.name = name
        #: The layers it thinks with, in order (the answer layer is not in here).
        self.layers: list[Layer] = []
        #: What one example looks like, from ``looks_at()``.
        self.input: LooksAt | None = None
        #: What it answers, from ``answers()``.
        self.output: Answers | None = None
        #: The last layer, made by ``answers()``.
        self.answer_layer: Neurons | None = None
        #: Every round of training so far.
        self.history = History()
        self._judge: Judge | None = None
        self._learns_like: str | OptimizerMaker = "smart_steps"
        self._slow_down = False
        self._calm_down: float | None = None
        self._patience: int | None = None
        self._seen_shape: tuple[int, ...] | None = None

    # ------------------------------------------------------------ describing it

    def looks_at(self, what: LooksAt | int | tuple[int, ...]) -> None:
        """What one example looks like: ``sb.columns(8)``, ``sb.image(28, 28)``.

        Shortcuts: ``8`` for 8 columns, ``(28, 28)`` for 28 x 28 images.
        Leave it out, and the brain finds out from the first data it learns from.
        """
        self.input = as_looks_at(what)

    def thinks_with(self, *layers: Layer | int) -> None:
        """Add layers, in order. Calling it again adds more after them.

        Shortcut: a number is a layer of that many neurons. ``thinks_with(16, 16)``
        is ``thinks_with(sb.neurons(16), sb.neurons(16))``.
        """
        made = [_as_layer(layer) for layer in layers]
        self.layers.extend(made)

    def forget_on_purpose(self, share: float) -> None:
        """Add a layer that forgets ``share`` of its numbers while learning (dropout)."""
        self.layers.append(forget_on_purpose(share))

    def answers(self, *what: Answers | str | list[str]) -> None:
        """What the brain answers: ``sb.one_of(10)``, ``sb.yes_or_no()``, ``sb.a_number()``...

        This adds the last layer, with the right number of neurons and activation,
        and picks the judge. Calling it again replaces the last layer.

        Shortcut: names are one choice among them. ``answers("cat", "dog")`` is
        ``answers(sb.one_of("cat", "dog"))``. Leave it out, and the brain guesses
        from the answers it learns from.
        """
        self.output = _as_answers(what)
        self.answer_layer = Neurons(self.output.neurons, then=self.output.then)

    # ------------------------------------------------------------ how it learns

    def learns_like(self, how: str | OptimizerMaker) -> None:
        """How it takes its steps: ``"smart_steps"`` (Adam, the default), ``"plain_steps"``..."""
        find_optimizer(how)  # complain now about a wrong name, not at training time
        self._learns_like = how

    def judged_by(self, judge: str | Judge) -> None:
        """Choose the judge yourself. Usually not needed: ``answers()`` picks the right one."""
        self._judge = find_judge(judge)
        if self.output is not None:
            self._fair_judge(self.output)  # complain now, not at training time

    def slow_down_over_time(self, on: bool = True) -> None:
        """Shrink the step size gently, until the last round of each training."""
        self._slow_down = on

    def calm_down(self, limit: float = 1.0) -> None:
        """Never let the blame grow bigger than ``limit`` (gradient clipping)."""
        self._calm_down = limit

    def stop_when_bored(self, patience: int = 3) -> None:
        """Stop training when the loss hasn't improved for ``patience`` rounds."""
        self._patience = patience

    def be_wrong_less(
        self,
        inputs: object,
        answers: object,
        *,
        times: int = 10,
        step: float | None = None,
        carefully: bool = False,
        bite_size: int | None = None,
        quiet: bool = False,
    ) -> History:
        """Learn to give ``answers`` for ``inputs``, ``times`` rounds. See chapter 3.

        The judge comes from ``answers()``, and the other settings from
        ``learns_like()``, ``calm_down()``, ``stop_when_bored()``...
        """
        output = self._guess_what_is_missing(inputs, answers, quiet)
        history = train_layer(
            self,
            _as_numbers(inputs),
            output.prepare(answers),
            times=times,
            judged_by=self._fair_judge(output),
            learns_like=self._learns_like,
            step=step,
            carefully=carefully,
            bite_size=bite_size,
            calm_down=self._calm_down,
            slow_down_over_time=self._slow_down,
            stop_when_bored=self._patience,
            quiet=quiet,
        )
        self.history.losses.extend(history.losses)
        self.history.stopped_early = history.stopped_early
        return history

    def how_wrong(self, inputs: object, answers: object) -> float:
        """How wrong the brain is on some examples, without learning anything."""
        output = self._needs_answers()
        return judge_layer(
            self,
            _as_numbers(inputs),
            output.prepare(answers),
            judged_by=self._fair_judge(output),
        )

    # ------------------------------------------------------------ using it

    def think(self, x: Numbers) -> Numbers:
        self._needs_answers()
        assert self.answer_layer is not None
        single = self._is_one_example(x)
        if single:
            x = x.reshape(1, *x.shape)
        self._check_examples(x)
        for layer in [*self.layers, self.answer_layer]:
            x = layer(x)
        return x.reshape(*x.shape[1:]) if single else x

    def guess(self, x: object) -> Any:
        """The brain's answer for one example, or a list of answers for many.

        The answer is in the brain's own words: a choice (or its name) for
        ``one_of``, ``True``/``False`` for ``yes_or_no``, a number for ``a_number``.
        """
        output = self._needs_answers()
        x = _as_numbers(x)
        single = self._is_one_example(x)
        with no_blame():
            outputs = self(x.reshape(1, *x.shape) if single else x)
        guesses = output.read(outputs)
        return guesses[0] if single else guesses

    def show_me_inside(self) -> None:
        """Print the layers, how many numbers each one learns, and the brain's size."""
        print(_inside(self))

    def __repr__(self) -> str:
        looks = f"looks at {self.input}" if self.input else "looks at ?"
        answers = f"answers {self.output}" if self.output else "answers ?"
        count = len(self.layers)
        return f'Brain("{self.name}": {looks}, {count} layer{"s" * (count != 1)}, {answers})'

    # ------------------------------------------------------------ checks

    def _guess_what_is_missing(self, inputs: object, answers: object, quiet: bool) -> Answers:
        """Before learning: what it looks at and what it answers, if nobody said."""
        guessed: list[str] = []
        if self.input is None:
            example = tuple(_as_numbers(inputs).shape[1:])
            self.input = looks_at_from_data(example)
            if self.input is not None:
                guessed.append(f"looks at {self.input}")
        if self.output is None:
            self.output = answers_from_data(answers)
            self.answer_layer = Neurons(self.output.neurons, then=self.output.then)
            guessed.append(f"answers {self.output}")
        if guessed and not quiet:
            print(f'brain "{self.name}" {" and ".join(guessed)} (guessed from the data)')
        return self.output

    def _needs_answers(self) -> Answers:
        if self.output is None:
            raise NoAnswerError(
                f'brain "{self.name}" knows how to look and think, but not what to answer.',
                try_this="brain.answers(sb.one_of(10)), sb.yes_or_no() or sb.a_number()",
            )
        return self.output

    def _fair_judge(self, output: Answers) -> Judge:
        judge = self._judge or output.judge
        if judge not in output.fair_judges and _is_smolbrain_judge(judge):
            fair = ", ".join(f'"{j.__name__}"' for j in output.fair_judges)
            raise WrongJudgeError(
                f"{judge.__name__} can't judge a brain that answers {output}.",
                try_this=f"judged_by({fair.split(', ')[0]}), or leave judged_by() out: "
                "the brain picks the right judge itself",
            )
        return judge

    def _is_one_example(self, x: Numbers) -> bool:
        if self.input is not None:
            return x.shape == self.input.shape
        return len(x.shape) == 1

    def _check_examples(self, x: Numbers) -> None:
        example = tuple(x.shape[1:])
        if self.input is not None and len(x.shape) == len(self.input.shape):
            raise WrongShapeError(  # one example on its own, but the wrong size
                f'brain "{self.name}" looks at {self.input}, but got one example '
                f"of shape {x.shape}, instead of {self.input.shape}.",
                try_this="check the example, or change brain.looks_at()",
            )
        if self.input is not None and example != self.input.shape:
            raise WrongShapeError(
                f'brain "{self.name}" looks at {self.input}, but got examples of shape {example}.',
                try_this="check the shape of your data, or change brain.looks_at()",
            )
        self._seen_shape = example


#: Serious alias of :class:`Brain`.
Model = Brain


# ---------------------------------------------------------------- helpers


def _as_numbers(data: object) -> Numbers:
    return data if isinstance(data, Numbers) else Numbers(data)


def _as_layer(layer: object) -> Layer:
    if isinstance(layer, Layer):
        return layer
    if isinstance(layer, int) and not isinstance(layer, bool):
        return Neurons(layer)
    if isinstance(layer, type) and issubclass(layer, Layer):
        maker = re.sub(r"(?<!^)(?=[A-Z])", "_", layer.__name__).lower()  # ForgetOnPurpose
        made_with = f"sb.{maker}(...)" if hasattr(layers, maker) else f"{layer.__name__}(...)"
        hint = f"a layer is made with brackets: {made_with}"
    elif callable(layer):
        hint = "activations go inside neurons: sb.neurons(16, then=sb.squash01)"
    else:
        hint = "a number of neurons, like 16, or layers like sb.neurons(16), sb.flatten()..."
    raise WrongThingError(f"thinks_with() needs layers, got {layer!r}.", try_this=hint)


def _as_answers(what: tuple[Answers | str | list[str], ...]) -> Answers:
    if len(what) == 1 and isinstance(what[0], Answers):
        return what[0]
    if len(what) == 1 and isinstance(what[0], list):
        what = tuple(what[0])  # answers(["cat", "dog"]) works too
    names = [name for name in what if isinstance(name, str)]
    if what and len(names) == len(what):
        return one_of(*names)
    raise WrongThingError(
        f"answers() needs a kind of answer, or the names of the choices. got {what!r}.",
        try_this='brain.answers("cat", "dog"), sb.yes_or_no(), sb.some_of(5) or sb.a_number()',
    )


def _is_smolbrain_judge(judge: Judge) -> bool:
    """Our own judges are checked; a judge you wrote yourself is trusted."""
    return getattr(judge, "__module__", "") == "smolbrain.training.losses"


def _inside(brain: Brain) -> str:
    """The text printed by ``show_me_inside()``."""
    shape = brain.input.shape if brain.input else brain._seen_shape
    layers: list[Layer] = list(brain.layers)
    if brain.answer_layer is not None:
        layers.append(brain.answer_layer)

    # Push one example of zeros through, to build the layers and see what each gives.
    gives: list[str] = ["?"] * len(layers)
    if shape is not None:
        x = zeros(1, *shape)
        with no_blame():
            for i, layer in enumerate(layers):
                x = layer(x)
                gives[i] = " x ".join(str(size) for size in x.shape[1:])

    rows = [("", "layer", "gives", "numbers")]
    total, dtype = 0, "float32"
    for i, layer in enumerate(layers, start=1):
        numbers = layer.learnable()
        built = not isinstance(layer, Neurons) or layer.weights is not None
        count = sum(n.size for n in numbers)
        total += count
        dtype = numbers[0].dtype if numbers else dtype
        rows.append((str(i), repr(layer), gives[i - 1], f"{count:,}" if built else "?"))

    widths = [max(len(row[c]) for row in rows) for c in range(4)]
    table = [
        f"  {row[0]:>{widths[0]}}  {row[1]:<{widths[1]}}  {row[2]:<{widths[2]}}  "
        f"{row[3]:>{widths[3]}}".rstrip()
        for row in rows
    ]
    looks = brain.input or "?"
    answers = brain.output or "?"
    judge = brain._judge or (brain.output.judge if brain.output else None)
    how = brain._learns_like if isinstance(brain._learns_like, str) else "your own steps"
    lines = [
        f'brain "{brain.name}": looks at {looks}, answers {answers}',
        "",
        *table,
        "",
        f"  {total:,} numbers to learn, {_size(total * _bytes_per_number(dtype))}",
        f"  judged by {judge.__name__ if judge else '?'}, learns like {how}",
    ]
    return "\n".join(lines)


def _bytes_per_number(dtype: str) -> int:
    """float32 is 32 bits: 4 bytes. float16 is 2 bytes."""
    bits = "".join(c for c in dtype if c.isdigit())
    return int(bits) // 8 if bits else 4


def _size(count: int) -> str:
    """1536 bytes becomes "1.5 KB"."""
    size = float(count)
    for unit in ("bytes", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
