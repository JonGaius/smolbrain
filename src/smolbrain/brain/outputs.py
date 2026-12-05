"""What a brain answers: ``one_of``, ``yes_or_no``, ``some_of``, ``a_number``, ``next_word``.

Saying what the brain answers decides three things for you:

1. its last layer: how many neurons, and which activation;
2. its judge: how its mistakes are measured;
3. how its outputs are read back as answers: a name, ``True``, a number...

Dictionary, section 2.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from typing import Any

from smolbrain.backend import get_backend
from smolbrain.core import Numbers
from smolbrain.data import Dataset
from smolbrain.errors import BadDataError, NoAnswerError, WrongShapeError, WrongThingError
from smolbrain.layers import into_percentages, squash01
from smolbrain.layers.dense import Activation, Neurons
from smolbrain.observe import HowSure
from smolbrain.training.losses import Judge, squared_error, surprise, yes_no_surprise

__all__ = [
    "Answers",
    "Drawing",
    "Itself",
    "LessNoise",
    "a_number",
    "answers_from_data",
    "autoencoder",
    "diffusion",
    "in_brain_words",
    "itself",
    "less_noise",
    "next_word",
    "one_of",
    "some_of",
    "yes_or_no",
]


class Answers:
    """What a brain answers. Make one with ``sb.one_of()``, ``sb.yes_or_no()``..."""

    #: Said in words, like "one of 3 choices".
    words: str
    #: How many neurons the last layer needs.
    neurons: int
    #: The activation of the last layer.
    then: Activation | None
    #: The judge used when none is chosen.
    judge: Judge
    #: The judges that make sense for this kind of answer.
    fair_judges: tuple[Judge, ...]

    #: True if the right answer of each example is the example itself (``itself``).
    copies_input = False

    def last_layer(self) -> Neurons:
        """The brain's last layer: the right number of neurons, and the activation."""
        return Neurons(self.neurons, then=self.then)

    def sees(self, example: tuple[int, ...]) -> None:
        """The shape of one example, each time the brain thinks. Most answers don't care."""

    def before_thinking(self, x: Numbers) -> Numbers:
        """What the layers get, from the examples. The examples themselves, mostly."""
        return x

    def prepare(self, answers: object) -> Numbers:
        """Turn the right answers into numbers the judge understands."""
        raise NotImplementedError

    def read(self, outputs: Numbers) -> list[Any]:
        """Turn the last layer's numbers into one answer per example."""
        raise NotImplementedError

    def sureness(self, outputs: Numbers) -> list[HowSure]:
        """How sure the brain is of each possible answer, for each example."""
        raise WrongThingError(
            f"how_sure() works for choices and yes/no, but this brain answers {self.words}.",
            try_this="bro.guess(x) gives the number; bro.prove_it(data) says how far off it is",
        )

    def read_answers(self, prepared: Numbers) -> list[Any]:
        """Turn right answers, as made by :meth:`prepare`, into the words of ``read``."""
        return self.read(prepared)

    @property
    def choices(self) -> list[Any] | None:
        """Every possible answer, in order, if there is one answer among a few."""
        return None

    #: True if the brain answers numbers, False if it chooses.
    is_number = False

    def __str__(self) -> str:
        return self.words


# ---------------------------------------------------------------- one choice


class OneOf(Answers):
    """One choice among several. Judged by ``surprise``."""

    then = None  # surprise wants raw scores
    judge = staticmethod(surprise)
    fair_judges = (surprise,)

    def __init__(self, choices: Sequence[int | str]) -> None:
        self.count, self.names = _count_and_names("one_of", choices)
        self.neurons = self.count
        self.words = _choice_words("one of", self.count, self.names)

    def prepare(self, answers: object) -> Numbers:
        if self.names is not None and _has_text(answers):
            answers = [_index_of(name, self.names) for name in _as_list(answers)]
        found = _as_numbers(answers)
        if len(found.shape) == 2 and found.shape[1] == 1:
            found = found.reshape(-1)  # a column of choices is fine too
        if len(found.shape) == 1:
            biggest = found.max().item()
            if biggest > self.count - 1:
                raise BadDataError(
                    f"the answers go up to {biggest:g}, but this brain answers "
                    f"one of {self.count} (numbered 0 to {self.count - 1}).",
                    try_this=f"bro.answers(sb.one_of({int(biggest) + 1}))",
                )
        return found

    def read(self, outputs: Numbers) -> list[Any]:
        picks = [row.index(max(row)) for row in outputs.tolist()]
        return picks if self.names is None else [self.names[i] for i in picks]

    def read_answers(self, prepared: Numbers) -> list[Any]:
        labels = self.choices
        return [labels[int(i)] for i in prepared.tolist()]

    def sureness(self, outputs: Numbers) -> list[HowSure]:
        shares: list[list[float]] = into_percentages(outputs).tolist()
        labels = self.choices
        return [HowSure(zip(labels, row, strict=True)) for row in shares]

    @property
    def choices(self) -> list[Any]:
        return list(range(self.count)) if self.names is None else list(self.names)


def one_of(*choices: int | str) -> OneOf:
    """The brain picks one choice among several.

    Give how many choices, ``sb.one_of(10)``, or their names,
    ``sb.one_of("cat", "dog", "bird")``. With names, the answers can be names
    too, and ``bro.guess()`` answers with names.
    """
    return OneOf(choices)


# ---------------------------------------------------------------- yes or no


class YesOrNo(Answers):
    """Yes or no. Judged by ``yes_no_surprise``."""

    words = "yes or no"
    neurons = 1
    then = staticmethod(squash01)  # the chance of "yes", between 0 and 1
    judge = staticmethod(yes_no_surprise)
    fair_judges = (yes_no_surprise, squared_error)

    def prepare(self, answers: object) -> Numbers:
        found = _as_numbers(answers)
        if len(found.shape) == 1:
            found = found.reshape(-1, 1)  # one answer per row
        _check_between_0_and_1(found, "yes/no answers must be 1 (yes) or 0 (no)")
        return found

    def read(self, outputs: Numbers) -> list[Any]:
        return [chance >= 0.5 for chance in outputs.reshape(-1).tolist()]

    def sureness(self, outputs: Numbers) -> list[HowSure]:
        return [HowSure({True: p, False: 1 - p}) for p in outputs.reshape(-1).tolist()]

    @property
    def choices(self) -> list[Any]:
        return [True, False]


def yes_or_no() -> YesOrNo:
    """The brain answers yes or no. The answers are ``1`` / ``True`` for yes, ``0`` for no."""
    return YesOrNo()


# ---------------------------------------------------------------- some choices


class SomeOf(Answers):
    """Any number of choices at once. Each choice is its own yes/no question."""

    then = staticmethod(squash01)
    judge = staticmethod(yes_no_surprise)
    fair_judges = (yes_no_surprise, squared_error)

    def __init__(self, choices: Sequence[int | str]) -> None:
        self.count, self.names = _count_and_names("some_of", choices)
        self.neurons = self.count
        self.words = _choice_words("some of", self.count, self.names)

    def prepare(self, answers: object) -> Numbers:
        rows = _as_list(answers)
        if self.names is not None and any(_has_text(row) for row in rows):
            names = self.names
            answers = [[float(name in _as_list(row)) for name in names] for row in rows]
            for row in rows:
                for name in _as_list(row):
                    _index_of(name, names)  # complain about unknown names
        found = _as_numbers(answers)
        if len(found.shape) != 2 or found.shape[1] != self.count:
            raise WrongShapeError(
                f"some_of({self.count}) needs one row of {self.count} yes/no answers "
                f"per example, got answers of shape {found.shape}.",
                try_this="[1, 0, 1] means: choices 0 and 2, not choice 1",
            )
        _check_between_0_and_1(found, "each answer must be 1 (yes) or 0 (no)")
        return found

    def read(self, outputs: Numbers) -> list[Any]:
        picked = [[i for i, chance in enumerate(row) if chance >= 0.5] for row in outputs.tolist()]
        if self.names is None:
            return picked
        names = self.names
        return [[names[i] for i in row] for row in picked]

    def sureness(self, outputs: Numbers) -> list[HowSure]:
        labels = list(range(self.count)) if self.names is None else self.names
        rows: list[list[float]] = outputs.tolist()
        return [HowSure(zip(labels, row, strict=True)) for row in rows]


def some_of(*choices: int | str) -> SomeOf:
    """The brain picks any number of choices at once (none, one, or several).

    Like ``one_of``: give how many choices, or their names. A photo can show a
    cat *and* a dog: ``sb.some_of("cat", "dog", "bird")``.
    """
    return SomeOf(choices)


# ---------------------------------------------------------------- a number


class ANumber(Answers):
    """One or more numbers. Judged by ``squared_error``."""

    then = None  # any number, negative or huge
    is_number = True
    judge = staticmethod(squared_error)
    fair_judges = (squared_error,)

    def __init__(self, count: int) -> None:
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise WrongShapeError(
                f"a_number() needs how many numbers to answer, at least 1. got {count!r}.",
                try_this="sb.a_number() for one number",
            )
        self.neurons = count
        self.words = "a number" if count == 1 else f"{count} numbers"

    def prepare(self, answers: object) -> Numbers:
        found = _as_numbers(answers)
        if len(found.shape) == 1 and self.neurons == 1:
            found = found.reshape(-1, 1)  # one answer per row
        return found

    def read(self, outputs: Numbers) -> list[Any]:
        rows: list[list[float]] = outputs.tolist()
        return [row[0] for row in rows] if self.neurons == 1 else rows


def a_number(count: int = 1) -> ANumber:
    """The brain answers a number (a price, a temperature). ``count`` numbers if more than 1."""
    return ANumber(count)


# ---------------------------------------------------------------- the next word


class NextWord(Answers):
    """The next piece of text, after each piece. Judged by ``surprise``.

    A brain that writes (chapter 11) guesses, after every piece it reads, the
    piece that comes next: one choice among all the pieces it knows, for every
    place of the text at once.
    """

    then = None  # surprise wants raw scores
    judge = staticmethod(surprise)
    fair_judges = (surprise,)

    def __init__(self, pieces: Sequence[str]) -> None:
        if len(pieces) < 2 or not all(isinstance(piece, str) for piece in pieces):
            raise WrongThingError(
                f"next_word() needs the pieces of text it chooses from, at least 2. "
                f"got {list(pieces)[:5]!r}.",
                try_this="sb.next_word(chopper.pieces), with a chopper from sb.make_chopper()",
            )
        #: Every piece it can answer, in order.
        self.pieces = list(pieces)
        self.neurons = len(self.pieces)
        self.words = f"the next piece of text, among {len(self.pieces):,}"

    def prepare(self, answers: object) -> Numbers:
        found = _as_numbers(answers)
        biggest = found.max().item()
        if biggest > len(self.pieces) - 1:
            raise BadDataError(
                f"the answers go up to piece {biggest:g}, but this brain knows "
                f"{len(self.pieces)} pieces (numbered 0 to {len(self.pieces) - 1}).",
                try_this="cut the text with the same chopper as the brain",
            )
        return found

    def read(self, outputs: Numbers) -> list[Any]:
        """The piece most likely to come after the last one, for each example."""
        return [self.pieces[row.index(max(row))] for row in _last_word(outputs).tolist()]

    def read_answers(self, prepared: Numbers) -> list[Any]:
        rows = prepared.reshape(prepared.shape[0], -1).tolist()
        return [self.pieces[int(row[-1])] for row in rows]

    def sureness(self, outputs: Numbers) -> list[HowSure]:
        shares: list[list[float]] = into_percentages(_last_word(outputs)).tolist()
        return [HowSure(zip(self.pieces, row, strict=True)) for row in shares]

    @property
    def choices(self) -> list[Any]:
        return list(self.pieces)


def next_word(pieces: Sequence[str]) -> NextWord:
    """The brain answers the next piece of text, among ``pieces`` (a language model).

    Usually not needed: ``sb.Blabber`` sets it up with the pieces of its chopper.
    """
    return NextWord(pieces)


# ---------------------------------------------------------------- itself (chapter 15)


class Itself(Answers):
    """The example itself: the brain learns to copy what it looks at. Judged by ``squared_error``.

    The last layer gives as many numbers as one example has, in its shape. If the
    examples are all between 0 and 1 (pixels), the last layer squashes its numbers
    between 0 and 1 too.
    """

    words = "itself: a copy of what it looks at"
    copies_input = True
    judge = staticmethod(squared_error)
    fair_judges = (squared_error, yes_no_surprise)

    def __init__(self) -> None:
        #: The shape of one example: known the first time the brain thinks.
        self.shape: tuple[int, ...] | None = None
        self.neurons = 0
        self.then: Activation | None = None
        #: How the last layer makes the copy: pixel by pixel, from maps of the image's
        #: size (True), or all at once, from one line of numbers (False).
        self.per_pixel: bool | None = None
        self._decided = False

    def last_layer(self) -> Neurons:
        return Rebuild(self)

    def sees(self, example: tuple[int, ...]) -> None:
        if self.shape is None:
            self.shape = example
            self.neurons = _count(example)
        elif example != self.shape:
            raise WrongShapeError(
                f"this brain copies examples of shape {self.shape}, but got {example}.",
                try_this="copy examples of the same shape as the ones it learned from",
            )

    def prepare(self, answers: object) -> Numbers:
        found = _as_numbers(answers)
        if not self._decided:
            smallest, biggest = -((-found).max().item()), found.max().item()
            self.then = squash01 if smallest >= 0 and biggest <= 1 else None
            self._decided = True
        return found

    def read(self, outputs: Numbers) -> list[Any]:
        copies: list[Any] = outputs.tolist()
        return copies


def itself() -> Itself:
    """The brain answers the example itself: it learns to copy what it looks at.

    With a narrow middle (``bro.thinks_with(..., 16, ...)``), it can't copy every
    number: it has to find the few that matter. That's an *autoencoder*. With a
    ``sb.fuzzy_middle()``, it can even invent new examples: ``bro.dream()``.
    """
    return Itself()


#: Serious alias of :func:`itself`.
autoencoder = itself


class LessNoise(Itself):
    """A cleaner version of the example: the brain learns to take noise away (chapter 17).

    Before each think, every example gets a random amount of noise, from almost none
    to nothing but noise, out of ``steps`` levels. The layers see the noisy image,
    plus one more row of pixels, all equal to the noise level. They answer the clean
    image. Then ``bro.dream()`` starts from pure noise, and cleans it ``steps`` times.
    """

    words = "less noise: the clean version of what it looks at"

    def __init__(self, steps: int = 100) -> None:
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 2:
            raise WrongShapeError(
                f"less_noise() needs how many levels of noise, at least 2. got {steps!r}.",
                try_this="sb.less_noise(100)",
            )
        super().__init__()
        self.steps = steps
        #: How much noise each step adds: a little at first, more at the end.
        last = min(20 / steps, 0.9)  # 0.2 for 100 steps; never all of it
        self.added = [1e-4 + (last - 1e-4) * i / (steps - 1) for i in range(steps)]
        #: How much of the clean image is left after each step (``alpha bar``).
        self.left: list[float] = []
        kept = 1.0
        for added in self.added:
            kept *= 1 - added
            self.left.append(kept)

    def prepare(self, answers: object) -> Numbers:
        found = _as_numbers(answers)
        smallest, biggest = -((-found).max().item()), found.max().item()
        if smallest < 0 or biggest > 1:
            raise BadDataError(
                f"less_noise() cleans pictures with pixels between 0 and 1, but these go "
                f"from {smallest:g} to {biggest:g}.",
                try_this="divide the pixels by their biggest value first",
            )
        self.then = squash01
        self._decided = True
        return found

    def before_thinking(self, x: Numbers) -> Numbers:
        backend = get_backend()
        examples = x.shape[0]
        levels = [
            min(int(c * self.steps), self.steps - 1)
            for c in backend.to_python(backend.chance((examples,), "float32"))
        ]
        return self.noisy(x, levels)

    def noisy(self, x: Numbers, levels: list[int]) -> Numbers:
        """The examples with noise up to these levels (one per example), and the level row."""
        backend = get_backend()
        shape = (len(levels),) + (1,) * (len(x.shape) - 1)
        clean = backend.array([self.left[t] ** 0.5 for t in levels], "float32")
        noise = backend.array([(1 - self.left[t]) ** 0.5 for t in levels], "float32")
        mixed = (x.data * 2 - 1) * backend.reshape(clean, shape) + backend.random(
            tuple(x.shape), "float32"
        ) * backend.reshape(noise, shape)
        return self.with_levels(Numbers(mixed), levels)

    def with_levels(self, x: Numbers, levels: list[int]) -> Numbers:
        """``x``, with one more row of pixels that says each example's noise level."""
        backend = get_backend()
        row_shape = (x.shape[0], 1, *x.shape[2:])
        level = backend.array([t / self.steps for t in levels], "float32")
        shape = (len(levels),) + (1,) * (len(x.shape) - 1)
        row = backend.broadcast_to(backend.reshape(level, shape), row_shape)
        return Numbers(backend.join([x.data, row], 1))


def less_noise(steps: int = 100) -> LessNoise:
    """The brain answers a clean version of a noisy example: it learns to take noise away.

    Then ``bro.dream(8)`` invents 8 new examples, starting from pure noise and
    taking a bit of it away, ``steps`` times. That's a *diffusion model*.
    """
    return LessNoise(steps)


#: Serious alias of :func:`less_noise`.
diffusion = less_noise


class Drawing(Itself):
    """A picture of a given shape, from any numbers: what a forger answers (chapter 17)."""

    words = "a drawing"

    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.shape = shape
        self.neurons = _count(shape)
        self.then = squash01
        self.per_pixel = False
        self._decided = True

    def sees(self, example: tuple[int, ...]) -> None:
        """A forger looks at random ideas, not at pictures: their shape doesn't matter."""


class Rebuild(Neurons):
    """The last layer of a brain that copies itself: neurons, then the shape of an example.

    From maps of the example's size (after ``unshrink`` and ``pattern_finder``), it
    works pixel by pixel: a few neurons that turn each pixel's maps into its colors.
    From one line of numbers per example, it gives every number of the copy at once.
    """

    def __init__(self, itself: Itself) -> None:
        self._itself = itself
        self.count = 1
        self.then = None  # itself.then comes after the reshape
        self.weights: Numbers | None = None
        self.biases: Numbers | None = None
        if itself.shape is not None and itself.per_pixel is not None:
            self.count = _colors(itself.shape) if itself.per_pixel else _count(itself.shape)

    def think(self, x: Numbers) -> Numbers:
        shape = self._itself.shape
        if shape is None:
            raise WrongShapeError(
                "this brain doesn't know yet what its examples look like.",
                try_this="let it learn first: bro.be_wrong_less(data)",
            )
        examples = x.shape[0]
        if self._itself.per_pixel is None:
            self._itself.per_pixel = (
                len(shape) >= 2 and len(x.shape) in (3, 4) and (tuple(x.shape[1:3]) == shape[:2])
            )
            self.count = _colors(shape) if self._itself.per_pixel else _count(shape)
        if self._itself.per_pixel:
            maps = x.shape[3] if len(x.shape) == 4 else 1
            out = Neurons.think(self, x.reshape(-1, maps))
        else:
            out = Neurons.think(self, x.reshape(examples, -1))
        out = out.reshape(examples, *shape)
        then = self._itself.then
        return then(out) if then is not None else out

    def __repr__(self) -> str:
        shape = self._itself.shape
        return "copy(?)" if shape is None else "copy(" + " x ".join(map(str, shape)) + ")"


def _count(shape: tuple[int, ...]) -> int:
    total = 1
    for size in shape:
        total *= size
    return total


def _colors(shape: tuple[int, ...]) -> int:
    return shape[2] if len(shape) == 3 else 1


def _last_word(outputs: Numbers) -> Numbers:
    """(examples, words, choices) -> (examples, choices): the scores after the last word."""
    if len(outputs.shape) == 2:
        return outputs
    return outputs[:, -1]


def in_brain_words(answers: object, dataset: Dataset | None) -> object:
    """A dataset's choices are numbers in its own order: give them as names when possible."""
    if dataset is not None and isinstance(dataset.choices, list) and isinstance(answers, Numbers):
        names = dataset.choices
        return [names[int(i)] for i in answers.tolist()]
    return answers


# ---------------------------------------------------------------- helpers


def _count_and_names(name: str, choices: Sequence[int | str]) -> tuple[int, list[str] | None]:
    """``(3,)`` gives 3 choices without names; ``("cat", "dog")`` gives 2 named choices."""
    if len(choices) == 1 and isinstance(choices[0], int) and not isinstance(choices[0], bool):
        count, names = choices[0], None
    elif choices and all(isinstance(choice, str) for choice in choices):
        count, names = len(choices), [str(choice) for choice in choices]
        if len(set(names)) != count:
            raise BadDataError(
                f"{name}() got the same name twice: {names}.",
                try_this="give each choice its own name",
            )
    else:
        raise WrongThingError(
            f"{name}() needs how many choices there are, or their names. got {tuple(choices)!r}.",
            try_this=f'sb.{name}(10), or sb.{name}("cat", "dog", "bird")',
        )
    if count < 2:
        raise BadDataError(
            f"{name}() needs at least 2 choices, got {count}. one choice isn't a choice.",
            try_this="sb.yes_or_no(), for a question with two answers",
        )
    return count, names


def _choice_words(start: str, count: int, names: list[str] | None) -> str:
    if names is None:
        return f"{start} {count} choices"
    return f"{start}: " + ", ".join(names)


def _as_numbers(data: object) -> Numbers:
    return data if isinstance(data, Numbers) else Numbers(data)


def _as_list(data: object) -> list[Any]:
    if isinstance(data, str):
        return [data]
    if isinstance(data, Numbers):
        result: list[Any] = data.tolist()
        return result
    items: list[Any] = list(data)  # type: ignore[call-overload]
    return items


def _has_text(data: object) -> bool:
    """True if ``data`` is a name, or a list that holds names."""
    if isinstance(data, str):
        return True
    if isinstance(data, (list, tuple, set)):
        return any(_has_text(item) for item in data)
    return False


def _index_of(name: object, names: list[str]) -> int:
    if name in names:
        return names.index(str(name))
    close = difflib.get_close_matches(str(name), names, n=1)
    raise BadDataError(
        f'"{name}" is not one of the choices.' + (f' did you mean "{close[0]}"?' if close else ""),
        try_this="the choices are: " + ", ".join(names),
    )


def _check_between_0_and_1(found: Numbers, problem: str) -> None:
    smallest, biggest = -((-found).max().item()), found.max().item()
    if smallest < 0 or biggest > 1:
        raise BadDataError(
            f"{problem}, but they go from {smallest:g} to {biggest:g}.",
            try_this="sb.a_number(), if the brain should answer any number",
        )


# ---------------------------------------------------------------- guessing from the data


def answers_from_data(answers: object) -> Answers:
    """What a brain should answer, guessed from the right answers themselves.

    - names (``"cat"``, ``"dog"``...): one of these names, in alphabetical order;
    - lists of names (``["cat", "dog"]``, ``[]``...): some of these names;
    - only 0 and 1 (or ``True`` / ``False``): yes or no;
    - rows of 0 and 1: some of these choices;
    - other numbers: a number (or one per column).

    Whole numbers 0, 1, 2... could be choices *or* amounts: the brain refuses to guess.
    """
    if _has_text(answers):
        rows = _as_list(answers)
        if any(isinstance(row, (list, tuple, set)) for row in rows):
            names = sorted({str(name) for row in rows for name in _as_list(row)})
            return some_of(*names)
        return one_of(*sorted({str(name) for name in rows}))

    found = _as_numbers(answers)
    columns = found.shape[1] if len(found.shape) == 2 else 1
    values = set(found.reshape(-1).tolist())
    if values <= {0.0, 1.0}:
        return yes_or_no() if columns == 1 else some_of(columns)
    whole = all(value == int(value) for value in values)
    if columns == 1 and whole and values == set(range(int(max(values)) + 1)):
        biggest = int(max(values))
        raise NoAnswerError(
            f"the answers are the whole numbers 0 to {biggest}: choices, or amounts? "
            "the brain won't guess.",
            try_this=f"bro.answers(sb.one_of({biggest + 1})) for choices, "
            "or bro.answers(sb.a_number()) for amounts",
        )
    return a_number(columns)
