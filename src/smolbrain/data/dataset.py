"""``Dataset``: examples and their right answers, kept together.

Until now, inputs and answers were two separate lists. That works, until you
shuffle one and forget the other, or split them in different places. A dataset
keeps them side by side, with what they mean: the names of the columns, and
what the answers are (choices, or numbers).

Dictionary, section 4.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, overload

from smolbrain.backend import get_backend
from smolbrain.core import Numbers
from smolbrain.errors import BadDataError, NoDataError, WrongShapeError

if TYPE_CHECKING:
    from smolbrain.data.text import Text

__all__ = ["Dataset", "from_lists", "shuffle", "split"]


class Dataset:
    """Examples (``inputs``) and their right answers (``answers``), one per example.

    - ``columns``: the names of the input columns, if they have names.
    - ``choices``: if the answers are choices, their names (or how many there are).
      The answers are then choice numbers: 0 for the first choice, 1 for the second...
    - ``answers_are_numbers``: True if the answers are amounts, not choices.
    - ``vocabulary``: for sentences, every word, in order: word number 3 is
      ``vocabulary[3]`` (chapter 10).
    """

    def __init__(
        self,
        inputs: Numbers,
        answers: Numbers,
        *,
        name: str = "data",
        columns: Sequence[str] | None = None,
        answer_name: str | None = None,
        choices: Sequence[str] | int | None = None,
        answers_are_numbers: bool = False,
        vocabulary: Sequence[str] | None = None,
    ) -> None:
        if len(inputs.shape) == 0 or len(answers.shape) == 0 or inputs.shape[0] != answers.shape[0]:
            raise WrongShapeError(
                f"a dataset needs one answer per example: got {_count(inputs)} examples "
                f"and {_count(answers)} answers.",
                try_this="check that inputs and answers come from the same rows",
            )
        self.inputs = inputs
        self.answers = answers
        self.name = name
        self.columns = list(columns) if columns is not None else None
        self.answer_name = answer_name
        self.choices: list[str] | int | None = (
            choices if choices is None or isinstance(choices, int) else list(choices)
        )
        self.answers_are_numbers = answers_are_numbers
        self.vocabulary = list(vocabulary) if vocabulary is not None else None

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def pick(self, rows: Sequence[int] | Any) -> Dataset:
        """A new dataset with only the examples at these positions."""
        backend = get_backend()
        order = rows if not isinstance(rows, (list, tuple)) else backend.array(rows, "int64")
        return Dataset(
            Numbers(backend.take(self.inputs.data, order), dtype=self.inputs.dtype),
            Numbers(backend.take(self.answers.data, order), dtype=self.answers.dtype),
            name=self.name,
            columns=self.columns,
            answer_name=self.answer_name,
            choices=self.choices,
            answers_are_numbers=self.answers_are_numbers,
            vocabulary=self.vocabulary,
        )

    def example(self, position: int) -> Numbers:
        """One example's inputs, ready for ``bro.guess()``. ``data.example(0)`` is the first."""
        if not -len(self) <= position < len(self):
            raise NoDataError(
                f"there is no example {position}: {self.name} has {len(self):,} examples, "
                f"from 0 to {len(self) - 1:,}.",
                try_this="count from 0: data.example(0) is the first, data.example(-1) the last",
            )
        backend = get_backend()
        row = backend.take(self.inputs.data, backend.array([position], "int64"))
        return Numbers(row, dtype=self.inputs.dtype).reshape(*self.inputs.shape[1:])

    @property
    def example_words(self) -> str:
        """What one example looks like, in words: "4 columns", "28 x 28 images"."""
        shape = self.inputs.shape[1:]
        if self.vocabulary is not None and len(shape) == 1:
            return f"sentences of {shape[0]} words"
        if len(shape) == 1:
            return f"{shape[0]} column{'s' * (shape[0] != 1)}"
        if len(shape) in (2, 3):
            colors = f" in {shape[2]} colors" if len(shape) == 3 else ""
            return f"{shape[0]} x {shape[1]} images{colors}"
        return "examples of shape " + str(shape)

    @property
    def answer_words(self) -> str:
        """What the answers are, in words: "one of 10 choices", "a number"."""
        if isinstance(self.choices, int):
            return f"one of {self.choices} choices"
        if self.choices is not None:
            return "one of: " + ", ".join(self.choices)
        if self.answers_are_numbers:
            return "a number"
        return "answers"

    def right_answers(self) -> list[Any]:
        """The right answers, in the same words as ``bro.guess()``: names, choices, or numbers.

        So you can compare: ``zip(bro.guess(data), data.right_answers())``.
        """
        values: list[Any] = self.answers.tolist()
        if isinstance(self.choices, list):
            return [self.choices[int(value)] for value in values]
        if isinstance(self.choices, int):
            return [int(value) for value in values]
        return values

    def answer_text(self, value: Any) -> str:
        """One answer, as it should be read: a choice's name, or a number."""
        if isinstance(self.choices, list):
            return self.choices[int(value)]
        if isinstance(value, float) and value == int(value) and self.choices is not None:
            return str(int(value))
        if isinstance(value, float):
            return f"{value:g}"
        return str(value)

    def __repr__(self) -> str:
        return (
            f'Dataset("{self.name}": {len(self):,} examples of {self.example_words}, '
            f"answers {self.answer_words})"
        )


def from_lists(inputs: object, answers: object, *, name: str = "data") -> Dataset:
    """A dataset from data you already have: lists, or ``Numbers``.

    If the answers are names (``"cat"``, ``"dog"``...), they become choices, in
    alphabetical order.
    """
    found = inputs if isinstance(inputs, Numbers) else Numbers(inputs)
    if isinstance(answers, Numbers):
        return Dataset(found, answers, name=name)
    answer_list = list(answers)  # type: ignore[call-overload]
    if answer_list and all(isinstance(answer, str) for answer in answer_list):
        choices = sorted(set(answer_list))
        numbers = Numbers([choices.index(answer) for answer in answer_list])
        return Dataset(found, numbers, name=name, choices=choices)
    return Dataset(found, Numbers(answer_list), name=name)


def shuffle(data: Dataset) -> Dataset:
    """The same examples, in a random order (with ``sb.same_luck``, always the same order)."""
    return data.pick(get_backend().shuffled_order(len(data)))


@overload
def split(data: Dataset, *, keep_for_later: float = 0.2) -> tuple[Dataset, Dataset]: ...
@overload
def split(data: Text, *, keep_for_later: float = 0.2) -> tuple[Text, Text]: ...


def split(
    data: Dataset | Text, *, keep_for_later: float = 0.2
) -> tuple[Dataset, Dataset] | tuple[Text, Text]:
    """Shuffle, then put a share of the examples aside, to test the brain later.

    ``keep_for_later=0.2`` keeps 20% for later. Returns ``(learning, later)``.

    Why? A brain can learn its examples by heart. The only honest way to know if
    it really learned is to test it on examples it has never seen.

    A text (``sb.from_text``) isn't shuffled: its end is kept for later.
    """
    if not 0 < keep_for_later < 1:
        raise BadDataError(
            f"keep_for_later is the share to put aside, between 0 and 1. got {keep_for_later}.",
            try_this="keep_for_later=0.2 keeps 20% of the examples for later",
        )
    from smolbrain.data.text import Text, split_text

    if isinstance(data, Text):
        return split_text(data, keep_for_later)
    later = round(len(data) * keep_for_later)
    if later == 0 or later == len(data):
        raise NoDataError(
            f"{len(data)} examples are too few to split with keep_for_later={keep_for_later}: "
            f"one of the two parts would be empty.",
            try_this="use more examples, or a different keep_for_later",
        )
    order = get_backend().to_python(get_backend().shuffled_order(len(data)))
    return data.pick(order[later:]), data.pick(order[:later])


def _count(numbers: Numbers) -> int:
    return numbers.shape[0] if numbers.shape else 0
