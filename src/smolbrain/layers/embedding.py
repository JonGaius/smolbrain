"""``word_to_numbers``: each word becomes a list of numbers, learned.

A sentence arrives as word numbers: ``[14, 3, 11, 14, 5]``. Those numbers are
just places in the vocabulary: word 14 is not "bigger" than word 3. So the first
layer gives each word its own list of ``size`` numbers, picked from a table with
one row per word. "cat" is row 3, "dog" row 5.

The rows start random, and they learn like any weight. Words used the same way
end up with close rows: the brain makes its own sense of the words.

Its serious name is an *embedding* (``Embedding``). And ``mash`` mixes the words
of a sentence into one list of numbers, by averaging them.

Dictionary, section 3.
"""

from __future__ import annotations

import math

from smolbrain.backend import get_backend
from smolbrain.core import Numbers, random
from smolbrain.errors import BadDataError, WrongShapeError
from smolbrain.layers.base import Layer

__all__ = [
    "Embedding",
    "GlobalAveragePooling1D",
    "Mash",
    "WordToNumbers",
    "as_words",
    "mash",
    "word_to_numbers",
]


class WordToNumbers(Layer):
    """A table with one row of ``size`` numbers per word. Make one with ``sb.word_to_numbers()``."""

    def __init__(self, size: int, *, words: int | None = None) -> None:
        _check_whole("word_to_numbers", size=size)
        self.size = size
        #: The table: one row per word of the vocabulary. Shape (words, size).
        self.weights: Numbers | None = None
        if words is not None:
            _check_whole("word_to_numbers", words=words)
            self._build(words)

    def _build(self, words: int) -> None:
        # Small random numbers, so that no word starts out louder than the others.
        self.weights = Numbers(random(words, self.size).data / math.sqrt(self.size), blame_me=True)

    @property
    def words(self) -> int | None:
        """How many words it knows: known once built."""
        return None if self.weights is None else self.weights.shape[0]

    def get_to_know(self, inputs: Numbers) -> None:
        """Before learning: one row per word, for every word number in the data."""
        if self.weights is None:
            biggest = get_backend().max(inputs.data, None, False)
            self._build(int(get_backend().to_python(biggest)) + 1)

    def think(self, x: Numbers) -> Numbers:
        if len(x.shape) != 2:
            raise WrongShapeError(
                f"word_to_numbers() expects sentences of word numbers: shape (examples, words). "
                f"got shape {x.shape}.",
                try_this="put word_to_numbers first, on data made by sb.from_sentences()",
            )
        if self.weights is None:
            self.get_to_know(x)
        assert self.weights is not None
        values = x.data
        backend = get_backend()
        biggest = int(backend.to_python(backend.max(values, None, False)))
        smallest = -int(backend.to_python(backend.max(-values, None, False)))
        if smallest < 0 or biggest >= self.weights.shape[0]:
            raise BadDataError(
                f"word_to_numbers knows {self.weights.shape[0]} words (0 to "
                f"{self.weights.shape[0] - 1}), but got word number "
                f"{biggest if biggest >= self.weights.shape[0] else smallest}.",
                try_this="use the same vocabulary as when it learned: "
                "words it doesn't know should be 1, the unknown word",
            )
        # Each word number picks its row of the table.
        return self.weights[x]

    def __repr__(self) -> str:
        words = f", words={self.words}" if self.words is not None else ""
        return f"word_to_numbers({self.size}{words})"


def word_to_numbers(size: int, *, words: int | None = None) -> WordToNumbers:
    """A layer that turns each word number into ``size`` numbers, learned.

    Put it first in a brain that reads sentences. ``words``, how many words there
    are, is found in the data if you leave it out.
    """
    return WordToNumbers(size, words=words)


#: Serious alias of :class:`WordToNumbers` (as in PyTorch and Keras).
Embedding = WordToNumbers


class Mash(Layer):
    """The average of the words of each sentence. Make one with ``sb.mash()``."""

    def think(self, x: Numbers) -> Numbers:
        return as_words(x, "mash").mean(axis=1)

    def __repr__(self) -> str:
        return "mash()"


def mash() -> Mash:
    """A layer that mashes all the words of a sentence into one list of numbers.

    It averages them: the order of the words is lost. "the cat saw the dog" and
    "the dog saw the cat" give exactly the same numbers. Use it after the layers
    that care about the order, to get one list of numbers for the neurons.
    """
    return Mash()


#: Serious alias of :class:`Mash` (as in Keras).
GlobalAveragePooling1D = Mash


def as_words(x: Numbers, layer: str) -> Numbers:
    """``x`` as sentences of words: (examples, words, numbers per word)."""
    if len(x.shape) != 3:
        raise WrongShapeError(
            f"{layer}() expects sentences: shape (examples, words, numbers per word). "
            f"got shape {x.shape}.",
            try_this="put sb.word_to_numbers(16) first, to turn each word into numbers",
        )
    return x


def _check_whole(layer: str, **sizes: int) -> None:
    for name, size in sizes.items():
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise WrongShapeError(
                f"{layer}() needs {name} to be a whole number of at least 1. got {size!r}.",
                try_this=f"{layer}(16)",
            )
