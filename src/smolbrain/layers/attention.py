"""``pay_attention``: each word looks at the other words, and takes what it needs.

Reading word by word (``remembers_order``) has two problems: it's slow (one word
after the other), and the start of a long sentence fades. Attention does it
differently. Every word looks at **every** word, directly, in one go.

For each word, three lists of numbers are made, with three tables of weights:

- a **question** (*query*): what this word is looking for;
- a **label** (*key*): what this word can tell the others;
- a **content** (*value*): what it gives to those who pick it.

Then each word compares its question with every label (a ``@``, as always: a big
number means "that's what I'm looking for"). ``into_percentages`` turns the
scores into shares that add up to 100%. And the word gets the contents of all
the words, each one weighted by its share. "saw" can ask "who is before me?" and
get mostly "cat".

With ``heads=4``, it does this 4 times side by side, each with its own questions,
on a quarter of the numbers: 4 different things to look for at once.

A brain that writes, word after word (chapter 11), must not peek at the words
that come after: they aren't written yet. With ``only_looks_back=True``, each
word only looks at itself and the words before it (*causal* attention).

Attention looks at words, not at places: "the cat saw the dog" and "the dog saw
the cat" are the same words. ``position_tag`` adds the place to each word first.

Its serious name is *multi-head self-attention* (Vaswani et al., 2017, "Attention
is all you need"), the heart of a transformer.

Dictionary, section 3.
"""

from __future__ import annotations

import math

from smolbrain.backend import Array, get_backend
from smolbrain.core import Numbers, random, zeros
from smolbrain.errors import WrongShapeError
from smolbrain.layers.activations import into_percentages
from smolbrain.layers.base import Layer, is_learning
from smolbrain.layers.embedding import _check_whole, as_words

__all__ = [
    "MultiHeadAttention",
    "PayAttention",
    "PositionTag",
    "PositionalEmbedding",
    "pay_attention",
    "position_tag",
]


class PayAttention(Layer):
    """Each word looks at every word. Make one with ``sb.pay_attention()``."""

    def __init__(self, heads: int = 1, *, only_looks_back: bool = False) -> None:
        _check_whole("pay_attention", heads=heads)
        self.heads = heads
        #: True: each word only looks at itself and the words before it.
        self.only_looks_back = only_looks_back
        #: The questions, labels and contents tables: each (size, size).
        self.questions: Numbers | None = None
        self.labels: Numbers | None = None
        self.contents: Numbers | None = None
        #: Mixes what the heads found back into one list per word: (size, size).
        self.mix: Numbers | None = None
        self.biases: Numbers | None = None
        #: Who looked at whom, the last time it answered (not while learning):
        #: shape (examples, heads, words, words). Row i: the shares word i gave.
        self.last_looks: Array | None = None

    def _build(self, size: int) -> None:
        if size % self.heads:
            raise WrongShapeError(
                f"pay_attention(heads={self.heads}) splits the {size} numbers of each word "
                f"between its heads: {size} must be a multiple of {self.heads}.",
                try_this=f"heads=1, 2 or 4, or words of {self.heads * 8} numbers",
            )
        scale = 1 / math.sqrt(size)
        for name in ("questions", "labels", "contents", "mix"):
            setattr(self, name, Numbers(random(size, size).data * scale, blame_me=True))
        self.biases = zeros(size, blame_me=True)

    @property
    def size(self) -> int | None:
        """How many numbers each word has: known once built."""
        return None if self.questions is None else self.questions.shape[0]

    def think(self, x: Numbers) -> Numbers:
        x = as_words(x, "pay_attention")
        examples, words, size = x.shape
        if self.questions is None:
            self._build(size)
        elif size != self.size:
            raise WrongShapeError(
                f"this pay_attention was built for words of {self.size} numbers, but got {size}.",
                try_this="check the layer before this one",
            )
        assert self.questions is not None
        assert self.labels is not None
        assert self.contents is not None
        assert self.mix is not None
        assert self.biases is not None
        heads, each = self.heads, size // self.heads

        def per_head(table: Numbers) -> Numbers:
            # (examples, words, size) -> (examples, heads, words, each)
            made = x @ table
            return made.reshape(examples, words, heads, each).transpose(0, 2, 1, 3)

        questions = per_head(self.questions)
        labels = per_head(self.labels)
        contents = per_head(self.contents)
        # Every question against every label: (examples, heads, words, words).
        # Divided by sqrt(each), so that longer lists don't give bigger scores.
        scores = questions @ labels.transpose(0, 1, 3, 2) / math.sqrt(each)
        if self.only_looks_back:
            scores = scores + _the_future(words, scores.dtype)
        looks = into_percentages(scores, axis=-1)
        if not is_learning():
            self.last_looks = looks.data
        found = looks @ contents  # each word: the contents, weighted by its shares
        joined = found.transpose(0, 2, 1, 3).reshape(examples, words, size)
        return joined @ self.mix + self.biases

    def __repr__(self) -> str:
        size = f", size={self.size}" if self.size is not None else ""
        back = ", only_looks_back=True" if self.only_looks_back else ""
        return f"pay_attention(heads={self.heads}{back}{size})"


def pay_attention(heads: int = 1, *, only_looks_back: bool = False) -> PayAttention:
    """A layer where each word looks at every word, and takes what it needs.

    ``heads``: how many different things to look for at once. The numbers of each
    word are split between them, so it must divide them (16 numbers: 1, 2, 4...).

    ``only_looks_back=True``: each word only looks at itself and the words before
    it, never after. For brains that write (chapter 11).
    """
    return PayAttention(heads, only_looks_back=only_looks_back)


#: Added to the score of every word that comes later: so low that its share is 0.
NEVER = -1e9


def _the_future(words: int, dtype: str) -> Numbers:
    """(words, words): 0 where word i may look at word j (j <= i), NEVER after."""
    backend = get_backend()
    place = backend.arange(words, "int64")
    later = backend.reshape(place, (1, words)) > backend.reshape(place, (words, 1))
    return Numbers(backend.array(later, dtype) * NEVER, dtype=dtype)


#: Serious alias of :class:`PayAttention` (as in Keras; PyTorch's has more knobs).
MultiHeadAttention = PayAttention


class PositionTag(Layer):
    """Adds to each word a list of numbers for its place. Make one with ``sb.position_tag()``."""

    def __init__(self) -> None:
        #: One row of numbers per place: (places, numbers per word). Learned.
        self.weights: Numbers | None = None

    def think(self, x: Numbers) -> Numbers:
        x = as_words(x, "position_tag")
        _, words, size = x.shape
        if self.weights is None:
            self.weights = Numbers(random(words, size).data / math.sqrt(size), blame_me=True)
        places, known = self.weights.shape
        if size != known or words > places:
            raise WrongShapeError(
                f"this position_tag knows {places} places of {known} numbers, "
                f"but got {words} words of {size} numbers.",
                try_this="sentences of the same length as when it learned",
            )
        return x + (self.weights if words == places else self.weights[:words])

    def __repr__(self) -> str:
        places = f"places={self.weights.shape[0]}" if self.weights is not None else ""
        return f"position_tag({places})"


def position_tag() -> PositionTag:
    """A layer that tells each word where it is: first, second, third...

    Each place gets its own list of numbers, learned, added to the word's numbers.
    Put it right after ``sb.word_to_numbers()``, before attention.
    """
    return PositionTag()


#: Serious alias of :class:`PositionTag` (a learned positional embedding).
PositionalEmbedding = PositionTag
