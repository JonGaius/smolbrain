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
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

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
    "remembering",
]


class PayAttention(Layer):
    """Each word looks at every word. Make one with ``sb.pay_attention()``."""

    def __init__(
        self,
        heads: int = 1,
        *,
        only_looks_back: bool = False,
        share_labels: int | None = None,
        spins: bool = False,
        spin_speed: float = 10_000.0,
        biases: bool = True,
    ) -> None:
        _check_whole("pay_attention", heads=heads)
        if share_labels is not None:
            _check_whole("pay_attention", share_labels=share_labels)
            if heads % share_labels:
                raise WrongShapeError(
                    f"pay_attention(heads={heads}, share_labels={share_labels}): the {heads} "
                    f"heads share {share_labels} sets of labels, so {share_labels} must divide "
                    f"{heads}.",
                    try_this=f"share_labels=1, or a number that divides {heads}",
                )
        self.heads = heads
        #: True: each word only looks at itself and the words before it.
        self.only_looks_back = only_looks_back
        #: How many sets of labels and contents the heads share (``None``: one per head).
        self.share_labels = share_labels
        #: True: the place of each word turns its questions and labels (rotary positions).
        self.spins = spins
        #: How slowly the slowest pairs of numbers turn, from place to place.
        self.spin_speed = spin_speed
        self.with_biases = biases
        #: The questions table: (size, size).
        self.questions: Numbers | None = None
        #: The labels and contents tables: (size, size), or smaller when heads share them.
        self.labels: Numbers | None = None
        self.contents: Numbers | None = None
        #: Mixes what the heads found back into one list per word: (size, size).
        self.mix: Numbers | None = None
        self.biases: Numbers | None = None
        #: Who looked at whom, the last time it answered (not while learning):
        #: shape (examples, heads, words, words). Row i: the shares word i gave.
        self.last_looks: Array | None = None
        #: While writing: the labels and contents of the words already read.
        self._memory: tuple[Array, Array] | None = None
        self._remembers = False
        #: Small changes learned on top of the tables (chapter 12, LoRA).
        self.little_changes: dict[str, Layer] = {}

    @property
    def groups(self) -> int:
        """How many different sets of labels: ``share_labels``, or one per head."""
        return self.share_labels or self.heads

    def _build(self, size: int) -> None:
        if size % self.heads:
            raise WrongShapeError(
                f"pay_attention(heads={self.heads}) splits the {size} numbers of each word "
                f"between its heads: {size} must be a multiple of {self.heads}.",
                try_this=f"heads=1, 2 or 4, or words of {self.heads * 8} numbers",
            )
        scale = 1 / math.sqrt(size)
        shared = size // self.heads * self.groups
        for name, width in (
            ("questions", size),
            ("labels", shared),
            ("contents", shared),
            ("mix", size),
        ):
            setattr(self, name, Numbers(random(size, width).data * scale, blame_me=True))
        if self.with_biases:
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
        heads, groups, each = self.heads, self.groups, size // self.heads
        together = heads // groups  # heads sharing one set of labels

        def per_group(name: str, count: int) -> Numbers:
            # (examples, words, size) -> (examples, groups, count x words, each):
            # the heads that share labels are put one under the other.
            made = self.times_table(x, name)
            made = made.reshape(examples, words, groups, count, each).transpose(0, 2, 3, 1, 4)
            return made.reshape(examples, groups, count * words, each)

        start = 0 if self._memory is None else get_backend().shape(self._memory[0])[2]
        questions = per_group("questions", together)
        labels = per_group("labels", 1)
        contents = per_group("contents", 1)
        if self.spins:
            questions = _spin(questions, start, words, self.spin_speed, together)
            labels = _spin(labels, start, words, self.spin_speed, 1)
        if self._remembers:
            labels, contents = self._remember(labels, contents)
        seen = labels.shape[2]
        # Every question against every label: (examples, groups, together x words, seen).
        # Divided by sqrt(each), so that longer lists don't give bigger scores.
        scores = questions @ labels.transpose(0, 1, 3, 2) / math.sqrt(each)
        if self.only_looks_back:
            scores = scores + _the_future(words, seen, start, together, scores.dtype)
        looks = into_percentages(scores, axis=-1)
        if not is_learning():
            self.last_looks = get_backend().reshape(looks.data, (examples, heads, words, seen))
        found = looks @ contents  # each word: the contents, weighted by its shares
        joined = (
            found.reshape(examples, heads, words, each)
            .transpose(0, 2, 1, 3)
            .reshape(examples, words, size)
        )
        mixed = self.times_table(joined, "mix")
        return mixed if self.biases is None else mixed + self.biases

    def times_table(self, x: Numbers, name: str) -> Numbers:
        """``x @`` the table called ``name``, plus its little change if it learned one."""
        table = getattr(self, name)
        out: Numbers = x @ table
        change = self.little_changes.get(name)
        return out if change is None else out + change(x)

    def _remember(self, labels: Numbers, contents: Numbers) -> tuple[Numbers, Numbers]:
        """While writing: the labels and contents of every word read so far."""
        backend = get_backend()
        if self._memory is not None:
            old_labels, old_contents = self._memory
            labels = Numbers(backend.join([old_labels, labels.data], 2), dtype=labels.dtype)
            contents = Numbers(backend.join([old_contents, contents.data], 2), dtype=contents.dtype)
        self._memory = (labels.data, contents.data)
        return labels, contents

    def __repr__(self) -> str:
        size = f", size={self.size}" if self.size is not None else ""
        back = ", only_looks_back=True" if self.only_looks_back else ""
        share = f", share_labels={self.share_labels}" if self.share_labels else ""
        spins = ", spins=True" if self.spins else ""
        return f"pay_attention(heads={self.heads}{back}{share}{spins}{size})"


def pay_attention(
    heads: int = 1,
    *,
    only_looks_back: bool = False,
    share_labels: int | None = None,
    spins: bool = False,
    spin_speed: float = 10_000.0,
    biases: bool = True,
) -> PayAttention:
    """A layer where each word looks at every word, and takes what it needs.

    ``heads``: how many different things to look for at once. The numbers of each
    word are split between them, so it must divide them (16 numbers: 1, 2, 4...).

    ``only_looks_back=True``: each word only looks at itself and the words before
    it, never after. For brains that write (chapter 11).

    Chapter 12, what real language models add:

    - ``share_labels=3``: the heads share 3 sets of labels and contents, instead
      of one each (*grouped-query attention*). Less to remember while writing;
    - ``spins=True``: no ``position_tag`` needed. The place of each word turns its
      questions and labels by an angle, so the score of two words depends on how
      far apart they are (*rotary positions*, RoPE). ``spin_speed``: how slowly
      the slowest pairs turn;
    - ``biases=False``: no biases after the mix.
    """
    return PayAttention(
        heads,
        only_looks_back=only_looks_back,
        share_labels=share_labels,
        spins=spins,
        spin_speed=spin_speed,
        biases=biases,
    )


@contextmanager
def remembering(layers: list[PayAttention]) -> Iterator[None]:
    """While writing: each attention keeps the labels and contents of what it read.

    Then the next piece only needs to be read alone: its question meets the labels
    already kept, instead of reading the whole text again (*KV cache*). Only for
    attentions that ``spins``: with them, a word's place is known without the others.
    """
    for layer in layers:
        layer._remembers, layer._memory = True, None
    try:
        yield
    finally:
        for layer in layers:
            layer._remembers, layer._memory = False, None


#: Added to the score of every word that comes later: so low that its share is 0.
NEVER = -1e9


def _the_future(words: int, seen: int, start: int, together: int, dtype: str) -> Numbers:
    """(together x words, seen): 0 where a word may look (at itself and before), NEVER after.

    The words are at places ``start`` to ``start + words - 1``; the labels, at places
    0 to ``seen - 1``. Each group of heads puts its words one under the other.
    """
    backend = get_backend()
    place = backend.arange(words, "int64") + start
    later = backend.reshape(backend.arange(seen, "int64"), (1, seen)) > backend.reshape(
        place, (words, 1)
    )
    mask = backend.array(later, dtype) * NEVER
    if together > 1:
        mask = backend.join([mask] * together, 0)
    return Numbers(mask, dtype=dtype)


def _spin(x: Numbers, start: int, words: int, speed: float, together: int) -> Numbers:
    """Turn each pair of numbers by an angle: its place x its own turning speed.

    ``x`` is (examples, groups, together x words, each). Number i is paired with
    number i + each/2. Pair k turns by ``place / speed^(2k/each)`` (in radians): the
    first pairs turn fast, the last ones slowly. Turning a pair (a, b) by an angle t
    gives (a cos t - b sin t, b cos t + a sin t): written as ``x x cos + flipped(x) x sin``.
    """
    each = x.shape[-1]
    cos, sin = _angles(start, words, each, speed, together, x.dtype)
    return x * cos + x @ _swap_halves(each, x.dtype) * sin


@lru_cache(maxsize=32)
def _angles(
    start: int, words: int, each: int, speed: float, together: int, dtype: str
) -> tuple[Numbers, Numbers]:
    backend = get_backend()
    half = each // 2
    turns = [speed ** (-2 * k / each) for k in range(half)] * 2
    places = [float(start + w) for w in range(words)] * together
    angles = backend.reshape(backend.array(places, "float64"), (-1, 1)) * backend.array(
        turns, "float64"
    )
    return (
        Numbers(backend.as_kind(backend.cos(angles), dtype), dtype=dtype),
        Numbers(backend.as_kind(backend.sin(angles), dtype), dtype=dtype),
    )


@lru_cache(maxsize=8)
def _swap_halves(each: int, dtype: str) -> Numbers:
    """(each, each): ``x @`` it gives (-second half, first half)."""
    half = each // 2
    rows = [[0.0] * each for _ in range(each)]
    for k in range(half):
        rows[k + half][k] = -1.0
        rows[k][k + half] = 1.0
    return Numbers(rows, dtype=dtype)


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
