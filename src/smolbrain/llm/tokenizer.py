"""``make_chopper``: cut text into pieces, and glue the pieces back together.

A brain reads numbers. In chapter 10, each *word* got a number. That's crude:
"dog" and "dogs" are two unrelated words, and a word never seen before is
just ``"?"``. Language models cut text differently, into **pieces** (*tokens*).

The simplest pieces are the letters: every character is a piece. Nothing is
ever unknown, but the text gets long: "To be, or not to be" is 18 pieces.

Better: start from the letters, then glue together, again and again, the two
pieces that are most often side by side in the text. "t" + "h" becomes "th",
then "th" + "e" becomes "the", then " " + "the" becomes " the"... Each glue is
a new piece. Stop at the number of pieces you want. Common words end up as one
piece, rare words as a few, and any text can still be cut (into letters, at
worst). Its serious name is *byte-pair encoding* (BPE), the way GPT cuts text.

Pieces never cross from one word to the next: the text is first split into
words (with the space before them), numbers and punctuation, and pieces are
glued only inside them.

Dictionary, section 10.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise

from smolbrain.data import Text
from smolbrain.errors import BadDataError, WrongThingError

__all__ = ["Chopper", "Tokenizer", "make_chopper", "train_tokenizer"]

#: The piece for a character the chopper has never seen (number 0).
UNKNOWN_PIECE = "\N{REPLACEMENT CHARACTER}"

#: How text is split before gluing: a word with the space before it, a number,
#: punctuation, or spaces. Pieces are only glued inside one of these.
CHUNKS = re.compile(r" ?[^\W\d_]+| ?\d+| ?_+| ?[^\s\w]+|\s+(?!\S)|\s+")


class Chopper:
    """Cuts text into pieces, and back. Make one with ``sb.make_chopper(text)``."""

    def __init__(self, pieces: Sequence[str], glued: Sequence[tuple[int, int]] = ()) -> None:
        #: Every piece, in order: piece number 5 is ``pieces[5]``.
        self.pieces: list[str] = list(pieces)
        #: The pairs glued together, in the order they were glued: piece numbers.
        self.glued: list[tuple[int, int]] = [(int(a), int(b)) for a, b in glued]
        self._number = {piece: number for number, piece in enumerate(self.pieces)}
        letters = len(self.pieces) - len(self.glued)
        #: Each glued pair, with its rank (glued first, used first) and its new piece.
        self._rank = {pair: (rank, letters + rank) for rank, pair in enumerate(self.glued)}
        self._seen: dict[str, list[int]] = {}

    def chop(self, text: str | Text) -> list[str]:
        """The pieces of ``text``: ``chop("the dogs")`` might give ``["the", " dog", "s"]``."""
        return [self.pieces[number] for number in self.numbers(text)]

    def numbers(self, text: str | Text) -> list[int]:
        """The numbers of the pieces of ``text``: what the brain reads."""
        text = _check_text(text, "chop")
        if not self.glued:
            return [self._number.get(letter, 0) for letter in text]
        found: list[int] = []
        for chunk in CHUNKS.findall(text):
            if chunk not in self._seen:
                self._seen[chunk] = self._glue([self._number.get(c, 0) for c in chunk])
            found.extend(self._seen[chunk])
        return found

    def unchop(self, pieces: Sequence[str] | Sequence[int]) -> str:
        """Glue pieces back into text. Pieces can be given as text or as numbers."""
        return "".join(
            piece if isinstance(piece, str) else self._piece(int(piece)) for piece in pieces
        )

    def count_pieces(self, text: str | Text) -> int:
        """How many pieces ``text`` is cut into."""
        return len(self.numbers(text))

    #: Serious aliases.
    tokenize = chop
    encode = numbers
    detokenize = decode = unchop
    count_tokens = count_pieces

    def __len__(self) -> int:
        return len(self.pieces)

    def __repr__(self) -> str:
        how = f"{len(self.glued):,} glued" if self.glued else "letters only"
        return f"chopper({len(self.pieces):,} pieces, {how})"

    def _piece(self, number: int) -> str:
        return self.pieces[number] if 0 <= number < len(self.pieces) else UNKNOWN_PIECE

    def _glue(self, chunk: list[int]) -> list[int]:
        """Glue the pairs of one chunk, the earliest glued first, until none is left."""
        while len(chunk) > 1:
            ranked = [self._rank[pair] for pair in pairwise(chunk) if pair in self._rank]
            if not ranked:
                break
            rank, new = min(ranked)
            pair = self.glued[rank]
            glued: list[int] = []
            i = 0
            while i < len(chunk):
                if i + 1 < len(chunk) and (chunk[i], chunk[i + 1]) == pair:
                    glued.append(new)
                    i += 2
                else:
                    glued.append(chunk[i])
                    i += 1
            chunk = glued
        return chunk


#: Serious alias of :class:`Chopper`.
Tokenizer = Chopper


def make_chopper(text: object, pieces: int | None = None) -> Chopper:
    """A chopper made from ``text``: its letters, and maybe pieces glued from them.

    - ``pieces=None``: one piece per letter (character) found in the text;
    - ``pieces=500``: the letters, then the most common pairs glued together
      until there are 500 pieces (fewer, if nothing is left worth gluing).

    ``text`` is a text from ``sb.from_text()`` or ``sb.datasets.shakespeare()``,
    or a plain string.
    """
    found = _as_string(text)
    letters = [UNKNOWN_PIECE, *sorted(set(found) - {UNKNOWN_PIECE})]
    if pieces is not None:
        _check_pieces(pieces)
    if pieces is None or pieces <= len(letters):
        return Chopper(letters)
    return _learn_glue(found, letters, pieces)


#: Serious alias of :func:`make_chopper`.
train_tokenizer = make_chopper


def _learn_glue(text: str, letters: list[str], wanted: int) -> Chopper:
    """Byte-pair encoding: glue the most common pair, again and again.

    Each different chunk of the text is kept once, with how often it appears.
    Gluing a pair only changes the chunks that hold it, so only their pairs
    are counted again.
    """
    number = {letter: i for i, letter in enumerate(letters)}
    counted = Counter(CHUNKS.findall(text))
    chunks = [[number[c] for c in chunk] for chunk in counted]
    times = list(counted.values())
    pairs: Counter[tuple[int, int]] = Counter()
    where: dict[tuple[int, int], set[int]] = {}
    for i, chunk in enumerate(chunks):
        for pair in pairwise(chunk):
            pairs[pair] += times[i]
            where.setdefault(pair, set()).add(i)

    pieces, glued = list(letters), []
    while len(pieces) < wanted and pairs:
        best, count = max(pairs.items(), key=lambda item: (item[1], item[0]))
        if count < 2:
            break  # gluing a pair seen once teaches nothing
        new = len(pieces)
        pieces.append(pieces[best[0]] + pieces[best[1]])
        glued.append(best)
        for i in where.pop(best, set()):
            chunk = chunks[i]
            for pair in pairwise(chunk):
                pairs[pair] -= times[i]
            chunk = _glue_pair(chunk, best, new)
            chunks[i] = chunk
            for pair in pairwise(chunk):
                pairs[pair] += times[i]
                where.setdefault(pair, set()).add(i)
        for pair in [pair for pair, left in pairs.items() if left <= 0]:
            del pairs[pair]
    return Chopper(pieces, glued)


def _glue_pair(chunk: list[int], pair: tuple[int, int], new: int) -> list[int]:
    glued: list[int] = []
    i = 0
    while i < len(chunk):
        if i + 1 < len(chunk) and chunk[i] == pair[0] and chunk[i + 1] == pair[1]:
            glued.append(new)
            i += 2
        else:
            glued.append(chunk[i])
            i += 1
    return glued


def _as_string(text: object) -> str:
    if isinstance(text, Text):
        return text.text
    if isinstance(text, str) and text:
        return text
    raise WrongThingError(
        f"make_chopper() needs some text to learn from, got {_said(text)}.",
        try_this="sb.make_chopper(sb.datasets.shakespeare()), or a text from sb.from_text(file)",
    )


def _check_text(text: object, method: str) -> str:
    if isinstance(text, Text):
        return text.text
    if not isinstance(text, str):
        raise WrongThingError(
            f"{method}() cuts text, got {type(text).__name__}.",
            try_this=f'chopper.{method}("To be, or not to be")',
        )
    return text


def _check_pieces(pieces: object) -> None:
    if not isinstance(pieces, int) or isinstance(pieces, bool) or pieces < 2:
        raise BadDataError(
            f"pieces= is how many pieces the chopper knows, at least 2. got {pieces!r}.",
            try_this="pieces=500, or leave it out for one piece per letter",
        )


def _said(thing: object) -> str:
    return "an empty text" if thing == "" else type(thing).__name__
