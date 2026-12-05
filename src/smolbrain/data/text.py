"""Text: ``from_sentences`` (chapter 10) and ``from_text`` (chapter 11).

``from_sentences``: sentences become numbers a brain can read.

A brain only reads numbers. So each word gets a number: its place in a list of
every word the data uses, the *vocabulary*. "the cat saw the dog" might become
``[14, 3, 11, 14, 5]``.

Every sentence of a dataset must have the same length, so short ones are padded
at the end with the empty word ``""`` (number 0). A word the vocabulary doesn't
know becomes ``"?"`` (number 1).

Words are what's between spaces: ``"dog."`` and ``"dog"`` are two different
words. That's crude, and chapter 11 does better (a *tokenizer*). For sentences you
write yourself, put spaces around punctuation: ``"the dog , who was tired"``.

``from_text``: a whole text, as it is, for a language model (chapter 11). It
isn't cut into examples yet: the brain that learns from it does that.

Dictionary, section 4.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from smolbrain.core import Numbers
from smolbrain.data.dataset import Dataset
from smolbrain.errors import BadDataError, TooMuchChoppingWarning, teach

__all__ = [
    "NOTHING",
    "UNKNOWN",
    "Text",
    "TextDataset",
    "TextVectorization",
    "from_sentences",
    "from_text",
    "to_numbers",
    "to_words",
]

#: The word used to pad short sentences (number 0).
NOTHING = ""
#: The word used for words the vocabulary doesn't know (number 1).
UNKNOWN = "?"


def from_sentences(
    sentences: Sequence[str],
    answers: Sequence[object],
    *,
    length: int | None = None,
    name: str = "sentences",
) -> Dataset:
    """A dataset of sentences, each word turned into its number in the vocabulary.

    - ``length``: how many words each example has. ``None``: the longest sentence.
      Shorter sentences are padded at the end; longer ones are cut (with a warning).
    - the answers can be names (``"happy"``, ``"sad"``), which become choices, or
      numbers.
    """
    texts = _texts(sentences)
    split_up = [text.split() for text in texts]
    longest = max((len(words) for words in split_up), default=0)
    if longest == 0:
        raise BadDataError(
            "these sentences have no words at all.",
            try_this='sentences with words separated by spaces: "the cat saw the dog"',
        )
    length = longest if length is None else _check_length(length)
    vocabulary = [NOTHING, UNKNOWN, *sorted({w for words in split_up for w in words} - {UNKNOWN})]
    inputs = to_numbers(texts, vocabulary, length, stacklevel=3)

    from smolbrain.data.dataset import from_lists

    found = from_lists(inputs, list(answers), name=name)
    return Dataset(
        found.inputs,
        found.answers,
        name=name,
        choices=found.choices,
        answers_are_numbers=found.choices is None,
        vocabulary=vocabulary,
    )


#: Serious alias of :func:`from_sentences` (Keras' ``TextVectorization``, roughly).
TextVectorization = from_sentences


def to_numbers(
    sentences: Sequence[str] | str,
    vocabulary: Sequence[str],
    length: int,
    *,
    advice: str | None = None,
    stacklevel: int = 2,
) -> Numbers:
    """Sentences as numbers: one row of ``length`` word numbers per sentence.

    ``advice`` is what the warning suggests if a sentence is cut, and
    ``stacklevel`` where it points (as with :func:`warnings.warn`).
    """
    texts = _texts([sentences] if isinstance(sentences, str) else sentences)
    place = {word: number for number, word in enumerate(vocabulary)}
    rows, cut = [], 0
    for text in texts:
        words = text.split()
        cut += len(words) > length
        numbers = [place.get(word, 1) for word in words[:length]]
        rows.append(numbers + [0] * (length - len(numbers)))
    if cut:
        longest = max(len(text.split()) for text in texts)
        teach(
            TooMuchChoppingWarning,
            f"{cut:,} sentence{'s were' if cut > 1 else ' was'} longer than {length} words: "
            "the end was cut off.",
            try_this=advice or f"a bigger length= (the longest here has {longest} words)",
            stacklevel=stacklevel,
        )
    return Numbers(rows)


def to_words(numbers: Numbers | Sequence[float], vocabulary: Sequence[str]) -> str:
    """One row of word numbers, back to a sentence (without the padding)."""
    values = numbers.tolist() if isinstance(numbers, Numbers) else list(numbers)
    words = [_word(vocabulary, int(value)) for value in values]
    return " ".join(word for word in words if word != NOTHING)


def _word(vocabulary: Sequence[str], number: int) -> str:
    return vocabulary[number] if 0 <= number < len(vocabulary) else UNKNOWN


def _texts(sentences: Sequence[object]) -> list[str]:
    texts = list(sentences)
    if not texts or not all(isinstance(text, str) for text in texts):
        raise BadDataError(
            "from_sentences() needs a list of sentences, each one a piece of text.",
            try_this='sb.from_sentences(["the cat saw the dog", ...], ["cat", ...])',
        )
    return [str(text) for text in texts]


def _check_length(length: int) -> int:
    if not isinstance(length, int) or isinstance(length, bool) or length < 1:
        raise BadDataError(
            f"length is a number of words per sentence, from 1. got {length!r}.",
            try_this="length=20, or leave it out to use the longest sentence",
        )
    return length


# ---------------------------------------------------------------- whole texts


@dataclass(frozen=True)
class Text:
    """A whole text, to learn from. Make one with ``sb.from_text(file)``."""

    #: The text itself.
    text: str
    #: Its name, for messages.
    name: str = "text"

    def __len__(self) -> int:
        """How many characters."""
        return len(self.text)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f'Text("{self.name}": {len(self):,} characters)'


def from_text(file: str | Path, *, name: str | None = None) -> Text:
    """A text file, read whole (UTF-8), to learn from: a book, your notes, some code."""
    path = Path(file).expanduser()
    if not path.is_file():
        raise BadDataError(
            f'there is no file "{path}".',
            try_this="check the name and folder of the file",
        )
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise BadDataError(
            f"\"{path}\" isn't text written in UTF-8: maybe it's an image, or a Word file.",
            try_this="save it as plain text (.txt) first",
        ) from error
    if not text:
        raise BadDataError(f'"{path}" is empty.', try_this="a file with some text in it")
    return Text(text, name or path.stem)


#: Serious alias of :func:`from_text`.
TextDataset = from_text


def split_text(data: Text, keep_for_later: float) -> tuple[Text, Text]:
    """The start of the text to learn from, the end kept for later. Not shuffled:
    letters in a random order aren't a text anymore."""
    later = round(len(data) * keep_for_later)
    return Text(data.text[: len(data) - later], data.name), Text(data.text[-later:], data.name)


def peek_text(data: Text, count: int) -> str:
    """The first ``count`` lines of a text."""
    lines = data.text.split("\n")
    shown = "\n".join(f"  {line}" for line in lines[:count])
    words = len(data.text.split())
    return (
        f"{data.name}: {len(data):,} characters, {words:,} words, {len(lines):,} lines\n\n{shown}"
    )
