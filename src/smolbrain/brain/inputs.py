"""What a brain looks at: ``columns``, ``image`` and ``sentences``.

``bro.looks_at(...)`` tells the brain what one example looks like. The brain
then checks every example it gets, and can build its layers before seeing data.

Dictionary, section 2.
"""

from __future__ import annotations

from dataclasses import dataclass

from smolbrain.errors import WrongShapeError, WrongThingError

__all__ = ["LooksAt", "as_looks_at", "columns", "image", "looks_at_from_data", "sentences"]


@dataclass(frozen=True)
class LooksAt:
    """What one example looks like. Make one with ``sb.columns()`` or ``sb.image()``."""

    #: The shape of one example: ``(8,)`` for 8 columns, ``(28, 28)`` for an image.
    shape: tuple[int, ...]
    #: Said in words: "8 columns", "28 x 28 images".
    words: str
    #: For sentences: every word it knows, in order (word number 3 is ``vocabulary[3]``).
    vocabulary: tuple[str, ...] | None = None

    def __str__(self) -> str:
        return self.words


def columns(count: int) -> LooksAt:
    """Each example is a row of ``count`` numbers, like a line of a table."""
    _check_sizes("columns", count)
    return LooksAt((count,), f"{count} column{'s' if count > 1 else ''}")


def image(height: int, width: int, *, colors: int = 1) -> LooksAt:
    """Each example is an image, ``height`` rows of ``width`` pixels.

    Gray images have one number per pixel. With ``colors=3`` (red, green, blue),
    each pixel has three numbers: the shape becomes ``(height, width, 3)``.
    """
    _check_sizes("image", height, width, colors)
    shape = (height, width) if colors == 1 else (height, width, colors)
    in_color = f" in {colors} colors" if colors > 1 else ""
    return LooksAt(shape, f"{height} x {width} images{in_color}")


def sentences(length: int, vocabulary: list[str] | tuple[str, ...]) -> LooksAt:
    """Each example is a sentence of ``length`` words, each word one of ``vocabulary``.

    Usually guessed from the data: ``sb.from_sentences()`` makes the vocabulary.
    Then ``bro.guess("the cat saw the dog")`` works with plain text.
    """
    _check_sizes("sentences", length)
    return LooksAt((length,), f"sentences of {length} words", tuple(vocabulary))


def _check_sizes(name: str, *sizes: int) -> None:
    for size in sizes:
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise WrongShapeError(
                f"{name}() needs whole numbers of at least 1, got {size!r}.",
                try_this="sb.columns(8), or sb.image(28, 28)",
            )


# ---------------------------------------------------------------- shortcuts


def as_looks_at(what: object) -> LooksAt:
    """``8`` means ``sb.columns(8)``, ``(28, 28)`` means ``sb.image(28, 28)``."""
    if isinstance(what, LooksAt):
        return what
    if isinstance(what, int) and not isinstance(what, bool):
        return columns(what)
    if isinstance(what, tuple) and len(what) in (2, 3):
        return image(*what[:2], colors=what[2] if len(what) == 3 else 1)
    raise WrongThingError(
        f"looks_at() needs what one example looks like, got {what!r}.",
        try_this="bro.looks_at(8) for 8 columns, or bro.looks_at((28, 28)) for images",
    )


def looks_at_from_data(
    example: tuple[int, ...], vocabulary: list[str] | None = None
) -> LooksAt | None:
    """What the brain looks at, guessed from the shape of one example."""
    if vocabulary is not None and len(example) == 1:
        return sentences(example[0], vocabulary)
    if len(example) == 1:
        return columns(example[0])
    if len(example) in (2, 3):
        return image(*example[:2], colors=example[2] if len(example) == 3 else 1)
    return None
