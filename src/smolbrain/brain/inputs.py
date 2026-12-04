"""What a brain looks at: ``columns`` and ``image``.

``brain.looks_at(...)`` tells the brain what one example looks like. The brain
then checks every example it gets, and can build its layers before seeing data.

Dictionary, section 2.
"""

from __future__ import annotations

from dataclasses import dataclass

from smolbrain.errors import WrongShapeError

__all__ = ["LooksAt", "columns", "image"]


@dataclass(frozen=True)
class LooksAt:
    """What one example looks like. Make one with ``sb.columns()`` or ``sb.image()``."""

    #: The shape of one example: ``(8,)`` for 8 columns, ``(28, 28)`` for an image.
    shape: tuple[int, ...]
    #: Said in words: "8 columns", "28 x 28 images".
    words: str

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


def _check_sizes(name: str, *sizes: int) -> None:
    for size in sizes:
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise WrongShapeError(
                f"{name}() needs whole numbers of at least 1, got {size!r}.",
                try_this="sb.columns(8), or sb.image(28, 28)",
            )
