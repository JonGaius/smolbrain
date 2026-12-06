"""Errors that teach.

Every smolbrain error and warning says two things:

1. what went wrong, in plain words;
2. what to try next.

Each error also inherits from the closest built-in exception (``ValueError``,
``MemoryError``, ...), so ``except ValueError`` keeps working for people who
don't know smolbrain's own classes.
"""

from __future__ import annotations

import warnings

__all__ = [
    "BadDataError",
    "BadFileError",
    "GaveUpError",
    "MemorizedItWarning",
    "NoAnswerError",
    "NoDataError",
    "NoGpuError",
    "NotFoundError",
    "NotKeptWarning",
    "NotLearningWarning",
    "NothingToBlameError",
    "SmolbrainError",
    "SmolbrainWarning",
    "TooBigError",
    "TooMuchChoppingWarning",
    "TooSlowWarning",
    "UnfairDataWarning",
    "WrongJudgeError",
    "WrongShapeError",
    "WrongThingError",
    "teach",
]


def _format(problem: str, try_this: str | None, word: str = "try") -> str:
    if try_this is None:
        return problem
    return f"{problem}\n  {word}: {try_this}"


# ---------------------------------------------------------------- errors


class SmolbrainError(Exception):
    """Base class of every smolbrain error."""

    #: The word before the advice: ``try``, or ``essaie`` under ``smolbrain.fr``.
    try_word = "try"

    def __init__(self, problem: str, *, try_this: str | None = None) -> None:
        self.problem = problem
        self.try_this = try_this
        super().__init__(_format(problem, try_this, self.try_word))


class WrongShapeError(SmolbrainError, ValueError):
    """The input does not have the shape the brain expects."""


class TooBigError(SmolbrainError, MemoryError):
    """The model or the batch does not fit in the available memory."""


class GaveUpError(SmolbrainError, ArithmeticError):
    """The numbers exploded during training (the loss became NaN or infinite)."""


class NoDataError(SmolbrainError, RuntimeError):
    """Training was started before any data was given."""


class BadDataError(SmolbrainError, ValueError):
    """The data is empty, contains NaN, or is corrupted."""


class NoAnswerError(SmolbrainError, RuntimeError):
    """The brain was never told what to answer (``answers()`` is missing)."""


class WrongJudgeError(SmolbrainError, ValueError):
    """The loss does not match the kind of answer the brain gives."""


class NoGpuError(SmolbrainError, RuntimeError):
    """A GPU was requested but none was found."""


class NotFoundError(SmolbrainError, LookupError):
    """A file, a model or a dataset could not be found."""


class NothingToBlameError(SmolbrainError, RuntimeError):
    """``find_who_to_blame()`` was called, but no number involved asked to be blamed."""


class WrongThingError(SmolbrainError, TypeError):
    """A function got the wrong kind of thing: a number instead of a layer, and so on."""


class BadFileError(SmolbrainError, ValueError):
    """A file that isn't what it should be: not a ``.smol`` file, damaged, or too new."""


# ---------------------------------------------------------------- warnings


class SmolbrainWarning(UserWarning):
    """Base class of every smolbrain warning."""


class MemorizedItWarning(SmolbrainWarning):
    """Overfitting: great on training data, bad on new data."""


class NotKeptWarning(SmolbrainWarning):
    """Something couldn't go into a ``.smol`` file (your own judge, for example)."""


class NotLearningWarning(SmolbrainWarning):
    """The loss has not moved for several rounds."""


class TooSlowWarning(SmolbrainWarning):
    """Running on CPU while a faster device is available."""


class UnfairDataWarning(SmolbrainWarning):
    """One class dominates the data, so accuracy can be misleading."""


class TooMuchChoppingWarning(SmolbrainWarning):
    """Text longer than what the brain can read: the end is cut off."""


def teach(
    category: type[SmolbrainWarning],
    problem: str,
    *,
    try_this: str | None = None,
    stacklevel: int = 2,
) -> None:
    """Emit a smolbrain warning, formatted like the errors.

    ``stacklevel`` counts from the caller of ``teach``, as with :func:`warnings.warn`.
    """
    warnings.warn(_format(problem, try_this), category, stacklevel=stacklevel + 1)
