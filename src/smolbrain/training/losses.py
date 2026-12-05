"""Judges: how wrong is wrong.

A judge looks at the brain's guesses and the right answers, and gives one number:
the loss. The bigger it is, the more wrong the brain. Learning means making it
smaller.

Different kinds of answers need different judges:

- a number (a price, a temperature): ``squared_error``;
- yes or no: ``yes_no_surprise``;
- one choice among several (which digit is this?): ``surprise``.

Dictionary, section 5.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable

from smolbrain.backend import get_backend
from smolbrain.core import Numbers
from smolbrain.errors import BadDataError, NotFoundError, WrongShapeError

__all__ = [
    "Judge",
    "binary_cross_entropy",
    "cross_entropy",
    "find_judge",
    "mse",
    "squared_error",
    "surprise",
    "yes_no_surprise",
]

#: A judge takes the guesses and the right answers, and returns the loss (one number).
Judge = Callable[[Numbers, Numbers], Numbers]


def squared_error(guesses: Numbers, answers: Numbers) -> Numbers:
    """The average of (guess - answer) squared. For answers that are numbers.

    Squaring makes every error positive, and makes big errors count a lot more
    than small ones: being off by 2 costs 4, being off by 10 costs 100.
    """
    _check_same_shape(guesses, answers, "squared_error")
    return ((guesses - answers) ** 2).mean()


def surprise(scores: Numbers, answers: Numbers) -> Numbers:
    """How surprised the brain is by the right answer. For "one choice among several".

    ``scores`` are the brain's raw scores, one per choice: shape (examples, choices).
    Don't pass them through ``into_percentages`` first: ``surprise`` does it itself.

    ``answers`` are the right choice numbers (0, 1, 2...), one per example. They
    can also be shares for each choice, with the same shape as ``scores``.

    For a choice per word (the next piece of text, chapter 11), scores can be
    (examples, words, choices) and answers (examples, words): every word counts.

    An answer of ``-1`` means "nothing to guess here": it doesn't count (chapter 12,
    to learn only the brain's side of a conversation).

    If the brain gave the right answer 90%, its surprise is small (0.11). If it
    gave it 1%, its surprise is huge (4.6). Being confidently wrong costs the most.
    (Its serious name is *cross-entropy*: in information theory, it literally
    measures surprise.)
    """
    if len(scores.shape) > 2 and answers.shape in (scores.shape, scores.shape[:-1]):
        # One choice per word (chapter 11): every word of every example is one guess.
        choices = scores.shape[-1]
        flat = (-1, choices) if answers.shape == scores.shape else (-1,)
        return surprise(scores.reshape(-1, choices), answers.reshape(*flat))
    if len(scores.shape) != 2:
        raise WrongShapeError(
            f"surprise() needs scores of shape (examples, choices), got {scores.shape}.",
            try_this="the last layer should have one neuron per choice",
        )
    targets = _choices_as_shares(scores, answers)
    # log(percentage) of each choice, computed in a way that never overflows.
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_shares = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
    each = -(targets * log_shares).sum(axis=1)
    if answers.shape == scores.shape:
        return each.mean()
    counted = (answers >= 0).sum().item()
    if counted == answers.shape[0]:
        return each.mean()
    # Rows with nothing to guess have no right choice: their surprise is 0. Average
    # over the others only.
    return each.sum() / max(counted, 1)


def yes_no_surprise(chances: Numbers, answers: Numbers) -> Numbers:
    """Surprise, for yes/no answers.

    ``chances`` are the brain's chances of "yes", between 0 and 1 (from
    ``squash01``). ``answers`` are 1 for yes and 0 for no, same shape.
    """
    _check_same_shape(chances, answers, "yes_no_surprise")
    # Keep chances a hair away from exactly 0 and 1, where log() is -infinity.
    safe = chances * (1 - 2e-7) + 1e-7
    return -(answers * safe.log() + (1 - answers) * (1 - safe).log()).mean()


#: Serious alias of :func:`squared_error`.
mse = squared_error
#: Serious alias of :func:`surprise`.
cross_entropy = surprise
#: Serious alias of :func:`yes_no_surprise`.
binary_cross_entropy = yes_no_surprise

JUDGES: dict[str, Judge] = {
    "squared_error": squared_error,
    "mse": squared_error,
    "surprise": surprise,
    "cross_entropy": surprise,
    "yes_no_surprise": yes_no_surprise,
    "binary_cross_entropy": yes_no_surprise,
}


def find_judge(judge: str | Judge) -> Judge:
    """A judge from its name (``"surprise"``), or the judge itself."""
    if callable(judge):
        return judge
    if judge in JUDGES:
        return JUDGES[judge]
    close = difflib.get_close_matches(judge, JUDGES, n=1)
    raise NotFoundError(
        f'there is no judge called "{judge}".' + (f' did you mean "{close[0]}"?' if close else ""),
        try_this="one of: " + ", ".join(JUDGES),
    )


# ---------------------------------------------------------------- helpers


def _check_same_shape(guesses: Numbers, answers: Numbers, name: str) -> None:
    if guesses.shape != answers.shape:
        hint = (
            "answers.reshape(-1, 1) turns a line of answers into one answer per row"
            if len(guesses.shape) == 2 and guesses.shape[1] == 1
            else "make the answers the same shape as the guesses"
        )
        raise WrongShapeError(
            f"{name}() compares guesses and answers one by one, but their shapes differ: "
            f"guesses {guesses.shape}, answers {answers.shape}.",
            try_this=hint,
        )


#: An answer that means "nothing to guess here": it doesn't count.
NOTHING = -1


def _choices_as_shares(scores: Numbers, answers: Numbers) -> Numbers:
    """Turn choice numbers (0, 2, 1...) into rows of shares ([1, 0, 0], [0, 0, 1]...)."""
    examples, choices = scores.shape
    if answers.shape == scores.shape:
        return answers
    if answers.shape != (examples,):
        raise WrongShapeError(
            f"surprise() needs one choice number per example: shape ({examples},). "
            f"got answers of shape {answers.shape}.",
            try_this="answers.flatten(), if they are in a column",
        )
    smallest, biggest = -((-answers).max().item()), answers.max().item()
    if smallest < NOTHING or biggest > choices - 1:
        raise BadDataError(
            f"answers must be choice numbers from 0 to {choices - 1} (or -1: nothing to "
            f"guess), but they go from {smallest:g} to {biggest:g}.",
            try_this=f"the last layer needs one neuron per choice: {int(biggest) + 1} here",
        )
    backend = get_backend()
    column = backend.reshape(answers.data, (examples, 1))
    shares = backend.array(column == backend.arange(choices, answers.dtype), scores.dtype)
    return Numbers(shares, dtype=scores.dtype)
