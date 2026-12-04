"""Errors that teach: they say what went wrong and what to try."""

import sys
import warnings

import pytest

import smolbrain as sb
from smolbrain import errors
from smolbrain.fr import errors as erreurs


def test_error_message_includes_the_hint() -> None:
    error = sb.WrongShapeError("I expected (784,).", try_this="sb.flatten()")
    assert str(error) == "I expected (784,).\n  try: sb.flatten()"
    assert error.problem == "I expected (784,)."
    assert error.try_this == "sb.flatten()"


def test_error_without_hint_is_just_the_problem() -> None:
    assert str(sb.NoDataError("no data.")) == "no data."


@pytest.mark.parametrize(
    ("error", "builtin"),
    [
        (sb.WrongShapeError, ValueError),
        (sb.TooBigError, MemoryError),
        (sb.GaveUpError, ArithmeticError),
        (sb.NoDataError, RuntimeError),
        (sb.BadDataError, ValueError),
        (sb.NoAnswerError, RuntimeError),
        (sb.WrongJudgeError, ValueError),
        (sb.NoGpuError, RuntimeError),
        (sb.NotFoundError, LookupError),
        (sb.NothingToBlameError, RuntimeError),
        (sb.WrongThingError, TypeError),
        (sb.BadFileError, ValueError),
    ],
)
def test_errors_are_catchable_as_builtins(error: type[Exception], builtin: type[Exception]) -> None:
    with pytest.raises(builtin):
        raise error("boom")


def test_every_error_is_a_smolbrain_error() -> None:
    for name in errors.__all__:
        obj = getattr(errors, name)
        if isinstance(obj, type) and issubclass(obj, Exception) and not issubclass(obj, Warning):
            assert issubclass(obj, sb.SmolbrainError), name


def test_teach_emits_a_formatted_warning() -> None:
    with pytest.warns(sb.MemorizedItWarning, match=r"memorized\.\n  try: forget_on_purpose"):
        errors.teach(sb.MemorizedItWarning, "it memorized.", try_this="forget_on_purpose(0.3)")


def _library_function() -> None:
    """Stands in for smolbrain code that warns about how it was called."""
    errors.teach(sb.NotLearningWarning, "stuck.")


def test_teach_points_at_the_user_code_not_the_library() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _library_function()
        expected_line = sys._getframe().f_lineno - 1
    assert caught[0].filename == __file__
    assert caught[0].lineno == expected_line


def test_french_errors_are_caught_by_english_names() -> None:
    with pytest.raises(sb.WrongShapeError):
        raise erreurs.ErreurMauvaiseForme("mauvaise forme.")


def test_every_french_name_has_an_english_twin() -> None:
    for name in erreurs.__all__:
        cls = getattr(erreurs, name)
        parent = cls.__mro__[1]
        assert parent.__module__ == "smolbrain.errors", name
