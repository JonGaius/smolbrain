"""How French names become English calls.

Three small machines, and nothing else:

- ``en_francais(function, name)``: the same function, that also takes French
  settings (``fois=3`` is ``times=3``), and whose errors and warnings come out as
  their French twins, with French names in their advice;
- ``attach_methods()``: puts the French methods and properties on the English
  classes, so that a brain from ``sb.ouvrir`` or ``sb.invoquer`` speaks French too;
- ``in_french(text)``: replaces English names with French ones in a message.

The sentences of the messages come from the catalog in :mod:`smolbrain.fr.messages`.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import re
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from smolbrain.errors import SmolbrainError, SmolbrainWarning
from smolbrain.fr import errors as erreurs
from smolbrain.fr.messages import say_in_french
from smolbrain.fr.names import (
    FONCTIONS,
    MEMES_MOTS_CLES,
    METHODES,
    MOTS_CLES,
    PROPRIETES,
    VALEURS,
)

__all__ = ["attach_methods", "en_francais", "in_french", "settings_in_english"]

#: English name -> French name, to translate advice like ``try: bro.calm_down()``.
_CALLS = {en: fr for fr, en in {**FONCTIONS, **METHODES}.items() if fr != en}
_SETTINGS = {en: fr for fr, en in MOTS_CLES.items() if fr != en}
_NAME = re.compile(r"\b([a-z_][a-z0-9_]*)(?=\(|=|\.\.\.)")

#: What ``attach_methods`` made, so that it knows its own work from a real clash.
_MADE: set[int] = set()


def in_french(text: str) -> str:
    """``bro.calm_down()`` -> ``bro.se_calmer()``, ``carefully=True`` -> ``prudemment=True``.

    Only names followed by ``(`` or ``...`` (things to call) or ``=`` (settings)
    change: the words of the sentence stay as they are.
    """

    def french(found: re.Match[str]) -> str:
        name = found.group(1)
        table = _SETTINGS if text[found.end()] == "=" else _CALLS
        return table.get(name, name)

    return _NAME.sub(french, text)


def settings_in_english(name: str, settings: dict[str, Any]) -> dict[str, Any]:
    """``{"fois": 3}`` -> ``{"times": 3}``. English settings are kept as they are."""
    english: dict[str, Any] = {}
    for said, value in settings.items():
        key = MOTS_CLES.get(said, said)
        if key in english:
            french = said if said != key else next(k for k in settings if MOTS_CLES.get(k) == key)
            raise erreurs.ErreurMauvaiseChose(  # only the French layer says this: in French
                f"{name}() a reçu le même réglage deux fois : {french}= et {key}=.",
                try_this="donne-le une seule fois, dans la langue que tu veux.",
            )
        english[key] = _value_in_english(key, value)
    return english


def _value_in_english(key: str, value: Any) -> Any:
    words = VALEURS.get(key)
    if words is None:
        return value
    if isinstance(value, str):
        return words.get(value, value)
    if isinstance(value, tuple | list):
        return type(value)(
            words.get(item, item) if isinstance(item, str) else item for item in value
        )
    return value


def _french_error(error: SmolbrainError) -> SmolbrainError:
    twin = erreurs.TWINS.get(type(error))
    if twin is None:
        return error
    french: SmolbrainError = twin(
        in_french(say_in_french(error.problem)),
        try_this=None if error.try_this is None else in_french(say_in_french(error.try_this)),
    )
    french.__dict__.update({k: v for k, v in error.__dict__.items() if k not in french.__dict__})
    return french


@contextmanager
def _warnings_in_french() -> Iterator[None]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            heard = list(caught)
    # outside: the user's own filters decide (an "error" filter raises the French one).
    for warning in heard:
        text, category = str(warning.message), warning.category
        if issubclass(category, SmolbrainWarning):
            text, category = _warning_in_french(text), erreurs.TWINS.get(category, category)
        filename, lineno, seen_from = warning.filename, warning.lineno, None
        if _inside_smolbrain(filename):
            # it points at this file's own wrapper: point at the user's line instead.
            filename, lineno, seen_from = _users_line()
        warnings.warn_explicit(text, category, filename, lineno, module_globals=seen_from)


def _warning_in_french(text: str) -> str:
    problem, _, try_this = text.partition("\n  try: ")
    french = in_french(say_in_french(problem))
    return f"{french}\n  essaie : {in_french(say_in_french(try_this))}" if try_this else french


_HOME = Path(__file__).resolve().parent.parent
_CONTEXTLIB = contextlib.__file__


def _inside_smolbrain(filename: str) -> bool:
    return Path(filename).resolve().is_relative_to(_HOME)


def _users_line() -> tuple[str, int, dict[str, Any] | None]:
    """The first line, going out from here, that isn't in smolbrain: where the user called it."""
    frame = sys._getframe(1)
    while frame.f_back is not None and (
        _inside_smolbrain(frame.f_code.co_filename) or frame.f_code.co_filename == _CONTEXTLIB
    ):
        frame = frame.f_back
    return frame.f_code.co_filename, frame.f_lineno, frame.f_globals


def en_francais(function: Callable[..., Any], name: str) -> Callable[..., Any]:
    """``function``, that also understands French settings and answers in French."""

    # Word values given without their setting's name: sb.tourner_sur("natif").
    try:
        places = list(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        places = []

    @functools.wraps(function)
    def french(*args: Any, **settings: Any) -> Any:
        english = settings_in_english(name, settings)
        args = tuple(
            _value_in_english(places[at], arg) if at < len(places) else arg
            for at, arg in enumerate(args)
        )
        with _warnings_in_french():
            try:
                return function(*args, **english)
            except SmolbrainError as error:
                raise _french_error(error).with_traceback(error.__traceback__) from None

    french.__name__ = name
    french.__qualname__ = name
    french.__doc__ = f"``{function.__name__}``, en français.\n\n{function.__doc__ or ''}"
    return french


def _method(english: str, french_name: str) -> Callable[..., Any]:
    def french(self: Any, *args: Any, **settings: Any) -> Any:
        return en_francais(getattr(self, english), french_name)(*args, **settings)

    french.__name__ = french_name
    french.__qualname__ = french_name
    french.__doc__ = f"``{english}``, en français."
    _MADE.add(id(french))
    return french


def _property(english: str, french_name: str) -> property:
    def read(self: Any) -> Any:
        try:
            return getattr(self, english)
        except AttributeError:
            raise AttributeError(
                f"{type(self).__name__} has no {french_name} ({english})"
            ) from None

    made = property(read, doc=f"``{english}``, en français.")
    _MADE.add(id(made))
    return made


def attach_methods(classes: list[type]) -> None:
    """Puts the French methods and properties on each English class that has the English one.

    The French method looks up the English one when it's called: a subclass
    that changes ``be_wrong_less`` changes ``se_tromper_moins`` too.
    """
    for cls in classes:
        for french_name, english in METHODES.items():
            if french_name != english and callable(vars(cls).get(english)):
                _check_free(cls, french_name, english)
                setattr(cls, french_name, _method(english, french_name))
        for french_name, english in PROPRIETES.items():
            # a property, or a plain attribute (not on the class): never a method.
            found = inspect.getattr_static(cls, english, None)
            if french_name == english or (found is not None and not isinstance(found, property)):
                continue
            if inspect.getattr_static(cls, french_name, None) is None:
                setattr(cls, french_name, _property(english, french_name))
            else:
                _check_free(cls, french_name, english)


def _check_free(cls: type, french_name: str, english: str) -> None:
    taken = inspect.getattr_static(cls, french_name, None)
    if taken is not None and id(taken) not in _MADE:
        raise RuntimeError(  # a mistake in names.py, never the user's
            f"{cls.__name__}.{french_name} already exists: it can't also mean {english}."
        )


#: Settings that need no translation, for the check in the tests.
SAME = MEMES_MOTS_CLES
