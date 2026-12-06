"""The catalog of French messages: complete, tidy, and really used."""

from __future__ import annotations

import ast
import re
import warnings
from pathlib import Path

import pytest

import smolbrain
import smolbrain.fr as sb
from smolbrain import errors
from smolbrain.fr.messages import CODE, MESSAGES, WORDS, say_in_french

SOURCE = Path(smolbrain.__file__).parent

#: The calls whose text is a message: smolbrain's errors and warnings, teach(),
#: and the OSError the engines raise, whose text ends up in NoGpuError.
_SAYERS = (set(errors.__all__) - {"teach"}) | {"OSError"}

#: Settings of other calls whose text goes into a message.
_SAYING_SETTINGS = {"try_this", "advice"}

#: Variables whose text goes into a message, by the function that builds them.
_SAYING_VARIABLES = {"hint", "said", "more", "where"}


def template(node: ast.expr) -> str:
    """An f-string as written: ``{x.shape}`` for each hole, ``{{`` for a brace."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.replace("{", "{{").replace("}", "}}")
    assert isinstance(node, ast.JoinedStr)
    out = []
    for part in node.values:
        if isinstance(part, ast.Constant):
            out.append(str(part.value).replace("{", "{{").replace("}", "}}"))
        else:
            assert isinstance(part, ast.FormattedValue)
            out.append("{" + ast.unparse(part.value) + "}")
    return "".join(out)


def _pieces(node: ast.expr) -> list[str]:
    """The texts inside an expression: both sides of a +, both branches of an if."""
    if isinstance(node, ast.Constant | ast.JoinedStr):
        if isinstance(node, ast.Constant) and not isinstance(node.value, str):
            return []
        return [template(node)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _pieces(node.left) + _pieces(node.right)
    if isinstance(node, ast.IfExp):
        return _pieces(node.body) + _pieces(node.orelse)
    if isinstance(node, ast.BoolOp):
        return [piece for value in node.values for piece in _pieces(value)]
    return []  # a name, a call: its text is built elsewhere


def _has_words(text: str) -> bool:
    return re.search(r"[a-zA-Z]{2}", re.sub(r"\{[^{}]*\}", "", text)) is not None


def sentences() -> dict[str, str]:
    """Every sentence, and where it is (``brain/brain.py:745``)."""
    found: dict[str, str] = {}

    def keep(node: ast.expr, path: Path) -> None:
        for piece in _pieces(node):
            if _has_words(piece):
                found.setdefault(piece, f"{path.relative_to(SOURCE)}:{node.lineno}")

    for path in sorted(SOURCE.rglob("*.py")):
        if path.parts[-2] == "fr":
            continue  # the French layer only translates what the rest says
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", None))
                if name == "teach" and len(node.args) >= 2:
                    keep(node.args[1], path)
                elif name in _SAYERS and node.args:
                    keep(node.args[0], path)
                for setting in node.keywords:
                    if setting.arg in _SAYING_SETTINGS:
                        keep(setting.value, path)
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in _SAYING_VARIABLES
                for target in node.targets
            ):
                keep(node.value, path)
    return found


HOLE = re.compile(r"\{((?:[^{}]|\{[^{}]*\})+)\}")


def _holes(template: str) -> set[str]:
    return set(HOLE.findall(template.replace("{{", "").replace("}}", "")))


def test_every_sentence_of_the_code_is_in_the_catalog() -> None:
    missing = {
        sentence: place
        for sentence, place in sentences().items()
        if sentence not in MESSAGES and sentence not in CODE
    }
    assert not missing, "add these to smolbrain/fr/messages.py:\n" + "\n".join(
        f"{place}: {sentence!r}" for sentence, place in sorted(missing.items())
    )


def test_the_catalog_has_no_sentence_the_code_no_longer_says() -> None:
    said = set(sentences())
    assert not (set(MESSAGES) | CODE) - said


def test_the_french_holes_are_english_holes() -> None:
    for table in (MESSAGES, WORDS):
        for english, french in table.items():
            assert _holes(french) <= _holes(english), english


def test_a_sentence_with_its_holes_filled() -> None:
    said = say_in_french('brain "bob" looks at 4 columns, but got examples of shape (3,).')
    assert said == 'le cerveau "bob" regarde 4 colonnes, mais a reçu des exemples de forme (3,).'


def test_sentences_built_from_pieces() -> None:
    said = say_in_french('there is no file "digts.smol". did you mean "digits.smol"?')
    assert said == 'il n\'y a pas de fichier "digts.smol". tu voulais dire "digits.smol" ?'


def test_what_fills_a_hole_is_translated_too() -> None:
    said = say_in_french("squared_error can't judge a brain that answers one of 3 choices.")
    assert said == "squared_error ne peut pas juger un cerveau qui répond un choix parmi 3."


def test_an_unknown_sentence_stays_as_it_is() -> None:
    assert say_in_french("something nobody wrote.") == "something nobody wrote."


def test_a_french_error_speaks_french() -> None:
    bro = sb.Cerveau("x")
    bro.reflechit_avec(8)
    with pytest.raises(sb.ErreurPasDeDonnees) as caught:
        bro.se_tromper_moins(fois=1)
    assert str(caught.value) == (
        "se_tromper_moins... avec quoi ? le cerveau n'a pas de données.\n"
        "  essaie : bro.voila_des_trucs(data) d'abord, ou bro.se_tromper_moins(inputs, answers)"
    )


def test_an_english_error_stays_english() -> None:
    bro = smolbrain.Brain("x")
    bro.thinks_with(8)
    with pytest.raises(smolbrain.NoDataError, match="with what\\? the brain has no data") as caught:
        bro.be_wrong_less(times=1)
    assert "\n  try: " in str(caught.value)


def test_a_french_warning_speaks_french() -> None:
    sb.meme_chance(0)
    bro = sb.Cerveau("paresseux")
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        bro.se_tromper_moins(sb.datasets.fleurs(), fois=12, pas=1e-9, silencieux=True)
    said = [str(w.message) for w in heard if issubclass(w.category, sb.AlertePasDeProgres)]
    assert said
    assert said[0].startswith("se trompe à peu près autant après 12 tours")
    assert "\n  essaie : un plus gros cerveau, un plus grand pas=, ou plus de tours" in said[0]
