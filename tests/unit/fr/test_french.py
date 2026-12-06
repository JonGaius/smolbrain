"""smolbrain.fr (chapter 13): the same library, with French names."""

from __future__ import annotations

import hashlib
import inspect
import warnings
from pathlib import Path
from typing import Any

import pytest

import smolbrain as en
import smolbrain.fr as sb
from smolbrain import errors
from smolbrain.data import datasets
from smolbrain.data.datasets.registry import RemoteFile
from smolbrain.fr import errors as erreurs
from smolbrain.fr.names import (
    CLASSES,
    DATASETS,
    DIRECT,
    FONCTIONS,
    MEMES_MOTS_CLES,
    METHODES,
    MOTS_CLES,
    PROPRIETES,
)
from smolbrain.fr.translation import attach_methods, en_francais, in_french, settings_in_english

CLASSES_WITH_METHODS = [
    en.Numbers,
    en.Layer,
    en.Brain,
    en.ForgerAndDetective,
    en.Blabber,
    en.Dataset,
    en.Text,
    en.Chopper,
]


# ---------------------------------------------------------------- the dictionary


def test_every_french_name_has_an_english_twin() -> None:
    for french, english in {**FONCTIONS, **CLASSES}.items():
        assert hasattr(en, english), english
        assert hasattr(sb, french), french
    for french, english in DATASETS.items():
        assert hasattr(en.datasets, english), english
        assert hasattr(sb.datasets, french), french
    for english in METHODES.values():
        assert any(callable(vars(cls).get(english)) for cls in CLASSES_WITH_METHODS), english
    assert set(PROPRIETES.values()) - {
        "role",
        "context",
        "chopper",
        "pieces",
        "name",
        "layers",
        "history",
    } <= {name for cls in [*CLASSES_WITH_METHODS, en.History] for name in dir(cls)}


def _settings(function: Any) -> set[str]:
    try:
        found = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return set()
    return {
        p.name
        for p in found
        if p.name not in {"self", "cls"} and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }


def test_every_setting_has_a_french_name() -> None:
    english = set(MOTS_CLES.values()) | MEMES_MOTS_CLES
    used: set[str] = set()
    for french, name in FONCTIONS.items():
        if french not in DIRECT:
            used |= _settings(getattr(en, name))
    for name in DATASETS.values():
        used |= _settings(getattr(en.datasets, name))
    for cls in CLASSES_WITH_METHODS:
        for name in METHODES.values():
            if callable(vars(cls).get(name)):
                used |= _settings(getattr(cls, name))
    used |= _settings(en.Blabber.__init__) | _settings(en.Brain.__init__)
    assert used - english == set()


def test_french_names_never_hide_english_ones() -> None:
    for cls in CLASSES_WITH_METHODS:
        for french in {*METHODES, *PROPRIETES} - {"budget", "role"}:
            found = inspect.getattr_static(cls, french, None)
            if found is not None:
                assert "en français" in (found.__doc__ or ""), (cls, french)

    class Clash:
        def be_wrong_less(self) -> None: ...

        def se_tromper_moins(self) -> None: ...

    with pytest.raises(RuntimeError, match="already exists"):
        attach_methods([Clash])


# ---------------------------------------------------------------- calling


def test_numbers_in_french() -> None:
    x = sb.nombres([[1.0, 2.0], [3.0, 4.0]], a_blamer=True)
    assert x.forme == (2, 2)
    assert x.taille == 4
    assert x.reformer(4).forme == (4,)
    assert x.aplatir().en_listes() == [1.0, 2.0, 3.0, 4.0]
    loss = (x * x).somme()
    loss.trouver_les_coupables()
    assert x.blame is not None
    assert x.blame.tolist() == [[2.0, 4.0], [6.0, 8.0]]
    x.oublier_blame()
    assert x.blame is None
    with pytest.raises(AttributeError, match="Numbers has no couches"):
        _ = x.couches


def test_settings_and_values_in_french() -> None:
    bard = sb.Bavard("barde", taille="minuscule", contexte=8)
    assert bard.design == en.Blabber("bard", size="tiny").design
    assert bard.contexte == 8
    with pytest.raises(sb.ErreurMauvaiseChose, match="deux fois : fois= et times="):
        sb.se_tromper_moins(sb.Cerveau(), fois=1, times=2)
    with pytest.raises(TypeError):
        sb.neurones(4, n_importe_quoi=1)
    assert settings_in_english("f", {"ou": ["etiquettes", 3], "taille": 2}) == {
        "where": ["labels", 3],
        "size": 2,
    }
    assert settings_in_english("f", {"ou": ("contenus",)}) == {"where": ("contents",)}


def test_french_classes_are_their_english_twins() -> None:
    bro = sb.Cerveau("bro")
    assert isinstance(bro, en.Brain)
    assert isinstance(en.Brain("bro"), sb.Cerveau)
    assert isinstance(en.Blabber("bard"), sb.Bavard)
    assert not isinstance(en.Brain("bro"), sb.Bavard)

    class MonCerveau(sb.Cerveau):  # type: ignore[misc]
        pass

    assert isinstance(MonCerveau("mien"), MonCerveau)
    assert not isinstance(en.Brain("bro"), MonCerveau)
    assert sb.Nombres is en.Numbers
    french: Any = sb  # English names come from the module's __getattr__
    assert french.Brain is en.Brain
    assert french.be_wrong_less is en.be_wrong_less
    assert sb.ecraser01 is en.squash01
    with pytest.raises(AttributeError, match="neither a French name nor an English one"):
        _ = sb.n_existe_pas


def test_a_brain_in_french(tmp_path: Path) -> None:
    sb.meme_chance(0)
    learning, later = sb.diviser(sb.datasets.fleurs(), garder_pour_plus_tard=0.2)
    bro: Any = sb.Cerveau("fleurs")
    bro.reflechit_avec(sb.rendre_equitable(), sb.neurones(8, puis=sb.ecraser_des_deux_cotes))
    bro.voila_des_trucs(learning)
    history = bro.se_tromper_moins(fois=3, silencieux=True)
    assert history.tours == 3
    assert bro.historique.tours == 3
    assert history.dernier < history.premier
    assert 0 < bro.prouve_le(later, silencieux=True).score <= 1
    assert "squash_both_ways" in repr(bro.couches)
    bro.garder(tmp_path / "fleurs", silencieux=True)
    again: Any = sb.ouvrir(tmp_path / "fleurs")
    assert again.a_quel_point_faux(later) == pytest.approx(bro.a_quel_point_faux(later))
    assert isinstance(again, sb.Cerveau)


def test_a_layer_of_your_own() -> None:
    class Doubleur(sb.Couche):
        def reflechir(self, x: Any) -> Any:
            return x * 2

    class Poids(sb.Couche):
        def faire_connaissance(self, entrees: Any) -> None:
            self.poids = sb.uns(entrees.forme[-1], a_blamer=True)

        def reflechir(self, x: Any) -> Any:
            return x * self.poids

    doubled: Any = Doubleur()(sb.nombres([1.0, 2.0]))
    assert doubled.en_listes() == [2.0, 4.0]
    weighted: Any = Poids()
    weighted.get_to_know(sb.nombres([[1.0, 2.0]]))
    assert len(weighted.ce_qui_apprend()) == 1
    assert sb.Couche().reflechir.__doc__
    with pytest.raises(sb.ErreurMauvaiseChose, match="donne-lui une méthode reflechir"):
        sb.Couche()(sb.nombres([1.0]))
    plain = sb.Couche()
    plain.faire_connaissance(sb.nombres([1.0]))


# ---------------------------------------------------------------- errors and warnings


def test_errors_come_out_in_french_with_french_names() -> None:
    bro = sb.Cerveau()
    with pytest.raises(sb.ErreurPasDeDonnees) as caught:
        bro.se_tromper_moins(fois=1)
    assert isinstance(caught.value, errors.NoDataError)
    assert "bro.voila_des_trucs(" in str(caught.value)
    assert caught.value.try_this is not None
    assert "here_is_stuff" not in caught.value.try_this


def test_names_in_messages() -> None:
    assert in_french("try: bro.calm_down() or carefully=True.") == (
        "try: bro.se_calmer() or prudemment=True."
    )
    assert in_french("the brain is wrong less, calm_down") == "the brain is wrong less, calm_down"
    assert in_french("unknown_name(3) and x=1") == "unknown_name(3) and x=1"
    assert in_french("be_wrong_less... with what?") == "se_tromper_moins... with what?"


def test_warnings_come_out_in_french() -> None:
    def memorizes() -> None:
        errors.teach(errors.MemorizedItWarning, "it memorized.", try_this="forget_on_purpose(0.3)")
        warnings.warn("not ours", UserWarning, stacklevel=1)

    french = en_francais(memorizes, "apprend_par_coeur")
    with (
        pytest.warns(sb.AlerteParCoeur, match=r"oublier_expres\(0.3\)") as heard,
        pytest.warns(UserWarning, match="not ours"),
    ):
        french()
    # it points at the line that called it here, not at smolbrain's own wrapper.
    assert {warning.filename for warning in heard} == {__file__}

    def other_error() -> None:
        raise errors.SmolbrainError("no twin.")

    with pytest.raises(errors.SmolbrainError, match="no twin"):
        en_francais(other_error, "autre")()


def test_every_english_error_has_a_french_twin() -> None:
    twins = set(erreurs.TWINS)
    for name in errors.__all__:
        thing = getattr(errors, name)
        if isinstance(thing, type) and thing not in {
            errors.SmolbrainError,
            errors.SmolbrainWarning,
        }:
            assert thing in twins, name


# ---------------------------------------------------------------- datasets


BOOK = (
    "Préface de l'éditeur, à ne pas garder.\r\n\r\n"
    "  PERSONNAGES\r\n\r\n  GORGIBUS.\r\n\r\nGORGIBUS.\r\n\r\n"
    "Ma fille[1] est _bien_ malade.   \r\n\r\n\r\n\r\n"
    "  [1] Une note de l'éditeur,\r\n  sur deux lignes.\r\n\r\n"
    "FIN DU MÉDECIN VOLANT.\r\n\r\nUne notice, à ne pas garder.\r\n"
)


def test_moliere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SMOLBRAIN_HOME", str(tmp_path / "cache"))
    fakes = []
    for number in (1, 2, 3):
        source = tmp_path / f"tome{number}.txt"
        source.write_bytes(BOOK.encode("utf-8"))  # as downloaded: no newline translation
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        fakes.append(RemoteFile(f"moliere-{number}.txt", source.as_uri(), digest, "1 KB"))
    monkeypatch.setattr(datasets, "MOLIERE", fakes)
    play = (
        "PERSONNAGES\n\n  GORGIBUS.\n\nGORGIBUS.\n\n"
        "Ma fille est bien malade.\n\nFIN DU MÉDECIN VOLANT."
    )
    assert sb.datasets.moliere() == en.Text("\n\n\n".join([play] * 3) + "\n", "moliere")
    assert sb.datasets.digits is en.datasets.digits
