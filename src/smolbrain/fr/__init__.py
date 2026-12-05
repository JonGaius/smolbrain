"""smolbrain, en français.

    >>> import smolbrain.fr as sb
    >>> bro = sb.Cerveau("chiffres")
    >>> bro.se_tromper_moins(fois=3)

Une couche de traduction par-dessus l'API anglaise : les deux appellent
exactement le même code et peuvent être mélangées (``sb.Brain``,
``bro.be_wrong_less()`` marchent aussi). Les noms viennent de
``smolbrain/fr/names.py``, le dictionnaire en code. Les messages restent en
anglais ; seuls les noms qu'ils contiennent sont traduits.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import smolbrain
from smolbrain._version import __version__
from smolbrain.brain import Brain, ForgerAndDetective
from smolbrain.core import Numbers
from smolbrain.data import Dataset, Text
from smolbrain.fr import datasets
from smolbrain.fr.errors import (
    AlerteDonneesInjustes,
    AlerteParCoeur,
    AlertePasDeProgres,
    AlertePasGarde,
    AlerteTropLent,
    AlerteTropLong,
    ErreurAbandon,
    ErreurDonneesPourries,
    ErreurIntrouvable,
    ErreurMauvaiseChose,
    ErreurMauvaiseForme,
    ErreurMauvaisFichier,
    ErreurMauvaisJuge,
    ErreurPasDeDonnees,
    ErreurPasDeGpu,
    ErreurPasDeReponse,
    ErreurRienABlamer,
    ErreurTropGros,
)
from smolbrain.fr.names import CLASSES, DIRECT, FONCTIONS
from smolbrain.fr.translation import attach_methods, en_francais
from smolbrain.layers import Layer
from smolbrain.llm import Blabber, Chopper
from smolbrain.training import History

# The French methods go on the English classes: a brain from sb.ouvrir() or
# sb.invoquer() is an English brain, and it speaks French too.
attach_methods(
    [Numbers, Layer, Brain, ForgerAndDetective, Blabber, Dataset, Text, Chopper, History]
)


class _Twin(type):
    """A French class is also its English twin: ``isinstance(sb.Brain(), sb.Cerveau)``."""

    def __instancecheck__(cls, thing: object) -> bool:
        english = cls.__dict__.get("_english")
        if english is not None:
            return isinstance(thing, english)
        return super().__instancecheck__(thing)


def _french_class(english: type, name: str) -> type:
    """``english``, whose settings can be given in French: ``Bavard(taille="minuscule")``."""

    def __init__(self: Any, *args: Any, **settings: Any) -> None:  # noqa: N807
        init: Callable[..., None] = english.__init__  # type: ignore[misc]
        en_francais(init, name)(self, *args, **settings)

    made = _Twin(
        name,
        (english,),
        {
            "__init__": __init__,
            "__doc__": f"``{english.__name__}``, en français.\n\n{english.__doc__ or ''}",
            "__module__": __name__,
            "_english": english,
        },
    )
    return made


class Couche(Layer):
    """Une couche à toi : écris ``reflechir(self, x)`` (``think``).

    >>> class Doubleur(sb.Couche):
    ...     def reflechir(self, x):
    ...         return x * 2
    """

    def think(self, x: Numbers) -> Numbers:
        return self.reflechir(x)

    def reflechir(self, x: Numbers) -> Numbers:
        """Ce que la couche fait à ce qui entre. Chaque couche écrit la sienne."""
        raise ErreurMauvaiseChose(
            f"{type(self).__name__} ne sait pas encore réfléchir.",
            try_this="donne-lui une méthode reflechir(self, x).",
        )

    def get_to_know(self, inputs: Numbers) -> None:
        self.faire_connaissance(inputs)

    def faire_connaissance(self, entrees: Numbers) -> None:
        """Appelée une fois, avec les premières entrées : pour créer ses poids à la bonne taille."""
        Layer.get_to_know(self, entrees)


Cerveau = _french_class(Brain, "Cerveau")
Bavard = _french_class(Blabber, "Bavard")

_made: dict[str, Any] = {"Cerveau": Cerveau, "Bavard": Bavard, "Couche": Couche}
for _french, _english in CLASSES.items():
    _made.setdefault(_french, getattr(smolbrain, _english))
for _french, _english in FONCTIONS.items():
    _function = getattr(smolbrain, _english)
    _made[_french] = _function if _french in DIRECT else en_francais(_function, _french)
globals().update(_made)


def __getattr__(name: str) -> Any:
    """Les noms anglais marchent aussi : ``sb.Brain``, ``sb.be_wrong_less``."""
    try:
        return getattr(smolbrain, name)
    except AttributeError:
        raise AttributeError(
            f"smolbrain.fr has no {name!r}: neither a French name nor an English one. "
            "the French names are in docs/fr/reference/dictionnaire.md."
        ) from None


__all__ = [
    "AlerteDonneesInjustes",
    "AlerteParCoeur",
    "AlertePasDeProgres",
    "AlertePasGarde",
    "AlerteTropLent",
    "AlerteTropLong",
    "ErreurAbandon",
    "ErreurDonneesPourries",
    "ErreurIntrouvable",
    "ErreurMauvaisFichier",
    "ErreurMauvaisJuge",
    "ErreurMauvaiseChose",
    "ErreurMauvaiseForme",
    "ErreurPasDeDonnees",
    "ErreurPasDeGpu",
    "ErreurPasDeReponse",
    "ErreurRienABlamer",
    "ErreurTropGros",
    "__version__",
    "datasets",
    *sorted(_made),
]
