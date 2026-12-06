"""Erreurs et alertes en français.

Chaque classe hérite de sa jumelle anglaise : ``except WrongShapeError``
attrape aussi ``ErreurMauvaiseForme``.
"""

from __future__ import annotations

from smolbrain.errors import (
    BadDataError,
    BadFileError,
    GaveUpError,
    MemorizedItWarning,
    NoAnswerError,
    NoDataError,
    NoGpuError,
    NotFoundError,
    NothingToBlameError,
    NotKeptWarning,
    NotLearningWarning,
    SmolbrainError,
    TooBigError,
    TooMuchChoppingWarning,
    TooSlowWarning,
    UnfairDataWarning,
    WrongJudgeError,
    WrongShapeError,
    WrongThingError,
)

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
]

# ---------------------------------------------------------------- erreurs


class ErreurMauvaiseForme(WrongShapeError):
    """L'entrée n'a pas la forme attendue."""


class ErreurTropGros(TooBigError):
    """Le modèle ou le batch ne tient pas en mémoire."""


class ErreurAbandon(GaveUpError):
    """Les nombres ont explosé pendant l'entraînement."""


class ErreurPasDeDonnees(NoDataError):
    """L'entraînement a été lancé sans données."""


class ErreurDonneesPourries(BadDataError):
    """Les données sont vides, contiennent des NaN ou sont corrompues."""


class ErreurPasDeReponse(NoAnswerError):
    """``repond()`` n'a jamais été appelé."""


class ErreurMauvaisJuge(WrongJudgeError):
    """La loss ne correspond pas au type de réponse."""


class ErreurPasDeGpu(NoGpuError):
    """Un GPU a été demandé mais aucun n'a été trouvé."""


class ErreurIntrouvable(NotFoundError):
    """Fichier, modèle ou dataset introuvable."""


class ErreurRienABlamer(NothingToBlameError):
    """``trouver_les_coupables()`` appelé alors qu'aucun nombre ne demandait à être blâmé."""


class ErreurMauvaiseChose(WrongThingError):
    """Une fonction a reçu la mauvaise sorte de chose : un nombre au lieu d'une couche, etc."""


class ErreurMauvaisFichier(BadFileError):
    """Un fichier qui n'est pas un ``.smol``, abîmé, ou trop récent."""


# ---------------------------------------------------------------- alertes


class AlerteParCoeur(MemorizedItWarning):
    """Overfitting : appris par cœur au lieu de comprendre."""


class AlertePasGarde(NotKeptWarning):
    """Quelque chose ne peut pas aller dans un ``.smol`` (ta propre fonction...)."""


class AlertePasDeProgres(NotLearningWarning):
    """La loss ne bouge plus depuis plusieurs rounds."""


class AlerteTropLent(TooSlowWarning):
    """Tourne sur le CPU alors qu'un matériel plus rapide est disponible."""


class AlerteDonneesInjustes(UnfairDataWarning):
    """Une classe domine les données."""


class AlerteTropLong(TooMuchChoppingWarning):
    """Le prompt dépasse la mémoire du modèle de langage."""


#: Each English error or warning, and its French twin.
TWINS: dict[type, type] = {
    cls.__mro__[1]: cls
    for cls in [
        ErreurMauvaiseForme, ErreurTropGros, ErreurAbandon, ErreurPasDeDonnees,
        ErreurDonneesPourries, ErreurPasDeReponse, ErreurMauvaisJuge, ErreurPasDeGpu,
        ErreurIntrouvable, ErreurRienABlamer, ErreurMauvaiseChose, ErreurMauvaisFichier,
        AlerteParCoeur, AlertePasGarde, AlertePasDeProgres, AlerteTropLent,
        AlerteDonneesInjustes, AlerteTropLong,
    ]
}  # fmt: skip

for _twin in TWINS.values():
    if issubclass(_twin, SmolbrainError):
        _twin.try_word = "essaie "  # French puts a space before the colon
