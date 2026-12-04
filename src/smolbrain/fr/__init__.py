"""smolbrain, en français.

    >>> import smolbrain.fr as sb

Une couche de traduction par-dessus l'API anglaise : les deux appellent
exactement le même code et peuvent être mélangées. Voir
``docs/fr/reference/dictionnaire.md``.
"""

from smolbrain._version import __version__
from smolbrain.fr.errors import (
    AlerteDonneesInjustes,
    AlerteParCoeur,
    AlertePasDeProgres,
    AlerteTropLent,
    AlerteTropLong,
    ErreurAbandon,
    ErreurDonneesPourries,
    ErreurIntrouvable,
    ErreurMauvaiseChose,
    ErreurMauvaiseForme,
    ErreurMauvaisJuge,
    ErreurPasDeDonnees,
    ErreurPasDeGpu,
    ErreurPasDeReponse,
    ErreurRienABlamer,
    ErreurTropGros,
)

__all__ = [
    "AlerteDonneesInjustes",
    "AlerteParCoeur",
    "AlertePasDeProgres",
    "AlerteTropLent",
    "AlerteTropLong",
    "ErreurAbandon",
    "ErreurDonneesPourries",
    "ErreurIntrouvable",
    "ErreurMauvaisJuge",
    "ErreurMauvaiseChose",
    "ErreurMauvaiseForme",
    "ErreurPasDeDonnees",
    "ErreurPasDeGpu",
    "ErreurPasDeReponse",
    "ErreurRienABlamer",
    "ErreurTropGros",
    "__version__",
]
