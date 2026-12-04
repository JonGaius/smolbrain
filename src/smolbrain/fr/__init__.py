"""smolbrain, en français.

    >>> import smolbrain.fr as sb

Une couche de traduction par-dessus l'API anglaise : les deux appellent
exactement le même code et peuvent être mélangées. Voir
``docs/dictionary/fr.md``.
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
    ErreurMauvaiseForme,
    ErreurMauvaisJuge,
    ErreurPasDeDonnees,
    ErreurPasDeGpu,
    ErreurPasDeReponse,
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
    "ErreurMauvaiseForme",
    "ErreurPasDeDonnees",
    "ErreurPasDeGpu",
    "ErreurPasDeReponse",
    "ErreurTropGros",
    "__version__",
]
