"""Les datasets intégrés, en français : ``sb.datasets.chiffres()``...

Les mêmes que ``smolbrain.datasets``, plus Molière, qui est aussi en anglais
(``sb.datasets.moliere()``) puisqu'il a le même nom dans les deux langues.
"""

from __future__ import annotations

from typing import Any

from smolbrain.data import datasets as _english
from smolbrain.fr.names import DATASETS
from smolbrain.fr.translation import en_francais

_made: dict[str, Any] = {
    french: en_francais(getattr(_english, english), french) for french, english in DATASETS.items()
}
globals().update(_made)

__all__ = sorted(_made)


def __getattr__(name: str) -> Any:
    """Les noms anglais marchent aussi : ``sb.datasets.digits()``."""
    return getattr(_english, name)
