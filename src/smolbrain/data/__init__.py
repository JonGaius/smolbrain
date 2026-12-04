"""Chapter 5 -- What the brain learns from. Dictionary, section 4."""

from smolbrain.data import datasets
from smolbrain.data.dataset import Dataset, from_lists, shuffle, split
from smolbrain.data.loaders import from_csv, read_csv
from smolbrain.data.peek import head, peek

__all__ = [
    "Dataset",
    "datasets",
    "from_csv",
    "from_lists",
    "head",
    "peek",
    "read_csv",
    "shuffle",
    "split",
]
