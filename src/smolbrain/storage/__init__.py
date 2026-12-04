"""Chapter 7 -- Keeping a brain around: the ``.smol`` file. Dictionary, section 11.

Only the file format lives here: numbers and words in, numbers and words out.
What goes into a brain's file (its recipe) is decided in :mod:`smolbrain.brain`.
"""

from smolbrain.storage.serialization import SmolFile, read_smol, write_smol

__all__ = ["SmolFile", "read_smol", "write_smol"]
