"""Chapter 4 -- Building a brain.

The top floor: ``sb.Brain``, the API that reads like a book. Dictionary, section 2.
"""

from smolbrain.brain.brain import Brain, Model
from smolbrain.brain.inputs import LooksAt, columns, image
from smolbrain.brain.outputs import Answers, a_number, one_of, some_of, yes_or_no

__all__ = [
    "Answers",
    "Brain",
    "LooksAt",
    "Model",
    "a_number",
    "columns",
    "image",
    "one_of",
    "some_of",
    "yes_or_no",
]
