"""Chapters 4, 6 and 7 -- Building a brain, checking it, keeping it.

The top floor: ``sb.Brain``, the API that reads like a book. Dictionary, section 2.
"""

from smolbrain.brain.brain import Brain, Model
from smolbrain.brain.inputs import LooksAt, columns, image, sentences
from smolbrain.brain.keeping import Weight, keep_numbers, open_brain, open_numbers
from smolbrain.brain.outputs import Answers, a_number, next_word, one_of, some_of, yes_or_no

__all__ = [
    "Answers",
    "Brain",
    "LooksAt",
    "Model",
    "Weight",
    "a_number",
    "columns",
    "image",
    "keep_numbers",
    "next_word",
    "one_of",
    "open_brain",
    "open_numbers",
    "sentences",
    "some_of",
    "yes_or_no",
]
