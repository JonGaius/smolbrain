"""Chapters 4, 6 and 7 -- Building a brain, checking it, keeping it.

The top floor: ``sb.Brain``, the API that reads like a book. Dictionary, section 2.
"""

from smolbrain.brain.brain import Brain, Model
from smolbrain.brain.duel import GAN, ForgerAndDetective, forger_and_detective
from smolbrain.brain.inputs import LooksAt, columns, image, sentences
from smolbrain.brain.keeping import Weight, keep_numbers, open_brain, open_numbers
from smolbrain.brain.outputs import (
    Answers,
    Itself,
    LessNoise,
    a_number,
    autoencoder,
    diffusion,
    itself,
    less_noise,
    next_word,
    one_of,
    some_of,
    yes_or_no,
)

__all__ = [
    "GAN",
    "Answers",
    "Brain",
    "ForgerAndDetective",
    "Itself",
    "LessNoise",
    "LooksAt",
    "Model",
    "Weight",
    "a_number",
    "autoencoder",
    "columns",
    "diffusion",
    "forger_and_detective",
    "image",
    "itself",
    "keep_numbers",
    "less_noise",
    "next_word",
    "one_of",
    "open_brain",
    "open_numbers",
    "sentences",
    "some_of",
    "yes_or_no",
]
