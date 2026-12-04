"""Chapter 6 -- Checking the brain's work. Dictionary, section 8."""

from smolbrain.observe.explain import Diary
from smolbrain.observe.metrics import Confusion, HowSure, Proof, prove_choices, prove_numbers
from smolbrain.observe.plots import progress_chart, progress_picture
from smolbrain.observe.saliency import blame_map, draw_blame, what_mattered

__all__ = [
    "Confusion",
    "Diary",
    "HowSure",
    "Proof",
    "blame_map",
    "draw_blame",
    "progress_chart",
    "progress_picture",
    "prove_choices",
    "prove_numbers",
    "what_mattered",
]
