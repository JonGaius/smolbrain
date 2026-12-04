"""Doing more with less (chapter 9). The heart of smolbrain.

Dictionary, section 6.
"""

from smolbrain.efficiency.budget import Budget, thinking_memory
from smolbrain.efficiency.quantization import (
    BITS,
    Squeezed,
    squeeze_layer,
    squeeze_numbers,
    squeezed_bytes,
)

__all__ = [
    "BITS",
    "Budget",
    "Squeezed",
    "squeeze_layer",
    "squeeze_numbers",
    "squeezed_bytes",
    "thinking_memory",
]
