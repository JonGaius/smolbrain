"""Chapter 1 -- Your brain is just numbers.

The bottom floor: tensors (``sb.numbers``) and autograd (``find_who_to_blame``).
Dictionary, section 1.
"""

from smolbrain.core.autograd import no_blame, no_grad
from smolbrain.core.creation import numbers, ones, randn, random, same_luck, seed, tensor, zeros
from smolbrain.core.tensor import Numbers, stack

__all__ = [
    "Numbers",
    "no_blame",
    "no_grad",
    "numbers",
    "ones",
    "randn",
    "random",
    "same_luck",
    "seed",
    "stack",
    "tensor",
    "zeros",
]
