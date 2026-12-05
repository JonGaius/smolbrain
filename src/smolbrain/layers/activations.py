"""Activations: the bend after the sum.

A neuron adds up its inputs. Adding up is a straight-line operation, and
straight lines stacked on straight lines are still a straight line: without
something that bends, a hundred layers would be no smarter than one.

Activations are that bend. Each one is a small function applied to every number,
built only from operations of chapter 1, so autograd already knows how to blame
through them.
"""

from __future__ import annotations

import math

from smolbrain.core import Numbers

__all__ = [
    "gelu",
    "ignore_negatives",
    "into_percentages",
    "relu",
    "sigmoid",
    "silu",
    "smooth_ignore_negatives",
    "softmax",
    "squash01",
    "squash_both_ways",
    "swish",
    "tanh",
]


def ignore_negatives(x: Numbers) -> Numbers:
    """Replace negative numbers by 0. That's all.

    The most used activation: simple, fast, and it works. ``x > 0`` is 1 where x is
    positive and 0 elsewhere, so multiplying by it keeps the positives and zeroes
    the rest.

    (The ``+ 0.0`` is cosmetic: in computer math, -2 * 0 gives "-0.0". Adding 0.0
    turns it into a plain 0.0.)
    """
    return x * (x > 0) + 0.0


def smooth_ignore_negatives(x: Numbers) -> Numbers:
    """Like ``ignore_negatives``, but with a smooth bend instead of a sharp corner.

    Used in language models. (This is the usual tanh approximation of GELU.)
    """
    c = math.sqrt(2 / math.pi)
    return 0.5 * x * (1 + (c * (x + 0.044715 * x**3)).tanh())


def swish(x: Numbers) -> Numbers:
    """Each number, times ``squash01`` of itself: big ones pass, negative ones fade to 0.

    Almost the same curve as ``smooth_ignore_negatives``, and cheaper. The big
    language models of today (Llama, SmolLM...) use it in their neurons.
    """
    return x * squash01(x)


def squash01(x: Numbers) -> Numbers:
    """Squash every number between 0 and 1. Big numbers get close to 1, very negative ones to 0.

    Handy for yes/no answers: the result reads like a probability.
    (Written with tanh, which never overflows, instead of 1 / (1 + e^-x).)
    """
    return 0.5 * (1 + (x * 0.5).tanh())


def squash_both_ways(x: Numbers) -> Numbers:
    """Squash every number between -1 and 1."""
    return x.tanh()


def into_percentages(x: Numbers, axis: int = -1) -> Numbers:
    """Turn scores into percentages that add up to 100% (well, to 1).

    The biggest score gets the biggest share. Used to pick one answer among several.
    Subtracting the max first changes nothing to the result, but keeps exp() from
    overflowing on big scores.
    """
    exps = (x - x.max(axis=axis, keepdims=True)).exp()
    return exps / exps.sum(axis=axis, keepdims=True)


#: Serious alias of :func:`ignore_negatives`.
relu = ignore_negatives
#: Serious alias of :func:`smooth_ignore_negatives`.
gelu = smooth_ignore_negatives
#: Serious alias of :func:`swish` (the *sigmoid linear unit*).
silu = swish
#: Serious alias of :func:`squash01`.
sigmoid = squash01
#: Serious alias of :func:`squash_both_ways`.
tanh = squash_both_ways
#: Serious alias of :func:`into_percentages`.
softmax = into_percentages
