"""``thinking_block``: one transformer block, attention then neurons, with shortcuts.

The block every big language model stacks, dozens of times:

1. ``keep_it_steady``, then ``pay_attention``: each word takes what it needs
   from the others. With a shortcut around them.
2. ``keep_it_steady``, then neurons on each word **alone**: 4 times more neurons
   than numbers per word (``smooth_ignore_negatives``), then back to the same
   size. That's where each word thinks about what it took. With a shortcut too.

Attention moves information between words; the neurons work on it, word by word.
The shortcuts and ``keep_it_steady`` make it possible to stack many blocks.

Its serious name is a *transformer block* (pre-norm, as in GPT-2).

Dictionary, section 3.
"""

from __future__ import annotations

import math

from smolbrain.core import Numbers, random, zeros
from smolbrain.errors import WrongShapeError
from smolbrain.layers.activations import smooth_ignore_negatives
from smolbrain.layers.attention import PayAttention
from smolbrain.layers.base import Layer
from smolbrain.layers.embedding import _check_whole, as_words
from smolbrain.layers.normalization import KeepItSteady

__all__ = ["ThinkingBlock", "TransformerBlock", "thinking_block"]


class ThinkingBlock(Layer):
    """Attention, then neurons on each word. Make one with ``sb.thinking_block()``."""

    def __init__(self, heads: int = 1, *, wider: int = 4, only_looks_back: bool = False) -> None:
        _check_whole("thinking_block", heads=heads, wider=wider)
        self.heads = heads
        self.wider = wider
        self.only_looks_back = only_looks_back
        self.steady_before_looking = KeepItSteady()
        self.attention = PayAttention(heads, only_looks_back=only_looks_back)
        self.steady_before_thinking = KeepItSteady()
        #: The neurons on each word: size -> wider x size -> size.
        self.wide_weights: Numbers | None = None
        self.wide_biases: Numbers | None = None
        self.back_weights: Numbers | None = None
        self.back_biases: Numbers | None = None

    def _build(self, size: int) -> None:
        wide = self.wider * size
        self.wide_weights = Numbers(random(size, wide).data * math.sqrt(2 / size), blame_me=True)
        self.wide_biases = zeros(wide, blame_me=True)
        self.back_weights = Numbers(random(wide, size).data / math.sqrt(wide), blame_me=True)
        self.back_biases = zeros(size, blame_me=True)

    @property
    def size(self) -> int | None:
        """How many numbers each word has: known once built."""
        return None if self.wide_weights is None else self.wide_weights.shape[0]

    def think(self, x: Numbers) -> Numbers:
        x = as_words(x, "thinking_block")
        size = x.shape[-1]
        if self.wide_weights is None:
            self._build(size)
        elif size != self.size:
            raise WrongShapeError(
                f"this thinking_block was built for words of {self.size} numbers, but got {size}.",
                try_this="check the layer before this one",
            )
        assert self.wide_weights is not None
        assert self.wide_biases is not None
        assert self.back_weights is not None
        assert self.back_biases is not None
        x = x + self.attention(self.steady_before_looking(x))
        steady = self.steady_before_thinking(x)
        wide = smooth_ignore_negatives(steady @ self.wide_weights + self.wide_biases)
        return x + (wide @ self.back_weights + self.back_biases)

    def __repr__(self) -> str:
        size = f", size={self.size}" if self.size is not None else ""
        wider = f", wider={self.wider}" if self.wider != 4 else ""
        back = ", only_looks_back=True" if self.only_looks_back else ""
        return f"thinking_block(heads={self.heads}{wider}{back}{size})"


def thinking_block(
    heads: int = 1, *, wider: int = 4, only_looks_back: bool = False
) -> ThinkingBlock:
    """One transformer block: attention with ``heads`` heads, then neurons on each word.

    ``wider``: how many times more neurons than numbers per word, in the middle.
    ``only_looks_back=True``: its attention never looks at the words after (chapter 11).
    Its output has the same shape as its input, so blocks can be stacked.
    """
    return ThinkingBlock(heads, wider=wider, only_looks_back=only_looks_back)


#: Serious alias of :class:`ThinkingBlock`.
TransformerBlock = ThinkingBlock
