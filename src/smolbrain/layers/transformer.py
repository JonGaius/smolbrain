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
from smolbrain.layers.activations import smooth_ignore_negatives, swish
from smolbrain.layers.attention import PayAttention
from smolbrain.layers.base import Layer
from smolbrain.layers.embedding import _check_whole, as_words
from smolbrain.layers.normalization import KeepItSteady

__all__ = ["ThinkingBlock", "TransformerBlock", "thinking_block"]


class ThinkingBlock(Layer):
    """Attention, then neurons on each word. Make one with ``sb.thinking_block()``."""

    def __init__(
        self,
        heads: int = 1,
        *,
        wider: int = 4,
        only_looks_back: bool = False,
        middle: int | None = None,
        gated: bool = False,
        share_labels: int | None = None,
        spins: bool = False,
        spin_speed: float = 10_000.0,
        center: bool = True,
        biases: bool = True,
    ) -> None:
        _check_whole("thinking_block", heads=heads, wider=wider)
        if middle is not None:
            _check_whole("thinking_block", middle=middle)
        self.heads = heads
        self.wider = wider
        #: How many neurons in the middle: ``wider`` x the numbers per word, if not given.
        self.middle = middle
        #: True: half of the middle neurons open or close a gate on the other half.
        self.gated = gated
        self.only_looks_back = only_looks_back
        self.center = center
        self.with_biases = biases
        self.steady_before_looking = KeepItSteady(center=center)
        self.attention = PayAttention(
            heads,
            only_looks_back=only_looks_back,
            share_labels=share_labels,
            spins=spins,
            spin_speed=spin_speed,
            biases=biases,
        )
        self.steady_before_thinking = KeepItSteady(center=center)
        #: The neurons on each word: size -> middle -> size.
        self.wide_weights: Numbers | None = None
        self.wide_biases: Numbers | None = None
        #: With ``gated=True``: the gate's neurons, (size, middle).
        self.gate_weights: Numbers | None = None
        self.back_weights: Numbers | None = None
        self.back_biases: Numbers | None = None
        #: Small changes learned on top of the tables (chapter 12, LoRA).
        self.little_changes: dict[str, Layer] = {}

    def _build(self, size: int) -> None:
        wide = self.middle or self.wider * size
        self.wide_weights = Numbers(random(size, wide).data * math.sqrt(2 / size), blame_me=True)
        if self.gated:
            self.gate_weights = Numbers(random(size, wide).data / math.sqrt(size), blame_me=True)
        self.back_weights = Numbers(random(wide, size).data / math.sqrt(wide), blame_me=True)
        if self.with_biases:
            self.wide_biases = zeros(wide, blame_me=True)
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
        x = x + self.attention(self.steady_before_looking(x))
        steady = self.steady_before_thinking(x)
        wide = self.times_table(steady, "wide_weights")
        if self.wide_biases is not None:
            wide = wide + self.wide_biases
        if self.gated:
            # The gate decides, for each middle neuron, how much of it gets through.
            wide = swish(self.times_table(steady, "gate_weights")) * wide
        else:
            wide = smooth_ignore_negatives(wide)
        back = self.times_table(wide, "back_weights")
        return x + (back if self.back_biases is None else back + self.back_biases)

    def times_table(self, x: Numbers, name: str) -> Numbers:
        """``x @`` the table called ``name``, plus its little change if it learned one."""
        out: Numbers = x @ getattr(self, name)
        change = self.little_changes.get(name)
        return out if change is None else out + change(x)

    def __repr__(self) -> str:
        size = f", size={self.size}" if self.size is not None else ""
        wider = f", wider={self.wider}" if self.wider != 4 and self.middle is None else ""
        middle = f", middle={self.middle}" if self.middle is not None else ""
        gated = ", gated=True" if self.gated else ""
        back = ", only_looks_back=True" if self.only_looks_back else ""
        share = (
            f", share_labels={self.attention.share_labels}" if self.attention.share_labels else ""
        )
        spins = ", spins=True" if self.attention.spins else ""
        return f"thinking_block(heads={self.heads}{wider}{middle}{gated}{back}{share}{spins}{size})"


def thinking_block(
    heads: int = 1,
    *,
    wider: int = 4,
    only_looks_back: bool = False,
    middle: int | None = None,
    gated: bool = False,
    share_labels: int | None = None,
    spins: bool = False,
    spin_speed: float = 10_000.0,
    center: bool = True,
    biases: bool = True,
) -> ThinkingBlock:
    """One transformer block: attention with ``heads`` heads, then neurons on each word.

    ``wider``: how many times more neurons than numbers per word, in the middle.
    ``only_looks_back=True``: its attention never looks at the words after (chapter 11).
    Its output has the same shape as its input, so blocks can be stacked.

    Chapter 12, what real language models add:

    - ``middle=1536``: exactly how many neurons in the middle (instead of ``wider``);
    - ``gated=True``: a second set of middle neurons, through ``swish``, multiplies
      the first one: a gate that lets each of them through, or not (*SwiGLU*);
    - ``share_labels``, ``spins``, ``spin_speed``: given to its ``pay_attention``;
    - ``center=False``: its ``keep_it_steady`` only divide by the size (RMSNorm);
    - ``biases=False``: no biases anywhere.
    """
    return ThinkingBlock(
        heads,
        wider=wider,
        only_looks_back=only_looks_back,
        middle=middle,
        gated=gated,
        share_labels=share_labels,
        spins=spins,
        spin_speed=spin_speed,
        center=center,
        biases=biases,
    )


#: Serious alias of :class:`ThinkingBlock`.
TransformerBlock = ThinkingBlock
