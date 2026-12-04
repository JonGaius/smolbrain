"""``remembers_order``: reads a sentence one word at a time, and keeps a summary.

Neurons look at everything at once. This layer reads like you do: the first word,
then the second, then the third. It keeps a small *memory*, ``size`` numbers. At
each word, the new memory is made from the old memory and the new word:

    memory = squash_both_ways(word @ weights_in + memory @ weights_back + biases)

The same weights are used at every word: what it learns about reading "cat" first
works for "cat" anywhere. At the end, the memory is a summary of the sentence,
**in order**: "the cat saw the dog" and "the dog saw the cat" leave different
memories.

The catch: every word squashes the memory a little more. After 15 words, what
came first is faint. ``kind="gru"`` (the default) adds two *gates*, learned too:

- the **keep gate** decides, number by number, how much of the old memory to keep
  as it is, instead of replacing it. Kept numbers aren't squashed again.
- the **forget gate** decides how much of the old memory to use to make the new one.

Its serious name is a *recurrent network* (``RNN``), and with the gates, a *GRU*
(gated recurrent unit, Cho et al., 2014). ``LSTM`` is an older, bigger cousin of
the GRU, with the same idea.

Dictionary, section 3.
"""

from __future__ import annotations

import math

from smolbrain.core import Numbers, random, stack, zeros
from smolbrain.errors import WrongShapeError
from smolbrain.layers.activations import squash01
from smolbrain.layers.base import Layer
from smolbrain.layers.embedding import _check_whole, as_words

__all__ = ["GRU", "RNN", "RemembersOrder", "remembers_order"]

#: The kinds of memory, and how many blocks of weights each one needs.
KINDS = {"simple": 1, "gru": 3}


class RemembersOrder(Layer):
    """Reads each sentence in order, keeping ``size`` numbers of memory.

    Make one with ``sb.remembers_order()``.
    """

    def __init__(self, size: int, *, kind: str = "gru", every_step: bool = False) -> None:
        _check_whole("remembers_order", size=size)
        if kind not in KINDS:
            raise WrongShapeError(
                f'remembers_order() has two kinds: "simple" and "gru". got {kind!r}.',
                try_this='kind="gru" (the default) remembers longer, kind="simple" is plainer',
            )
        self.size = size
        self.kind = kind
        self.every_step = every_step
        blocks = KINDS[kind] * size
        #: From each word to the memory: shape (numbers per word, blocks).
        self.weights_in: Numbers | None = None
        #: From the old memory to the new one: shape (size, blocks).
        self.weights_back: Numbers | None = None
        self.biases: Numbers | None = None
        self._blocks = blocks

    def _build(self, inputs: int) -> None:
        self.weights_in = Numbers(
            random(inputs, self._blocks).data / math.sqrt(inputs), blame_me=True
        )
        self.weights_back = Numbers(
            random(self.size, self._blocks).data / math.sqrt(self.size), blame_me=True
        )
        self.biases = zeros(self._blocks, blame_me=True)

    @property
    def inputs(self) -> int | None:
        """How many numbers each word has: known once built."""
        return None if self.weights_in is None else self.weights_in.shape[0]

    def think(self, x: Numbers) -> Numbers:
        x = as_words(x, "remembers_order")
        examples, words, inputs = x.shape
        if self.weights_in is None:
            self._build(inputs)
        elif inputs != self.inputs:
            raise WrongShapeError(
                f"this remembers_order was built for words of {self.inputs} numbers, "
                f"but got {inputs}.",
                try_this="check the layer before this one",
            )
        assert self.weights_in is not None
        assert self.weights_back is not None
        assert self.biases is not None

        # What each word brings is the same whatever the memory: compute it for every
        # word at once, before reading. Only the memory part is done word by word.
        brought = x @ self.weights_in + self.biases
        memory = zeros(examples, self.size)
        memories = []
        for word in range(words):
            memory = self._step(brought[:, word], memory)
            memories.append(memory)
        return stack(memories, axis=1) if self.every_step else memory

    def _step(self, brought: Numbers, memory: Numbers) -> Numbers:
        assert self.weights_back is not None
        back = memory @ self.weights_back
        if self.kind == "simple":
            return (brought + back).tanh()
        size = self.size
        keep = squash01(brought[:, :size] + back[:, :size])
        use = squash01(brought[:, size : 2 * size] + back[:, size : 2 * size])
        new = (brought[:, 2 * size :] + use * back[:, 2 * size :]).tanh()
        return keep * memory + (1 - keep) * new

    def __repr__(self) -> str:
        extras = ""
        if self.kind != "gru":
            extras += f', kind="{self.kind}"'
        if self.every_step:
            extras += ", every_step=True"
        if self.inputs is not None:
            extras += f", inputs={self.inputs}"
        return f"remembers_order({self.size}{extras})"


def remembers_order(size: int, *, kind: str = "gru", every_step: bool = False) -> RemembersOrder:
    """A layer that reads each sentence word by word, with ``size`` numbers of memory.

    - ``kind``: ``"gru"`` (the default) has gates and remembers longer; ``"simple"``
      is the plain one, easier to read.
    - ``every_step``: give the memory after every word, (examples, words, size),
      instead of only the last one. For another layer that reads words after it.
    """
    return RemembersOrder(size, kind=kind, every_step=every_step)


#: Serious alias of :class:`RemembersOrder`, with ``kind="simple"`` (as in PyTorch and Keras).
def RNN(size: int, *, every_step: bool = False) -> RemembersOrder:  # noqa: N802
    """``sb.remembers_order(size, kind="simple")``."""
    return RemembersOrder(size, kind="simple", every_step=every_step)


#: Serious alias of :class:`RemembersOrder` (as in PyTorch and Keras).
GRU = RemembersOrder
