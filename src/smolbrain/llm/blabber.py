"""``Blabber``: a small language model, like GPT, built from smolbrain's own layers.

A language model does one thing: it reads some text, and guesses the piece that
comes next. That's all. Then, to write, it guesses a piece, adds it to the text,
and guesses again. And again.

Inside, nothing new since chapter 10:

1. ``word_to_numbers``: each piece of text becomes a list of numbers;
2. ``position_tag``: plus a list of numbers for its place;
3. ``thinking_block``\\ s, with ``only_looks_back=True``: each piece takes what it
   needs from the pieces **before** it, never after (they aren't written yet);
4. ``keep_it_steady``, then one neuron per piece it knows: the scores of each
   possible next piece.

It learns from a whole text, cut into *windows* of ``context`` pieces. In one
window, it guesses the next piece at every place at once: after "T", after
"To", after "To ", after "To b"... 64 guesses for a window of 64.

Its serious name is a *decoder-only transformer*: GPT-2, in miniature.

Dictionary, section 10.
"""

from __future__ import annotations

from typing import Any

from smolbrain.brain import Brain
from smolbrain.brain.inputs import LooksAt
from smolbrain.brain.keeping import BRAIN_KINDS
from smolbrain.brain.outputs import next_word
from smolbrain.core import Numbers, no_blame, zeros
from smolbrain.data import Dataset, Text
from smolbrain.efficiency import Budget
from smolbrain.errors import BadDataError, NoDataError, WrongShapeError, WrongThingError
from smolbrain.layers import (
    Neurons,
    PositionTag,
    keep_it_steady,
    position_tag,
    thinking_block,
    word_to_numbers,
)
from smolbrain.llm.generation import make_stuff_up, sureness_of_next
from smolbrain.llm.tokenizer import Chopper, make_chopper
from smolbrain.observe import HowSure
from smolbrain.training import History
from smolbrain.training import how_wrong as judge_layer
from smolbrain.training.losses import surprise

__all__ = ["GPT", "SIZES", "Blabber"]

#: The sizes of Blabber: numbers per piece, thinking blocks, attention heads.
SIZES: dict[str, tuple[int, int, int]] = {
    "tiny": (32, 2, 2),
    "small": (64, 4, 4),
    "medium": (128, 6, 4),
}

#: A Blabber learns in bites of this many windows.
BITE = 32


class Blabber(Brain):
    """A small language model. Make one with ``sb.Blabber("name")``."""

    def __init__(
        self,
        name: str = "blabber",
        *,
        size: str = "tiny",
        context: int = 64,
        chopper: Chopper | None = None,
    ) -> None:
        super().__init__(name)
        if size not in SIZES:
            raise BadDataError(
                f'there is no Blabber of size "{size}".',
                try_this="size=" + ", ".join(f'"{known}"' for known in SIZES),
            )
        if not isinstance(context, int) or isinstance(context, bool) or context < 2:
            raise BadDataError(
                f"context is how many pieces it reads at once, at least 2. got {context!r}.",
                try_this="context=64",
            )
        #: Its size: "tiny", "small" or "medium".
        self.how_big = size
        #: How many pieces of text it reads at once, at most.
        self.context = context
        #: How it cuts text into pieces. Made from the text, if not given.
        self.chopper: Chopper | None = None
        numbers, blocks, heads = SIZES[size]
        self.thinks_with(
            word_to_numbers(numbers),
            position_tag(),
            *(thinking_block(heads, only_looks_back=True) for _ in range(blocks)),
            keep_it_steady(),
        )
        self.diary.write(
            "size",
            f'it is a "{size}" Blabber: {numbers} numbers per piece, {blocks} thinking blocks '
            f"of {heads} heads, reading {context} pieces at once. you said so.",
        )
        if chopper is not None:
            self.uses_chopper(chopper)

    # ------------------------------------------------------------ its pieces

    def uses_chopper(self, chopper: Chopper) -> None:
        """Cut text with ``chopper`` (from ``sb.make_chopper``). Before it learns anything."""
        if not isinstance(chopper, Chopper):
            raise WrongThingError(
                f"uses_chopper() needs a chopper, got {type(chopper).__name__}.",
                try_this="bro.uses_chopper(sb.make_chopper(text, pieces=500))",
            )
        if self.chopper is not None and self.history.losses:
            raise WrongThingError(
                f'brain "{self.name}" already learned with its own pieces: a new chopper '
                "would change what every number means.",
                try_this="make a new sb.Blabber() for a new chopper",
            )
        self.chopper = chopper
        pieces = tuple(chopper.pieces)
        self.input = LooksAt((self.context,), f"text, {self.context} pieces at a time", pieces)
        self.output = next_word(pieces)
        self.answer_layer = Neurons(len(pieces), then=None)
        self.diary.write("chopper", f"it cuts text with a {chopper}.")

    def chop(self, text: str) -> list[str]:
        """The pieces of ``text``, as this brain cuts it."""
        return self._needs_chopper().chop(text)

    def unchop(self, pieces: list[str] | list[int]) -> str:
        """Pieces (or their numbers) glued back into text."""
        return self._needs_chopper().unchop(pieces)

    def count_pieces(self, text: str) -> int:
        """How many pieces ``text`` is, for this brain."""
        return self._needs_chopper().count_pieces(text)

    #: Serious aliases.
    tokenize = chop
    detokenize = unchop
    count_tokens = count_pieces

    # ------------------------------------------------------------ learning

    def here_is_stuff(self, data: object, *, quiet: bool = False) -> None:
        """The text to learn from: ``sb.datasets.shakespeare()``, ``sb.from_text(file)``.

        Without a chopper yet, it makes one from this text: one piece per letter.
        """
        self._stuff = self._windows(data, quiet=quiet)

    def be_wrong_less(  # type: ignore[override]
        self,
        text: object = None,
        *,
        times: int = 1,
        step: float | None = None,
        carefully: bool = False,
        bite_size: int | None = None,
        check_with: object = None,
        quiet: bool = False,
    ) -> History:
        """Learn to guess the next piece, ``times`` times through the whole text.

        The text comes from ``here_is_stuff()``, or is given here. ``check_with``:
        another text, not learned from, measured after each round.
        """
        data = None if text is None else self._windows(text, quiet=quiet)
        check = None if check_with is None else self._windows(check_with, quiet=True)
        history = super().be_wrong_less(
            data,
            times=times,
            step=step,
            carefully=carefully,
            bite_size=bite_size or BITE,
            check_with=check,
            quiet=quiet,
        )
        if bite_size is None:
            self.diary.write(
                "bites", f"it learns in bites of {BITE} windows: a Blabber always does."
            )
        return history

    def how_wrong(self, text: object = None, answers: object = None) -> float:
        """How surprised it is by the pieces of ``text``, on average. Lower is better.

        A brain guessing at random among N pieces scores log(N): 4.2 for 65 letters.
        """
        if answers is not None:
            raise WrongThingError(
                "a Blabber's answers are in the text itself: each piece is the answer for "
                "the pieces before it.",
                try_this="bro.how_wrong(text)",
            )
        data = self._stuff if text is None else self._windows(text, quiet=True)
        if data is None:
            raise NoDataError(
                "how_wrong... on what? the brain has no text.",
                try_this="bro.how_wrong(text), or bro.here_is_stuff(text) first",
            )
        output = self._needs_answers()
        total, count = 0.0, len(data)
        for start in range(0, count, BITE):
            inputs = data.inputs[start : start + BITE]
            answers_now = output.prepare(data.answers[start : start + BITE])
            total += judge_layer(self, inputs, answers_now, judged_by=surprise) * inputs.shape[0]
        return total / count

    def budget(
        self, text: object = None, *, bite_size: int | None = None, quiet: bool = False
    ) -> Budget:
        """How much memory learning will take, before it starts (chapter 9)."""
        data = None if text is None else self._windows(text, quiet=True)
        self._needs_chopper()
        return super().budget(data, bite_size=bite_size or BITE, quiet=quiet)

    def prove_it(self, data: object, *, quiet: bool = False) -> Any:
        """Not for a Blabber: there is no "right answer" to writing."""
        raise WrongThingError(
            "a Blabber has no right answers to be checked against: it writes.",
            try_this="bro.how_wrong(text) on a text it didn't learn from, "
            'and read what it writes: bro.make_stuff_up("ROMEO:")',
        )

    # ------------------------------------------------------------ writing

    def make_stuff_up(
        self,
        prompt: str = "\n",
        *,
        max_pieces: int = 200,
        weirdness: float = 1.0,
        stop_at: str | None = None,
        live: bool = False,
    ) -> str:
        """Write: the ``prompt``, then up to ``max_pieces`` more pieces, one at a time.

        - ``weirdness``: 1 picks each piece as often as the brain thinks it comes
          next. Lower is safer and duller; 0 always picks the most likely one.
          Higher is wilder.
        - ``stop_at``: stop as soon as this text is written (``"\\n\\n"``).
        - ``live=True``: print the pieces as they come.

        Returns the whole text, prompt included.
        """
        self._needs_chopper()
        return make_stuff_up(
            self, prompt, max_pieces=max_pieces, weirdness=weirdness, stop_at=stop_at, live=live
        )

    def generate(
        self,
        prompt: str = "\n",
        *,
        max_tokens: int = 200,
        temperature: float = 1.0,
        stop: str | None = None,
        stream: bool = False,
    ) -> str:
        """Serious alias of :meth:`make_stuff_up`, with the usual names."""
        return self.make_stuff_up(
            prompt, max_pieces=max_tokens, weirdness=temperature, stop_at=stop, live=stream
        )

    def guess(self, x: object) -> Any:
        """The piece most likely to come next after the text ``x``."""
        return self.make_stuff_up(_text(x), max_pieces=1, weirdness=0)[len(_text(x)) :]

    predict = guess

    def how_sure(self, x: object, count: int = 5) -> HowSure:
        """The ``count`` likeliest pieces to come next after the text ``x``, with their chances."""
        self._needs_chopper()
        return sureness_of_next(self, _text(x), count)

    predict_proba = how_sure

    # ------------------------------------------------------------ inside

    def _windows(self, data: object, *, quiet: bool) -> Dataset:
        """The text, cut into pieces, then into windows of ``context`` pieces.

        The answers of a window are the same pieces, one place later: after
        each piece, the piece that comes next.
        """
        text = _as_text(data)
        if self.chopper is None:
            self.uses_chopper(make_chopper(text))
            if not quiet:
                print(
                    f'brain "{self.name}" cuts text into {len(self._needs_chopper()):,} pieces, '
                    f"one per letter (from the {text.name} text)"
                )
        numbers = self._needs_chopper().numbers(text.text)
        windows = (len(numbers) - 1) // self.context
        if windows < 1:
            raise BadDataError(
                f'"{text.name}" is {len(numbers):,} pieces: too short for even one window of '
                f"{self.context} pieces, and the one after.",
                try_this=f"more text, or a smaller context= (now {self.context})",
            )
        size = windows * self.context
        inputs = Numbers(numbers[:size]).reshape(windows, self.context)
        answers = Numbers(numbers[1 : size + 1]).reshape(windows, self.context)
        return Dataset(inputs, answers, name=text.name, vocabulary=self._needs_chopper().pieces)

    def _needs_chopper(self) -> Chopper:
        if self.chopper is None:
            raise NoDataError(
                f'brain "{self.name}" doesn\'t know how to cut text yet: it has no chopper.',
                try_this="bro.here_is_stuff(text) makes one from the text, "
                "or bro.uses_chopper(sb.make_chopper(text, pieces=500))",
            )
        return self.chopper

    def _read(self, x: object) -> Numbers:
        if isinstance(x, str):
            numbers = self._needs_chopper().numbers(x)[-self.context :]
            return Numbers([numbers])
        return super()._read(x)

    def _check_examples(self, x: Numbers) -> None:
        if len(x.shape) != 2 or not 1 <= x.shape[1] <= self.context:
            raise WrongShapeError(
                f'brain "{self.name}" reads up to {self.context} pieces at once, '
                f"one row per text: got shape {x.shape}.",
                try_this='give it text: bro.guess("To be, or not")',
            )
        self._seen_shape = (self.context,)

    def _built(self) -> None:
        """Build every layer with a whole window, before writing with a shorter one."""
        tags = [layer for layer in self.layers if isinstance(layer, PositionTag)]
        if (
            any(tag.weights is None for tag in tags)
            or self.answer_layer is None
            or (self.answer_layer.weights is None)
        ):
            with no_blame():
                self.think(zeros(1, self.context))

    def _own_recipe(self) -> dict[str, Any]:
        chopper = self._needs_chopper()
        return {
            "brain_kind": "blabber",
            "size": self.how_big,
            "context": self.context,
            "chopper": {"pieces": chopper.pieces, "glued": [list(p) for p in chopper.glued]},
        }

    def __repr__(self) -> str:
        pieces = f", {len(self.chopper):,} pieces" if self.chopper is not None else ""
        return (
            f'Blabber("{self.name}": {self.how_big}, reads {self.context} pieces at once{pieces})'
        )


#: Serious alias of :class:`Blabber`.
GPT = Blabber


def _from_recipe(recipe: dict[str, Any]) -> Brain:
    found = recipe["chopper"]
    chopper = Chopper(found["pieces"], [tuple(pair) for pair in found["glued"]])
    return Blabber(recipe["name"], size=recipe["size"], context=recipe["context"], chopper=chopper)


BRAIN_KINDS["blabber"] = _from_recipe


def _as_text(data: object) -> Text:
    if isinstance(data, Text):
        return data
    if isinstance(data, str) and data:
        return Text(data)
    raise WrongThingError(
        f"a Blabber learns from text, got {type(data).__name__}.",
        try_this="sb.datasets.shakespeare(), sb.from_text(file), or a string",
    )


def _text(x: object) -> str:
    if isinstance(x, str):
        return x
    raise WrongThingError(
        f"a Blabber reads text, got {type(x).__name__}.",
        try_this='bro.guess("To be, or not")',
    )
