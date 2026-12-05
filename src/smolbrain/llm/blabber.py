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

from dataclasses import asdict, dataclass
from pathlib import Path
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
    Layer,
    Neurons,
    PositionTag,
    keep_it_steady,
    position_tag,
    thinking_block,
    word_to_numbers,
)
from smolbrain.llm import chat, lora
from smolbrain.llm.chat import ChatStyle
from smolbrain.llm.generation import make_stuff_up, sureness_of_next
from smolbrain.llm.tokenizer import Chopper, make_chopper
from smolbrain.observe import HowSure
from smolbrain.training import History
from smolbrain.training import how_wrong as judge_layer
from smolbrain.training.losses import surprise

__all__ = ["GPT", "SIZES", "Blabber", "Design"]


@dataclass(frozen=True)
class Design:
    """How a Blabber is built: its sizes, and the refinements of real models (chapter 12)."""

    #: Numbers per piece.
    numbers: int
    #: How many thinking blocks.
    blocks: int
    #: Attention heads in each block.
    heads: int
    #: Neurons in the middle of each block (``None``: 4 times ``numbers``).
    middle: int | None = None
    #: Neurons with a gate (SwiGLU).
    gated: bool = False
    #: Sets of labels shared by the heads (grouped-query attention).
    share_labels: int | None = None
    #: Rotary positions instead of a ``position_tag``.
    spins: bool = False
    spin_speed: float = 10_000.0
    #: False: ``keep_it_steady(center=False)`` (RMSNorm).
    center: bool = True
    biases: bool = True

    def layers(self) -> list[Layer]:
        """The layers of a Blabber built this way, without its answer layer."""
        made: list[Layer] = [word_to_numbers(self.numbers)]
        if not self.spins:
            made.append(position_tag())
        made += [
            thinking_block(
                self.heads,
                only_looks_back=True,
                middle=self.middle,
                gated=self.gated,
                share_labels=self.share_labels,
                spins=self.spins,
                spin_speed=self.spin_speed,
                center=self.center,
                biases=self.biases,
            )
            for _ in range(self.blocks)
        ]
        made.append(keep_it_steady(center=self.center))
        return made


#: The sizes of Blabber: numbers per piece, thinking blocks, attention heads.
SIZES: dict[str, Design] = {
    "tiny": Design(32, 2, 2),
    "small": Design(64, 4, 4),
    "medium": Design(128, 6, 4),
}

#: A Blabber learns in bites of this many windows.
BITE = 32
#: When it learns a bit more (LoRA): bites of this many windows, of this many pieces.
LITTLE_BITE = 4
WINDOW = 128
#: How weird a brain is, by default, in a conversation: a bit, not much.
TALKING_WEIRDNESS = 0.3


class Blabber(Brain):
    """A small language model. Make one with ``sb.Blabber("name")``."""

    def __init__(
        self,
        name: str = "blabber",
        *,
        size: str = "tiny",
        context: int = 64,
        chopper: Chopper | None = None,
        design: Design | None = None,
    ) -> None:
        super().__init__(name)
        if design is None and size not in SIZES:
            raise BadDataError(
                f'there is no Blabber of size "{size}".',
                try_this="size="
                + ", ".join(f'"{known}"' for known in SIZES)
                + ', or sb.summon("smollm2-135m") for one that already learned',
            )
        if not isinstance(context, int) or isinstance(context, bool) or context < 2:
            raise BadDataError(
                f"context is how many pieces it reads at once, at least 2. got {context!r}.",
                try_this="context=64",
            )
        #: Its size: "tiny", "small" or "medium", or the name of a summoned brain.
        self.how_big = size
        #: How it is built.
        self.design = design or SIZES[size]
        #: How many pieces of text it reads at once, at most.
        self.context = context
        #: How it cuts text into pieces. Made from the text, if not given.
        self.chopper: Chopper | None = None
        #: How its conversations are written, if it learned to chat (chapter 12).
        self.chat_style: ChatStyle | None = None
        #: Who it is told to be in a conversation: ``act_like()``.
        self.role: str | None = None
        self.thinks_with(*self.design.layers())
        if design is None:
            numbers, blocks, heads = self.design.numbers, self.design.blocks, self.design.heads
            self.diary.write(
                "size",
                f'it is a "{size}" Blabber: {numbers} numbers per piece, {blocks} thinking '
                f"blocks of {heads} heads, reading {context} pieces at once. you said so.",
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

    # ------------------------------------------------------------ talking (chapter 12)

    def act_like(self, role: str) -> None:
        """Who it should be in a conversation: ``act_like("a patient teacher")``.

        It becomes the first message of every conversation, the *system* one:
        "You are a patient teacher." A whole sentence is kept as it is.
        """
        if not isinstance(role, str) or not role.strip():
            raise BadDataError(
                f"act_like() needs who to be, in words. got {role!r}.",
                try_this='bro.act_like("a patient teacher")',
            )
        chat._needs_chat(self)
        role = role.strip()
        self.role = role if role[:1].isupper() else f"You are {role}."
        self.diary.write("role", f'it acts like this: "{self.role}" you said so.')

    #: Serious alias of :meth:`act_like`.
    system_prompt = act_like

    def talk_with(
        self,
        history: object,
        *,
        max_pieces: int = 300,
        weirdness: float = TALKING_WEIRDNESS,
        live: bool = False,
    ) -> str:
        """Its answer to a conversation: a question, or a list of messages.

        ``["Hi!", "Hello! How can I help?", "What is a neuron?"]``: you, then the
        brain, then you. Or ``[{"role": "user", "content": "Hi!"}, ...]``, the
        usual shape of chat APIs. When the conversation is too long for its
        ``context``, the oldest messages are left out.
        """
        chat._needs_chat(self)
        return chat.reply(
            self,
            chat.as_messages(history),
            max_pieces=max_pieces,
            weirdness=weirdness,
            live=live,
        )

    def talk(self, *, max_pieces: int = 300, weirdness: float = TALKING_WEIRDNESS) -> None:
        """Chat in the terminal. An empty line, or "bye", ends the conversation."""
        chat._needs_chat(self)
        print(f'talking with "{self.name}". an empty line, or "bye", to stop.')
        history: list[tuple[str, str]] = []
        while True:
            try:
                said = input("you: ").strip()
            except EOFError:
                print()
                break
            if not said or said.lower() in ("bye", "quit", "exit"):
                break
            history.append(("user", said))
            print(f"{self.name}: ", end="", flush=True)
            answer = chat.reply(
                self, history, max_pieces=max_pieces, weirdness=weirdness, live=True
            )
            history.append(("assistant", answer))

    def chat_with(self, history: object = None, **settings: Any) -> str | None:
        """Serious alias: ``chat()`` is :meth:`talk`, ``chat(messages)`` is :meth:`talk_with`."""
        if history is None:
            self.talk(**settings)
            return None
        return self.talk_with(history, **settings)

    def remember_up_to(self, pieces: int) -> None:
        """How many pieces it reads at once, at most: the length of its memory.

        A conversation longer than that loses its oldest messages. Longer is
        slower, and needs more memory (attention compares every piece with every
        other one).
        """
        if not isinstance(pieces, int) or isinstance(pieces, bool) or pieces < 2:
            raise BadDataError(
                f"remember_up_to() needs a number of pieces, at least 2. got {pieces!r}.",
                try_this="bro.remember_up_to(2048)",
            )
        tags = [layer for layer in self.layers if isinstance(layer, PositionTag)]
        places = [tag.weights.shape[0] for tag in tags if tag.weights is not None]
        if places and pieces > places[0]:
            raise BadDataError(
                f'brain "{self.name}" only learned {places[0]} places for its pieces '
                "(position_tag): it can't read more at once.",
                try_this=f"bro.remember_up_to({places[0]}) or less",
            )
        self.context = pieces
        if self.chopper is not None:
            self.input = LooksAt(
                (pieces,),
                f"text, {pieces} pieces at a time",
                self.input.vocabulary if self.input else None,
            )
        self.diary.write("context", f"it reads up to {pieces:,} pieces at once. you said so.")

    #: Serious alias of :meth:`remember_up_to`.
    context_length = remember_up_to

    # ------------------------------------------------------------ learning a bit more

    def learn_a_bit_more(
        self,
        text: object,
        *,
        times: int = 1,
        rank: int = 8,
        where: tuple[str, ...] = lora.WHERE,
        step: float | None = None,
        window: int | None = None,
        fit_in: str | int | None = None,
        check_with: object = None,
        quiet: bool = False,
    ) -> History:
        """Learn from ``text`` without touching what it already knows (LoRA).

        Its numbers stay frozen. Next to some of its tables (``where``: the
        questions and contents of each attention), it gets *little changes* of
        ``rank`` 8, and only they learn. See :mod:`smolbrain.llm.lora`.

        ``text``: a text, a folder of ``.txt`` and ``.md`` files, or, for a brain
        that chats, a list of ``(question, answer)`` pairs: it learns to answer like that.

        ``fit_in="100MB"``: squeeze its tables first, to fit in that memory (QLoRA).
        """
        window = window or min(WINDOW, self.context)
        if (
            not isinstance(window, int)
            or isinstance(window, bool)
            or not 2 <= window <= self.context
        ):
            raise BadDataError(
                f"window is how many pieces it learns from at once, from 2 to its context "
                f"({self.context}). got {window!r}.",
                try_this="window=128",
            )
        data = self._to_learn(text, window)
        check = None if check_with is None else self._to_learn(check_with, window)
        self._built()
        if fit_in is not None:
            self.fit_in(fit_in, quiet=quiet)
        everything = sum(n.size for n in self.what_it_knows().values())
        if not lora.little_changes_of(self):
            self.dont_touch()
            added = lora.add_little_changes(self, rank, tuple(where))
            changes = len(lora.little_changes_of(self))
            self.diary.write(
                "little changes",
                f"it learns a bit more with {changes} little changes of rank {rank} (LoRA), on "
                f"the {' and '.join(where)} of its attentions: {added:,} numbers learn "
                f"({added / everything:.2%} of {everything:,}). the others don't move.",
            )
        history = Brain.be_wrong_less(
            self,
            data,
            times=times,
            step=step,
            bite_size=LITTLE_BITE,
            check_with=check,
            quiet=quiet,
        )
        self.diary.write(
            "bites", f"it learns a bit more in bites of {LITTLE_BITE} windows of {window} pieces."
        )
        return history

    #: Serious alias of :meth:`learn_a_bit_more`.
    finetune = learn_a_bit_more

    def merge_what_it_learned(self) -> None:
        """Add each little change to its table, once: as fast as before, and it remembers.

        Afterwards, its numbers can all learn again.
        """
        if not lora.little_changes_of(self):
            raise NoDataError(
                f'brain "{self.name}" has no little changes to merge.',
                try_this="bro.learn_a_bit_more(text) first",
            )
        count = lora.merge_little_changes(self)
        self.touch_again()
        self.diary.write(
            "little changes",
            f"it learned a bit more (LoRA), then its {count} little changes were merged into "
            "its tables.",
        )

    #: Serious alias of :meth:`merge_what_it_learned`.
    merge_lora = merge_what_it_learned

    # ------------------------------------------------------------ inside

    def _to_learn(self, text: object, window: int) -> Dataset:
        """What ``learn_a_bit_more`` learns from: windows of text, or conversations."""
        if _is_pairs(text):
            assert isinstance(text, (list, tuple))
            return self._conversations(text, window)
        if _is_folder(text):
            assert isinstance(text, (str, Path))
            folder = Path(text)
            files = sorted(
                p for p in folder.rglob("*") if p.suffix.lower() in (".txt", ".md") and p.is_file()
            )
            if not files:
                raise NoDataError(
                    f'the folder "{folder}" has no .txt or .md files to learn from.',
                    try_this="put your notes in .txt or .md files in that folder",
                )
            joined = "\n\n".join(p.read_text(encoding="utf-8") for p in files)
            text = Text(joined, name=folder.name)
        return self._windows(text, quiet=True, length=window)

    def _conversations(self, pairs: list[Any] | tuple[Any, ...], window: int) -> Dataset:
        """One window per (question, answer) pair, written as a conversation.

        Only the brain's own side is learned: the pieces of its answer, and the
        piece that ends it. Everything else is "nothing to guess" (-1): the
        brain reads it, but isn't asked to write it. After the end, the window is
        filled with that last piece, with nothing to guess either.
        """
        style = chat._needs_chat(self)
        chopper = self._needs_chopper()
        role = self.role or style.usual_role
        rows: list[tuple[list[int], list[int]]] = []
        for question, answer in pairs:
            asked = chopper.numbers(chat.chat_text(style, role, [("user", str(question))]))
            told = chopper.numbers(str(answer) + style.end)
            every = asked + told
            if len(every) - 1 > window:
                raise BadDataError(
                    f'the conversation "{str(question)[:30]}..." is {len(every):,} pieces: '
                    f"longer than a window of {window}.",
                    try_this=f"a shorter answer, or window={len(every)}",
                )
            rows.append((every[:-1], [NOTHING] * (len(asked) - 1) + told))
        longest = max(len(inputs) for inputs, _ in rows)
        filler = chopper.numbers(style.end)[0]
        inputs = [row + [filler] * (longest - len(row)) for row, _ in rows]
        targets = [row + [NOTHING] * (longest - len(row)) for _, row in rows]
        return Dataset(
            Numbers(inputs),
            Numbers(targets),
            name="conversations",
            vocabulary=chopper.pieces,
        )

    def _learns_despite_squeezed(self) -> bool:
        return bool(lora.little_changes_of(self))

    def _windows(self, data: object, *, quiet: bool, length: int | None = None) -> Dataset:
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
        length = length or self.context
        windows = (len(numbers) - 1) // length
        if windows < 1:
            raise BadDataError(
                f'"{text.name}" is {len(numbers):,} pieces: too short for even one window of '
                f"{length} pieces, and the one after.",
                try_this=f"more text, or smaller windows (now {length} pieces)",
            )
        size = windows * length
        inputs = Numbers(numbers[:size]).reshape(windows, length)
        answers = Numbers(numbers[1 : size + 1]).reshape(windows, length)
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
        found: dict[str, Any] = {
            "brain_kind": "blabber",
            "size": self.how_big,
            "context": self.context,
            "chopper": chopper.recipe(),
        }
        if self.how_big not in SIZES:
            found["design"] = asdict(self.design)
        if self.chat_style is not None:
            found["chat"] = asdict(self.chat_style)
        if self.role is not None:
            found["role"] = self.role
        return found

    def __repr__(self) -> str:
        pieces = f", {len(self.chopper):,} pieces" if self.chopper is not None else ""
        return (
            f'Blabber("{self.name}": {self.how_big}, reads {self.context} pieces at once{pieces})'
        )


#: Serious alias of :class:`Blabber`.
GPT = Blabber


def _from_recipe(recipe: dict[str, Any]) -> Brain:
    chopper = Chopper.from_recipe(recipe["chopper"])
    design = recipe.get("design")
    bro = Blabber(
        recipe["name"],
        size=recipe["size"],
        context=recipe["context"],
        chopper=chopper,
        design=None if design is None else Design(**design),
    )
    if "chat" in recipe:
        bro.chat_style = ChatStyle(**recipe["chat"])
    bro.role = recipe.get("role")
    return bro


BRAIN_KINDS["blabber"] = _from_recipe


#: An answer that means "nothing to guess here" (see ``surprise``).
NOTHING = -1


def _is_folder(text: object) -> bool:
    if not isinstance(text, (str, Path)) or "\n" in str(text):
        return False
    try:
        return Path(text).is_dir()
    except OSError:  # a text too long to be a file name
        return False


def _is_pairs(text: object) -> bool:
    return (
        isinstance(text, (list, tuple))
        and bool(text)
        and all(isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in text)
    )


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
