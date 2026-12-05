"""``make_stuff_up``: how a language model writes, one piece at a time.

1. cut the prompt into pieces;
2. the brain gives a score to every piece it knows, for what comes next;
3. scores become chances (``into_percentages``), and one piece is drawn, like a
   loaded die: a piece with 30% comes out 30% of the time;
4. add it to the text, and start again from 2.

``weirdness`` (its serious name: *temperature*) divides the scores before step 3.
Below 1, the likely pieces get even likelier: safer, duller text. Above 1, the
chances even out: wilder text, more mistakes. At 0, no die: always the most
likely piece (*greedy* decoding), which often goes round in circles.

The brain only reads its last ``context`` pieces: what came before is forgotten.

Brains whose attention ``spins`` (chapter 12) don't read the whole text again for
each new piece: each attention keeps the labels and contents of what it already
read (*KV cache*), and only the new piece is read. Much faster.

Dictionary, section 10.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from smolbrain.backend import get_backend
from smolbrain.core import Numbers, no_blame
from smolbrain.errors import BadDataError
from smolbrain.layers import PayAttention, ThinkingBlock, remembering
from smolbrain.observe import HowSure

if TYPE_CHECKING:
    from smolbrain.llm.blabber import Blabber

__all__ = ["make_stuff_up", "sureness_of_next", "write_after"]


def make_stuff_up(
    bro: Blabber,
    prompt: str,
    *,
    max_pieces: int,
    weirdness: float,
    stop_at: str | None,
    live: bool,
) -> str:
    """The prompt, then up to ``max_pieces`` pieces written by ``bro``. See the module."""
    if live:
        print(prompt, end="", flush=True)
    return prompt + write_after(
        bro, prompt, max_pieces=max_pieces, weirdness=weirdness, stop_at=stop_at, live=live
    )


def write_after(
    bro: Blabber,
    prompt: str,
    *,
    max_pieces: int,
    weirdness: float,
    stop_at: str | None = None,
    live: bool = False,
    ends: frozenset[int] = frozenset(),
) -> str:
    """Only what ``bro`` writes after the prompt. ``ends``: pieces that end the text.

    A brain that chats (chapter 12) writes a special piece, like ``<|im_end|>``,
    when its message is over: it is not part of the text.
    """
    _check(max_pieces, weirdness, stop_at)
    chopper = bro._needs_chopper()
    numbers = chopper.numbers(prompt)
    if not numbers:
        raise BadDataError(
            "make_stuff_up() needs a prompt to start from, at least one piece.",
            try_this='bro.make_stuff_up("ROMEO:"), or leave the prompt out to start a new line',
        )
    bro._built()
    attentions = _attentions(bro)
    remembers = bool(attentions) and all(a.spins for a in attentions)
    written: list[int] = []
    text, shown = "", 0
    with remembering(attentions if remembers else []):
        for _ in range(max_pieces):
            if remembers:
                scores = _next_scores_remembering(bro, numbers, written)
            else:
                scores = _next_scores(bro, numbers + written)
            piece = _pick(scores, weirdness)
            if piece in ends:
                break
            written.append(piece)
            text = chopper.unchop(written)
            if stop_at is not None and stop_at in text:
                text = text[: text.index(stop_at) + len(stop_at)]
            if live and not text.endswith(UNFINISHED):  # half a letter: wait for the rest
                print(text[shown:], end="", flush=True)
                shown = len(text)
            if stop_at is not None and text.endswith(stop_at):
                break
    if live:
        print(text[shown:])
    return text


#: What a piece holding half a letter looks like, until the other half comes.
UNFINISHED = "\N{REPLACEMENT CHARACTER}"


def sureness_of_next(bro: Blabber, text: str, count: int) -> HowSure:
    """The ``count`` likeliest next pieces after ``text``, with their chances."""
    numbers = bro._needs_chopper().numbers(text)
    if not numbers:
        raise BadDataError(
            "how_sure() needs some text to guess what comes after.",
            try_this='bro.how_sure("To be, or not")',
        )
    bro._built()
    chances = _chances(_next_scores(bro, numbers), 1.0)
    pieces = bro._needs_chopper().pieces
    best = sorted(range(len(chances)), key=lambda i: -chances[i])[:count]
    return HowSure((pieces[i], chances[i]) for i in best)


def _attentions(bro: Blabber) -> list[PayAttention]:
    return [
        layer.attention if isinstance(layer, ThinkingBlock) else layer
        for layer in bro.layers
        if isinstance(layer, (ThinkingBlock, PayAttention))
    ]


def _next_scores_remembering(bro: Blabber, prompt: list[int], written: list[int]) -> list[float]:
    """The scores of the next piece, reading only what's new since last time (KV cache).

    The first time, the whole prompt is read. Then each piece alone: its question
    meets the labels the attentions kept. When the text gets longer than
    ``context``, the memory is emptied, and the last half of the text read again.
    """
    attentions = _attentions(bro)
    memory = attentions[0]._memory
    kept = 0 if memory is None else get_backend().shape(memory[0])[2]
    every = prompt + written
    if kept == 0 or kept >= bro.context:
        for attention in attentions:
            attention._memory = None
        new = every[-(bro.context if kept == 0 else bro.context // 2) :]
    else:
        new = every[-1:]
    with no_blame():
        x = Numbers([new])
        for layer in bro.layers:
            x = layer(x)
        assert bro.answer_layer is not None
        scores = bro.answer_layer(x[:, -1:])
    found: list[float] = scores[0, -1].tolist()
    return found


def _next_scores(bro: Blabber, numbers: list[int]) -> list[float]:
    """The score of every piece, for what comes after the last ``context`` pieces."""
    window = numbers[-bro.context :]
    with no_blame():
        scores = bro.think(Numbers([window]))
    found: list[float] = scores[0, -1].tolist()
    return found


def _chances(scores: list[float], weirdness: float) -> list[float]:
    biggest = max(scores)
    weights = [math.exp((score - biggest) / weirdness) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def _pick(scores: list[float], weirdness: float) -> int:
    """Draw one piece: the likeliest at weirdness 0, else like a loaded die."""
    if weirdness == 0:
        return scores.index(max(scores))
    chances = _chances(scores, weirdness)
    backend = get_backend()
    roll = float(backend.to_python(backend.chance((1,), "float64"))[0])
    for piece, chance in enumerate(chances):
        roll -= chance
        if roll < 0:
            return piece
    return len(chances) - 1  # a roll of 0.99999... past rounding errors


def _check(max_pieces: object, weirdness: object, stop_at: object) -> None:
    if not isinstance(max_pieces, int) or isinstance(max_pieces, bool) or max_pieces < 1:
        raise BadDataError(
            f"max_pieces is how many pieces to write, at least 1. got {max_pieces!r}.",
            try_this="max_pieces=200",
        )
    if not isinstance(weirdness, (int, float)) or isinstance(weirdness, bool) or weirdness < 0:
        raise BadDataError(
            f"weirdness is a number from 0 (always the likeliest piece) up. got {weirdness!r}.",
            try_this="weirdness=0.8 for safer text, 1 as the brain learned, 1.5 for wilder",
        )
    if stop_at is not None and (not isinstance(stop_at, str) or not stop_at):
        raise BadDataError(
            f"stop_at is the text to stop at. got {stop_at!r}.",
            try_this='stop_at="\\n\\n" stops at the first empty line',
        )
