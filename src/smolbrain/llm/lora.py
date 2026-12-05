"""``learn_a_bit_more``, ``merge_what_it_learned``: LoRA and QLoRA.

A brain that already learned a lot (135 million numbers, for SmolLM2) can learn a
bit more: your notes, your style, your answers. Learning everything again would
take the memory of all its numbers, three times over (their blame, and the memory
of ``smart_steps``). Too much for a small machine.

LoRA does it differently. The brain's numbers **don't move**. Next to some of its
big tables (576 x 576 numbers), it puts a *little change*: two thin tables, one of
576 x 8, one of 8 x 576. Multiplied together, they make a change of the same size
as the big table, but from 16 times fewer numbers. Only they learn.

- The second thin table starts at zero: at first, the change changes nothing,
  and the brain answers exactly as before.
- Only the thin tables need blame and ``smart_steps`` memory: a few hundred
  thousand numbers instead of millions.
- Afterwards, ``merge_what_it_learned`` adds each change to its big table, once:
  the brain is as fast as before, with what it learned inside.

The *rank* is the thickness of the thin tables: 8 here. More learns more, and
costs more.

QLoRA goes further: the big tables are squeezed to 4 bits first (chapter 9). They
can't learn anymore, but they don't need to: only the little changes learn, and
they stay in ``float32``.

Its serious name is *low-rank adaptation* (Hu et al., 2021), and *QLoRA* with
squeezed tables (Dettmers et al., 2023).

Dictionary, section 10.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from smolbrain.core import Numbers
from smolbrain.efficiency import Squeezed
from smolbrain.errors import WrongThingError
from smolbrain.layers import LittleChange, PayAttention, ThinkingBlock

if TYPE_CHECKING:
    from smolbrain.llm.blabber import Blabber

__all__ = ["LittleChange", "add_little_changes", "little_changes_of", "merge_little_changes"]

#: Where the little changes go, by default: the questions and contents of every attention.
WHERE = ("questions", "contents")
#: Every table that can get a little change.
TABLES = ("questions", "labels", "contents", "mix", "wide_weights", "gate_weights", "back_weights")


def _holders(bro: Blabber) -> list[PayAttention | ThinkingBlock]:
    found: list[PayAttention | ThinkingBlock] = []
    for layer in bro.layers:
        if isinstance(layer, ThinkingBlock):
            found += [layer.attention, layer]
        elif isinstance(layer, PayAttention):
            found.append(layer)
    return found


def add_little_changes(bro: Blabber, rank: int, where: tuple[str, ...]) -> int:
    """A little change next to each table named in ``where``. Returns how many numbers."""
    unknown = [name for name in where if name not in TABLES]
    if unknown:
        raise WrongThingError(
            f'there is no table called "{unknown[0]}" to change.',
            try_this="where= some of " + ", ".join(f'"{name}"' for name in TABLES),
        )
    count = 0
    for holder in _holders(bro):
        for name in where:
            table = getattr(holder, name, None)
            if table is None or name in holder.little_changes:
                continue
            inputs, outputs = table.shape
            change = LittleChange(inputs, outputs, rank)
            holder.little_changes[name] = change
            count += change.down.size + change.up.size
    return count


def little_changes_of(bro: Blabber) -> list[LittleChange]:
    return [
        change
        for holder in _holders(bro)
        for change in holder.little_changes.values()
        if isinstance(change, LittleChange)
    ]


def merge_little_changes(bro: Blabber) -> int:
    """Add each little change to its table, then forget it. Returns how many."""
    holders = [(holder, name) for holder in _holders(bro) for name in holder.little_changes]
    if any(isinstance(getattr(holder, name), Squeezed) for holder, name in holders):
        raise WrongThingError(
            f'brain "{bro.name}" is squeezed: its tables are rounded, and can\'t take in what '
            "it learned. the little changes stay next to them, and that works fine.",
            try_this="keep it as it is: bro.keep(file) keeps the little changes too",
        )
    for holder, name in holders:
        table = getattr(holder, name)
        change = holder.little_changes[name]
        assert isinstance(change, LittleChange)
        merged = Numbers(table.data + change.as_table().data, blame_me=table.blame_me)
        setattr(holder, name, merged)
    for holder in _holders(bro):
        holder.little_changes = {}
    return len(holders)
