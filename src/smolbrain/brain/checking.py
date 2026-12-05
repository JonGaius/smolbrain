"""How a brain checks its own work: ``prove_it``, ``where_it_fails``, ``worst_guesses``...

These are methods of :class:`~smolbrain.brain.Brain`. They live here so that
``brain.py`` stays about building and training a brain. The general tools (the
proof, the confusion table, the charts) are in :mod:`smolbrain.observe`.

Dictionary, section 8.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from smolbrain.backend import get_backend
from smolbrain.brain.outputs import in_brain_words
from smolbrain.core import Numbers, no_blame
from smolbrain.data import Dataset
from smolbrain.data.peek import draw_image, side_by_side
from smolbrain.data.text import NOTHING, to_words
from smolbrain.errors import MemorizedItWarning, WrongThingError, teach
from smolbrain.layers import MessWithIt, PatternFinder, PayAttention, Shortcut, ThinkingBlock
from smolbrain.observe import (
    Confusion,
    HowSure,
    Proof,
    blame_map,
    draw_blame,
    progress_chart,
    progress_picture,
    prove_choices,
    prove_numbers,
    what_mattered,
)

if TYPE_CHECKING:
    from smolbrain.brain.brain import Brain

__all__ = [
    "how_sure",
    "prove_it",
    "show_progress",
    "what_it_looks_at",
    "what_it_sees",
    "where_it_fails",
    "who_looks_at_whom",
    "why",
    "worst_guesses",
]

#: A brain is said to have memorized when it does this much better (10 points of
#: score) on what it learned from than on new examples.
MEMORIZED_GAP = 0.10
#: For numbers: when it's this many times more off on new examples.
MEMORIZED_RATIO = 1.5
#: How many of the learning examples ``prove_it`` compares with, at most.
COMPARE_WITH = 10_000


def prove_it(bro: Brain, data: Dataset, *, quiet: bool = False) -> Proof:
    """Test the brain on ``data``: how often it's right, or how far off it is."""
    _not_for_copies(bro, "prove_it")
    proof = _proof(bro, data)
    bro.diary.write("proof", f"on {proof.examples:,} examples, {_short_proof(proof)}.")
    if not quiet:
        print(proof)
    _warn_if_memorized(bro, data, proof)
    return proof


def _not_for_copies(bro: Brain, method: str) -> None:
    if bro.output is not None and bro.output.copies_input:
        raise WrongThingError(
            f"{method}() compares guesses with right answers, but this brain copies what it "
            "looks at: no copy is right or wrong, only more or less close.",
            try_this="bro.how_wrong(data) says how far its copies are, on average",
        )


def how_sure(bro: Brain, x: Any) -> Any:
    """How sure the brain is of each possible answer: for one example, or a list of them."""
    output = bro._needs_answers()
    examples, single = _examples(bro, x)
    with no_blame():
        sure = output.sureness(bro(examples))
    return sure[0] if single else sure


def where_it_fails(bro: Brain, data: Dataset, *, quiet: bool = False) -> Confusion:
    """What the brain confuses with what, on ``data``. Prints the table, and returns it."""
    output = bro._needs_answers()
    if output.choices is None:
        raise WrongThingError(
            f"where_it_fails() compares choices, but this brain answers {output}.",
            try_this="bro.worst_guesses(data) shows the examples it's most off on",
        )
    confusion = Confusion(output.choices, bro.guess(data), _right_answers(bro, data))
    if not quiet:
        print(confusion)
    return confusion


def worst_guesses(bro: Brain, data: Dataset, count: int = 5, *, quiet: bool = False) -> Dataset:
    """The examples the brain got most wrong. Prints them, and returns them as a dataset.

    For choices: the wrong guesses it was the most sure of. For numbers: the
    guesses furthest from the right answer.
    """
    output = bro._needs_answers()
    _not_for_copies(bro, "worst_guesses")
    guesses, right = bro.guess(data), _right_answers(bro, data)
    if output.is_number:
        badness = [_distance(g, r) for g, r in zip(guesses, right, strict=True)]
        sureness: list[HowSure] = []
    else:
        sureness = how_sure(bro, data.inputs)
        badness = [
            (sure[_key(g)] if g != r else -1.0)
            for g, r, sure in zip(guesses, right, sureness, strict=True)
        ]
    order = sorted(range(len(badness)), key=lambda i: -badness[i])[:count]
    order = [i for i in order if badness[i] >= 0]
    worst = data.pick(order)
    if not quiet:
        print(
            _show_worst(
                worst,
                [guesses[i] for i in order],
                [right[i] for i in order],
                [sureness[i] for i in order] if sureness else None,
            )
        )
    return worst


def what_it_looks_at(bro: Brain, example: Any, *, quiet: bool = False) -> Numbers:
    """Which parts of one example mattered for the brain's answer. Prints them, returns them."""
    output = bro._needs_answers()
    x = _one_example(bro, example, "what_it_looks_at")
    with no_blame():
        outputs = bro(x)
    picked = _picked_score(outputs, output.choices is not None and output.neurons > 1)
    mattered = what_mattered(x, blame_map(bro, x, lambda out: (out * picked).sum()))
    columns = bro._stuff.columns if bro._stuff is not None else None
    if not quiet:
        print(f"the brain answers {_say(bro.guess(x))}. what mattered most for that answer:\n")
        print(draw_blame(x, mattered, columns))
    return mattered


def what_it_sees(
    bro: Brain, example: Any, *, layer: int | None = None, quiet: bool = False
) -> Numbers:
    """The maps a layer makes from one image: where it found each of its patterns.

    ``layer`` counts from 1, like ``show_me_inside()``. Leave it out for the first
    pattern finder. Prints the maps, and returns them: shape (height, width, maps).
    """
    x = _one_example(bro, example, "what_it_sees")
    position = _seeing_layer(bro, layer)
    out = x.reshape(1, *x.shape)
    with no_blame():
        for part in bro.layers[:position]:
            out = part(out)
    if len(out.shape) == 3:
        out = out.reshape(*out.shape, 1)
    if len(out.shape) != 4:
        raise WrongThingError(
            f"layer {position}, {bro.layers[position - 1]!r}, doesn't give images: it gives "
            f"{' x '.join(str(size) for size in out.shape[1:])} numbers.",
            try_this="a layer before sb.flatten(), like a pattern_finder",
        )
    _, height, width, count = out.shape
    maps = out.reshape(height, width, count)
    if not quiet:
        backend = get_backend()
        each = backend.to_python(backend.transpose(maps.data, (2, 0, 1)))
        print(
            f"layer {position}, {bro.layers[position - 1]!r}: {count} map{'s' * (count != 1)} "
            f"of {height} x {width}. bright = its pattern is there.\n"
        )
        drawings = [draw_image(picture) for picture in each]
        print(side_by_side(drawings, [[f"map {i}"] for i in range(1, count + 1)]))
    return maps


def who_looks_at_whom(
    bro: Brain,
    sentence: Any,
    *,
    layer: int | None = None,
    head: int | None = None,
    quiet: bool = False,
) -> Numbers:
    """For one sentence, how much each word looked at each word, in an attention layer.

    ``layer`` counts from 1, like ``show_me_inside()``: leave it out for the first
    layer that pays attention. ``head`` picks one head (from 1); leave it out for
    the average of the heads. Prints a table in percents, and returns the shares:
    shape (words, words), row i for word i.
    """
    x = _one_example(bro, sentence, "who_looks_at_whom")
    vocabulary = bro.input.vocabulary if bro.input is not None else None
    if vocabulary is None:
        raise WrongThingError(
            f'brain "{bro.name}" doesn\'t read sentences: there are no words to look at.',
            try_this="a brain that learned from sb.from_sentences(...), with sb.pay_attention()",
        )
    position, attention = _attention_layer(bro, layer)
    with no_blame():
        bro(x.reshape(1, *x.shape))
    looks = attention.last_looks
    assert looks is not None
    heads = attention.heads
    if head is not None and not 1 <= head <= heads:
        raise WrongThingError(
            f"layer {position} has {heads} head{'s' * (heads != 1)}: 1 to {heads}, not {head}.",
            try_this="leave head out for the average of the heads",
        )
    shares = Numbers(looks[0])
    shares = shares[head - 1] if head is not None else shares.mean(axis=0)
    if not quiet:
        words = [vocabulary[int(n)] for n in x.tolist()]
        which = (
            f", head {head}"
            if head is not None
            else (f", {heads} heads together" if heads > 1 else "")
        )
        print(
            f"layer {position}, {bro.layers[position - 1]!r}{which}: "
            f'"{to_words(x, vocabulary)}"\n'
            "each row is a word, and how much it looked at each word (in %).\n"
        )
        print(_looks_table(words, shares.tolist()))
    return shares


def _attention_layer(bro: Brain, layer: int | None) -> tuple[int, PayAttention]:
    """The position (from 1) of the layer to look at, and its attention."""
    if layer is not None and not 1 <= layer <= len(bro.layers):
        raise WrongThingError(
            f'brain "{bro.name}" has layers 1 to {len(bro.layers)}, not {layer}.',
            try_this="bro.show_me_inside() lists them",
        )
    for position, part in enumerate(bro.layers, start=1):
        if layer is not None and position != layer:
            continue
        found = _attention_in(part)
        if found is not None:
            return position, found
    where = f"layer {layer}, {bro.layers[layer - 1]!r}," if layer else f'brain "{bro.name}"'
    raise WrongThingError(
        f"{where} doesn't pay attention.",
        try_this="a layer with sb.pay_attention() or sb.thinking_block() inside",
    )


def _attention_in(part: Any) -> PayAttention | None:
    if isinstance(part, PayAttention):
        return part
    if isinstance(part, ThinkingBlock):
        return part.attention
    if isinstance(part, Shortcut):
        for inside in part.inside:
            found = _attention_in(inside)
            if found is not None:
                return found
    return None


def _looks_table(words: list[str], shares: list[list[float]]) -> str:
    """Rows and columns of words, with the shares in percents. Under 5%: a dot.

    The empty words that pad the sentence are not shown one by one: the last
    column, "(empty)", is all of their shares together.
    """
    kept = [i for i, word in enumerate(words) if word != NOTHING]
    empty = [i for i, word in enumerate(words) if word == NOTHING]
    names = [words[i] for i in kept] + (["(empty)"] if empty else [])
    first = max(len(words[i]) for i in kept) + 2
    widths = [max(len(name), 3) + 1 for name in names]
    header = " " * first + "".join(f"{name:>{w}}" for name, w in zip(names, widths, strict=True))
    lines = [header]
    for i in kept:
        row = [shares[i][j] for j in kept] + ([sum(shares[i][j] for j in empty)] if empty else [])
        cells = []
        for share, width in zip(row, widths, strict=True):
            percent = round(share * 100)
            cells.append(f"{percent if percent >= 5 else '.':>{width}}")
        lines.append(f"{words[i]:<{first}}" + "".join(cells))
    return "\n".join(lines)


def show_progress(bro: Brain, *, picture: bool = False) -> Any:
    """Draw how wrong the brain was, round after round."""
    if picture:
        return progress_picture(bro.history)
    print(progress_chart(bro.history))
    return None


def why(bro: Brain) -> str:
    """Every decision the brain made, and why. Prints it, and returns the text."""
    if bro.output is not None and bro.answer_layer is not None:
        then = getattr(bro.output.then, "__name__", None)
        bro.diary.write(
            "last layer",
            f"its last layer has {bro.answer_layer.count} neuron"
            f"{'s' * (bro.answer_layer.count != 1)}"
            + (f" with {then}" if then else " without activation")
            + f": that's what {bro.output} needs.",
        )
        judge = bro._judge or bro.output.judge
        reason = "you chose it" if bro._judge else f"the right judge for {bro.output}"
        bro.diary.write("judge", f"it's judged by {judge.__name__}: {reason}.")
    how = bro._learns_like if isinstance(bro._learns_like, str) else "your own steps"
    reason = "you chose it" if bro._learns_like != "smart_steps" else "the default"
    bro.diary.write("steps", f"it learns like {how}: {reason}.")
    text = bro.diary.read(bro.name, ORDER)
    print(text)
    return text


#: The order of the lines of ``why()``.
ORDER = [
    "looks",
    "answers",
    "last layer",
    "judge",
    "steps",
    "fair",
    "bites",
    "training",
    "squeezed",
    "proof",
    "opened",
]


# ---------------------------------------------------------------- helpers


def _proof(bro: Brain, data: Dataset) -> Proof:
    return _proof_on(bro, data.inputs, data.answers, data)


def _proof_on(bro: Brain, inputs: Numbers, answers: object, data: Dataset | None) -> Proof:
    output = bro._needs_answers()
    guesses = bro.guess(inputs)
    right = output.read_answers(output.prepare(in_brain_words(answers, data)))
    loss = bro.how_wrong(data) if data is not None else bro.how_wrong(inputs, answers)
    if output.is_number:
        return prove_numbers(guesses, right, loss)
    return prove_choices(guesses, right, loss)


def _warn_if_memorized(bro: Brain, data: Dataset, proof: Proof) -> None:
    """Compare with the examples the brain learned from: much better there means memorized."""
    if bro._learned_from is None:
        return
    inputs, answers, learned = bro._learned_from
    if learned is data:
        return
    if learned is not None and len(learned) > COMPARE_WITH:
        learned = learned.pick(list(range(COMPARE_WITH)))
        inputs, answers = learned.inputs, learned.answers
    before = _proof_on(bro, inputs, answers, learned)
    said = ""
    if proof.score is not None and before.score is not None:
        if before.score - proof.score >= MEMORIZED_GAP:
            said = f"{before.score:.1%} right on what it learned from, {proof.score:.1%}"
    elif (
        proof.off_by is not None
        and before.off_by is not None
        and proof.off_by > before.off_by * MEMORIZED_RATIO
    ):
        said = f"off by {before.off_by:.3g} on what it learned from, {proof.off_by:.3g}"
    if said:
        images = len(inputs.shape) >= 3 and not any(isinstance(p, MessWithIt) for p in bro.layers)
        more = "more examples first" + (
            ": for images, sb.mess_with_it() makes more" if images else ""
        )
        teach(
            MemorizedItWarning,
            f"{said} on new examples: it memorized instead of learning.",
            try_this=f"{more}. then forget_on_purpose(0.2), or a smaller brain",
            stacklevel=4,
        )


def _right_answers(bro: Brain, data: Dataset) -> list[Any]:
    """The right answers of ``data``, in the words of ``bro.guess()``."""
    output = bro._needs_answers()
    return output.read_answers(output.prepare(in_brain_words(data.answers, data)))


def _one_example(bro: Brain, example: Any, method: str) -> Numbers:
    x = bro._read(example)
    if isinstance(example, Dataset) and len(example) == 1:
        x = x.reshape(*x.shape[1:])  # data.pick([0]): one example
    if not bro._is_one_example(x):
        raise WrongThingError(
            f"{method}() needs one example, got the shape {x.shape}.",
            try_this=f"bro.{method}(data.example(0)) for the first one",
        )
    return x


def _seeing_layer(bro: Brain, layer: int | None) -> int:
    """The position (from 1) of the layer to look at."""
    if layer is None:
        for position, part in enumerate(bro.layers, start=1):
            if isinstance(part, PatternFinder):
                return position
        raise WrongThingError(
            f'brain "{bro.name}" has no pattern_finder: it doesn\'t look for patterns.',
            try_this="bro.what_it_looks_at(example) shows which pixels mattered, for any brain",
        )
    if not 1 <= layer <= len(bro.layers):
        raise WrongThingError(
            f'brain "{bro.name}" has layers 1 to {len(bro.layers)}, not {layer}.',
            try_this="bro.show_me_inside() lists them",
        )
    return layer


def _examples(bro: Brain, x: Any) -> tuple[Numbers, bool]:
    numbers = bro._read(x)
    single = bro._is_one_example(numbers)
    return (numbers.reshape(1, *numbers.shape) if single else numbers), single


def _picked_score(outputs: Numbers, choices: bool) -> Numbers:
    """1 for the output that made the answer, 0 for the others."""
    if not choices or outputs.size == 1:
        return Numbers(get_backend().ones(outputs.shape, outputs.dtype), dtype=outputs.dtype)
    values: list[float] = outputs.tolist()
    best = values.index(max(values))
    return Numbers([1.0 if i == best else 0.0 for i in range(len(values))], dtype=outputs.dtype)


def _key(guess: Any) -> Any:
    return tuple(guess) if isinstance(guess, list) else guess


def _distance(guess: Any, right: Any) -> float:
    if isinstance(guess, list):
        return float(sum(abs(g - r) for g, r in zip(guess, right, strict=True)))
    return float(abs(guess - right))


def _say(answer: Any) -> str:
    if isinstance(answer, bool):
        return "yes" if answer else "no"
    if isinstance(answer, float):
        return f"{answer:.4g}"
    return str(answer)


def _short_proof(proof: Proof) -> str:
    if proof.score is not None:
        return f"it was right {proof.score:.1%} of the time"
    return f"it was off by {proof.off_by:.4g} on average"


def _show_worst(
    worst: Dataset, guesses: list[Any], right: list[Any], sureness: list[HowSure] | None
) -> str:
    if not guesses:
        return "no wrong guesses: nothing to show."
    labels = []
    for i, (guess, answer) in enumerate(zip(guesses, right, strict=True)):
        line = f"said {_say(guess)}, was {_say(answer)}"
        sure = f"{sureness[i][_key(guess)]:.0%} sure" if sureness else ""
        labels.append([line, sure] if sure else [line])
    if len(worst.inputs.shape) == 3:
        drawings = [draw_image(image) for image in worst.inputs.tolist()]
        return side_by_side(drawings, labels)
    rows: list[list[float]] = worst.inputs.tolist()
    columns = worst.columns or [f"column {i}" for i in range(len(rows[0]))]
    lines = []
    for row, label in zip(rows, labels, strict=True):
        cells = ", ".join(f"{name}={value:g}" for name, value in zip(columns, row, strict=True))
        lines.append(f"- {' '.join(label)}: {cells}")
    return "\n".join(lines)
