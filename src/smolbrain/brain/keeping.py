"""How a brain is kept in a ``.smol`` file, and opened again.

A file can't hold code: only numbers and words. So a brain is kept as:

- its numbers (``bro.what_it_knows()``);
- its *recipe*: the words that say how to build it again. "a brain called
  digits, that looks at 28 x 28 images, then flatten, then 128 neurons with
  ignore_negatives, and answers one of 10 choices".

Opening the file follows the recipe to build an empty brain, then puts the
numbers back in. The file format itself is in :mod:`smolbrain.storage`.

Dictionary, section 11.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from smolbrain._version import __version__
from smolbrain.backend import get_backend
from smolbrain.brain.inputs import LooksAt
from smolbrain.brain.outputs import (
    Answers,
    ANumber,
    Itself,
    LessNoise,
    NextWord,
    OneOf,
    SomeOf,
    YesOrNo,
    a_number,
    itself,
    less_noise,
    next_word,
    one_of,
    some_of,
    yes_or_no,
)
from smolbrain.core import Numbers
from smolbrain.efficiency import Squeezed
from smolbrain.errors import BadFileError, NotKeptWarning, WrongThingError, teach
from smolbrain.layers import (
    AskTheNeighbors,
    FuzzyMiddle,
    KeepItSteady,
    Layer,
    LittleChange,
    MakeItFair,
    Mash,
    MessWithIt,
    Neurons,
    PatternFinder,
    PayAttention,
    PositionTag,
    RemembersOrder,
    Shortcut,
    Shrink,
    ThinkingBlock,
    Unshrink,
    WordToNumbers,
    activations,
)
from smolbrain.layers.base import _put
from smolbrain.layers.structural import Flatten, ForgetOnPurpose
from smolbrain.storage import read_smol, write_smol
from smolbrain.training.losses import JUDGES

if TYPE_CHECKING:
    from smolbrain.brain.brain import Brain

__all__ = ["Weight", "keep", "keep_numbers", "open_brain", "open_numbers", "weigh"]

#: The version of the recipe. A file with a bigger number was made by a newer smolbrain.
FORMAT = 1
#: Kinds of brains other than a plain ``Brain``, by the name a file gives them, and
#: how to make an empty one from its recipe. ``sb.Blabber`` adds itself here
#: (chapter 11): this module can't know it, it lives in a layer above.
BRAIN_KINDS: dict[str, Callable[[dict[str, Any]], Brain]] = {}

#: The activations a file can name: the ones that come with smolbrain.
ACTIVATIONS = {
    f.__name__: f
    for f in (
        activations.ignore_negatives,
        activations.smooth_ignore_negatives,
        activations.squash01,
        activations.squash_both_ways,
        activations.into_percentages,
        activations.swish,
    )
}


def keep(bro: Brain, file: str | Path, *, quiet: bool = False) -> Path:
    """Write the whole brain to ``file`` (``.smol`` is added if there's no extension)."""
    path = as_path(file)
    about = {
        "format": FORMAT,
        "made_with": f"smolbrain {__version__}",
        "brain": _brain_recipe(bro),
        "history": {
            "losses": bro.history.losses,
            "check_losses": bro.history.check_losses,
            "stopped_early": bro.history.stopped_early,
        },
        "diary": bro.diary.lines,
        "learns": _learns(bro),
    }
    numbers = bro.what_it_knows()
    packed, squeezed = _packed(numbers)
    if squeezed:
        about["squeezed"] = squeezed
    size = write_smol(path, packed, about)
    bro._kept_at = path
    if not quiet:
        count = sum(value.size for value in numbers.values())
        print(f'kept brain "{bro.name}" in {path}: {count:,} numbers, {size_in_words(size)}.')
    return path


def open_brain(file: str | Path) -> Brain:
    """A brain kept with ``bro.keep(file)``, ready to guess, or to learn more."""
    path = as_path(file)
    found = read_smol(path)
    about = found.about
    if about is None or "brain" not in about:
        raise BadFileError(
            f'"{path}" holds numbers, but no brain recipe: it wasn\'t made by bro.keep().',
            try_this="build the layer in code, then sb.open_numbers(layer, file) puts the "
            "numbers back in",
        )
    if about.get("format", FORMAT) > FORMAT:
        raise BadFileError(
            f'"{path}" was made by {about.get("made_with", "a newer smolbrain")}, which writes '
            f"brains this one ({__version__}) can't read yet.",
            try_this="pip install --upgrade smolbrain",
        )
    bro = _rebuild(about["brain"])
    numbers, squeezed = _unpacked(found.numbers, about.get("squeezed", {}))
    bro.remember(numbers, learns=set(about.get("learns", [])))
    for name, value in squeezed.items():
        _put(bro, name, value)  # remember() unpacked them: put them back squeezed
    history = about.get("history", {})
    bro.history.losses = list(history.get("losses", []))
    bro.history.check_losses = list(history.get("check_losses", []))
    bro.history.stopped_early = bool(history.get("stopped_early", False))
    for topic, line in about.get("diary", {}).items():
        bro.diary.write(topic, line)
    bro.diary.write("opened", f"it was opened from {path}, kept with {about['made_with']}.")
    bro._kept_at = path
    return bro


def keep_numbers(layer: Layer, file: str | Path, *, quiet: bool = False) -> Path:
    """Write only the numbers of any layer, even one you wrote yourself. No recipe."""
    path = as_path(file)
    numbers = layer.what_it_knows()
    learns = [name for name, value in numbers.items() if value.blame_me]
    about = {"format": FORMAT, "made_with": f"smolbrain {__version__}", "learns": learns}
    size = write_smol(path, numbers, about)
    if not quiet:
        count = sum(value.size for value in numbers.values())
        print(
            f"kept the numbers of {type(layer).__name__} in {path}: {count:,} numbers, "
            f"{size_in_words(size)}."
        )
    return path


def open_numbers(layer: Layer, file: str | Path) -> Layer:
    """Put numbers kept with :func:`keep_numbers` (or ``bro.keep``) back into ``layer``.

    The layer must be built the same way as the one that was kept. Returns it.
    """
    found = read_smol(as_path(file))
    learns = set(found.about["learns"]) if found.about and "learns" in found.about else None
    layer.remember(found.numbers, learns=learns)
    return layer


@dataclass
class Weight:
    """What ``bro.weigh()`` found: how many numbers, and how much room they take."""

    name: str
    #: How many numbers the brain holds.
    numbers: int
    #: Bytes taken in memory.
    in_memory: int
    #: Bytes taken by its file, if it was kept (or opened).
    on_disk: int | None
    #: Its file, if it was kept (or opened).
    file: Path | None
    #: The kind of numbers (``float32``: 4 bytes each).
    dtype: str
    #: If its weights are squeezed: to how many bits.
    squeezed: int | None = None

    def __str__(self) -> str:
        if self.numbers == 0:
            return (
                f'brain "{self.name}": no numbers yet. its layers are built the first time it '
                "sees data."
            )
        each = bytes_per_number(self.dtype)
        kind = (
            f"weights squeezed to {self.squeezed} bits"
            if self.squeezed is not None
            else f"{each} byte{'s' * (each != 1)} per number: {self.dtype}"
        )
        disk = (
            f"{size_in_words(self.on_disk)} ({self.file})"
            if self.on_disk is not None
            else f'not kept yet. bro.keep("{self.name}.smol") keeps it'
        )
        return "\n".join(
            [
                f'brain "{self.name}": {self.numbers:,} numbers',
                f"  in memory: {size_in_words(self.in_memory)} ({kind})",
                f"  on disk:   {disk}",
            ]
        )


def weigh(bro: Brain) -> Weight:
    """How many numbers the brain holds, and how much room they take."""
    numbers = list(bro.what_it_knows().values())
    kinds = Counter(value.dtype for value in numbers)
    kept = bro._kept_at
    return Weight(
        name=bro.name,
        numbers=sum(value.size for value in numbers),
        in_memory=sum(_room(value) for value in numbers),
        on_disk=kept.stat().st_size if kept is not None and kept.is_file() else None,
        file=kept if kept is not None and kept.is_file() else None,
        dtype=kinds.most_common(1)[0][0] if kinds else "float32",
        squeezed=min(bits)
        if (bits := [v.bits for v in numbers if isinstance(v, Squeezed)])
        else None,
    )


def _room(value: Numbers) -> int:
    if isinstance(value, Squeezed):
        return value.nbytes
    return value.size * bytes_per_number(value.dtype)


#: How the scale of a squeezed number is named in a file: "layers.0.weights:scale".
SCALE = ":scale"


def _packed(numbers: dict[str, Numbers]) -> tuple[dict[str, Numbers], dict[str, Any]]:
    """Squeezed numbers are written as they are kept: small whole numbers, and scales.

    4-bit numbers are packed two per byte: their real shape is written down too.
    """
    backend = get_backend()
    packed: dict[str, Numbers] = {}
    squeezed: dict[str, Any] = {}
    for name, value in numbers.items():
        if not isinstance(value, Squeezed):
            packed[name] = value
            continue
        packed[name] = Numbers(value.codes, dtype=backend.dtype(value.codes))
        if value.scale is not None:
            packed[name + SCALE] = Numbers(value.scale, dtype=backend.dtype(value.scale))
        squeezed[name] = value.bits if value.bits != 4 else {"bits": 4, "shape": list(value.shape)}
    return packed, squeezed


def _unpacked(
    numbers: dict[str, Numbers], squeezed: dict[str, Any]
) -> tuple[dict[str, Numbers], dict[str, Squeezed]]:
    found: dict[str, Squeezed] = {}
    rest = dict(numbers)
    for name, how in squeezed.items():
        codes = rest.pop(name)
        scale = rest.pop(name + SCALE, None)
        bits, shape = (
            (int(how["bits"]), tuple(how["shape"]))
            if isinstance(how, dict)
            else (int(how), codes.shape)
        )
        found[name] = Squeezed(codes.data, None if scale is None else scale.data, bits, shape)
    return {**rest, **found}, found


# ---------------------------------------------------------------- words


def as_path(file: str | Path) -> Path:
    """``"digits"`` becomes ``digits.smol``; a name with an extension stays as it is."""
    path = Path(file).expanduser()
    return path if path.suffix else path.with_suffix(".smol")


def bytes_per_number(dtype: str) -> int:
    """float32 is 32 bits: 4 bytes. float16 is 2 bytes."""
    if dtype == "bool":
        return 1
    bits = "".join(c for c in dtype if c.isdigit())
    return int(bits) // 8 if bits else 4


def size_in_words(count: int) -> str:
    """1536 bytes becomes "1.5 KB"."""
    size = float(count)
    for unit in ("bytes", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


# ---------------------------------------------------------------- recipes


def _brain_recipe(bro: Brain) -> dict[str, Any]:
    from smolbrain.brain.brain import _is_smolbrain_judge

    judge = None
    if bro._judge is not None:
        if _is_smolbrain_judge(bro._judge):
            judge = bro._judge.__name__
        else:
            _not_kept(
                f"its judge, {bro._judge.__name__}, is your own function", "bro.judged_by(...)"
            )
    learns_like = bro._learns_like
    if not isinstance(learns_like, str):
        _not_kept("the way it learns is your own", "bro.learns_like(...)")
        learns_like = "smart_steps"
    return {
        "name": bro.name,
        **bro._own_recipe(),
        "looks_at": None
        if bro.input is None
        else {
            "shape": list(bro.input.shape),
            "words": bro.input.words,
            "vocabulary": None if bro.input.vocabulary is None else list(bro.input.vocabulary),
        },
        "layers": [_layer_recipe(layer) for layer in bro.layers],
        "answers": None if bro.output is None else _answers_recipe(bro.output),
        "judge": judge,
        "learns_like": learns_like,
        "slow_down_over_time": bro._slow_down,
        "calm_down": bro._calm_down,
        "stop_when_bored": bro._patience,
        "pretend_bigger_bites": bro._bites_per_step,
        "seen_shape": None if bro._seen_shape is None else list(bro._seen_shape),
        "untouched": sorted(bro._untouched),
    }


def _rebuild(recipe: dict[str, Any]) -> Brain:
    from smolbrain.brain.brain import Brain

    kind = recipe.get("brain_kind", "brain")
    if kind == "brain":
        bro = Brain(recipe["name"])
    elif kind in BRAIN_KINDS:
        bro = BRAIN_KINDS[kind](recipe)
    else:
        raise BadFileError(
            f'this file holds a brain of the kind "{kind}", which this smolbrain doesn\'t know.',
            try_this="pip install --upgrade smolbrain",
        )
    looks = recipe.get("looks_at")
    if looks is not None:
        vocabulary = looks.get("vocabulary")
        bro.input = LooksAt(
            tuple(looks["shape"]), looks["words"], None if vocabulary is None else tuple(vocabulary)
        )
    bro.layers = [_layer_from(part) for part in recipe.get("layers", [])]
    if recipe.get("answers") is not None:
        bro.output = _answers_from(recipe["answers"])
        bro.answer_layer = bro.output.last_layer()
    if recipe.get("judge") is not None:
        bro._judge = JUDGES[recipe["judge"]]
    bro._learns_like = recipe.get("learns_like", "smart_steps")
    bro._slow_down = recipe.get("slow_down_over_time", False)
    bro._calm_down = recipe.get("calm_down")
    bro._patience = recipe.get("stop_when_bored")
    bro._bites_per_step = recipe.get("pretend_bigger_bites", 1)
    seen = recipe.get("seen_shape")
    bro._seen_shape = None if seen is None else tuple(seen)
    bro._untouched = set(recipe.get("untouched", []))
    return bro


def _layer_recipe(layer: Layer) -> dict[str, Any]:
    from smolbrain.brain.brain import Brain

    if isinstance(layer, Brain):
        return {"kind": "brain", **_brain_recipe(layer)}
    if isinstance(layer, Neurons):
        return {"kind": "neurons", "count": layer.count, "then": _activation_name(layer)}
    if isinstance(layer, PatternFinder):
        return {
            "kind": "pattern_finder",
            "count": layer.count,
            "size": layer.size,
            "step": layer.step,
            "keep_size": layer.keep_size,
            "then": _activation_name(layer),
        }
    if isinstance(layer, Shrink):
        return {"kind": "shrink", "size": layer.size}
    if isinstance(layer, MessWithIt):
        return {
            "kind": "mess_with_it",
            "shift": layer.shift,
            "rotate": layer.rotate,
            "zoom": layer.zoom,
            "flip": layer.flip,
        }
    if isinstance(layer, WordToNumbers):
        return {"kind": "word_to_numbers", "size": layer.size}
    if isinstance(layer, Mash):
        return {"kind": "mash"}
    if isinstance(layer, RemembersOrder):
        return {
            "kind": "remembers_order",
            "size": layer.size,
            "memory": layer.kind,
            "every_step": layer.every_step,
        }
    if isinstance(layer, PayAttention):
        return {
            "kind": "pay_attention",
            "heads": layer.heads,
            **_attention_recipe(layer),
            **_changes_recipe(layer),
        }
    if isinstance(layer, PositionTag):
        return {"kind": "position_tag"}
    if isinstance(layer, KeepItSteady):
        return {"kind": "keep_it_steady", **({} if layer.center else {"center": False})}
    if isinstance(layer, Shortcut):
        return {"kind": "shortcut", "inside": [_layer_recipe(part) for part in layer.inside]}
    if isinstance(layer, ThinkingBlock):
        return {
            "kind": "thinking_block",
            "heads": layer.heads,
            "wider": layer.wider,
            **_attention_recipe(layer.attention),
            **({"middle": layer.middle} if layer.middle is not None else {}),
            **({"gated": True} if layer.gated else {}),
            **({} if layer.center else {"center": False}),
            **_changes_recipe(layer),
            **{f"attention_{k}": v for k, v in _changes_recipe(layer.attention).items()},
        }
    if isinstance(layer, Flatten):
        return {"kind": "flatten"}
    if isinstance(layer, ForgetOnPurpose):
        return {"kind": "forget_on_purpose", "share": layer.share}
    if isinstance(layer, MakeItFair):
        return {"kind": "make_it_fair", "fill_missing": layer.fill_missing}
    if isinstance(layer, Unshrink):
        return {"kind": "unshrink", "size": layer.size}
    if isinstance(layer, FuzzyMiddle):
        return {"kind": "fuzzy_middle", "size": layer.size}
    if isinstance(layer, AskTheNeighbors):
        return {
            "kind": "ask_the_neighbors",
            "count": layer.count,
            "then": _activation_name(layer.neurons),
        }
    name = type(layer).__name__
    raise WrongThingError(
        f"bro.keep() knows smolbrain's own layers, not {name}: a file holds numbers and "
        f"words, and {name} is code.",
        try_this="sb.keep_numbers(bro, file) keeps only the numbers. next time, build the "
        "brain in code, then sb.open_numbers(bro, file)",
    )


def _layer_from(recipe: dict[str, Any]) -> Layer:
    kind = recipe["kind"]
    if kind == "brain":
        return _rebuild(recipe)
    if kind == "neurons":
        then = recipe["then"]
        return Neurons(recipe["count"], then=None if then is None else ACTIVATIONS[then])
    if kind == "pattern_finder":
        then = recipe["then"]
        return PatternFinder(
            recipe["count"],
            size=recipe["size"],
            step=recipe["step"],
            keep_size=recipe["keep_size"],
            then=None if then is None else ACTIVATIONS[then],
        )
    if kind == "shrink":
        return Shrink(recipe["size"])
    if kind == "mess_with_it":
        return MessWithIt(
            shift=recipe["shift"], rotate=recipe["rotate"], zoom=recipe["zoom"], flip=recipe["flip"]
        )
    if kind == "word_to_numbers":
        return WordToNumbers(recipe["size"])
    if kind == "mash":
        return Mash()
    if kind == "remembers_order":
        return RemembersOrder(
            recipe["size"], kind=recipe["memory"], every_step=recipe["every_step"]
        )
    if kind == "pay_attention":
        attention = PayAttention(recipe["heads"], **_attention_settings(recipe))
        _changes_from(attention, recipe.get("little_changes", {}))
        return attention
    if kind == "position_tag":
        return PositionTag()
    if kind == "keep_it_steady":
        return KeepItSteady(center=recipe.get("center", True))
    if kind == "shortcut":
        return Shortcut(*(_layer_from(part) for part in recipe["inside"]))
    if kind == "thinking_block":
        block = ThinkingBlock(
            recipe["heads"],
            wider=recipe["wider"],
            middle=recipe.get("middle"),
            gated=recipe.get("gated", False),
            center=recipe.get("center", True),
            **_attention_settings(recipe),
        )
        _changes_from(block, recipe.get("little_changes", {}))
        _changes_from(block.attention, recipe.get("attention_little_changes", {}))
        return block
    if kind == "flatten":
        return Flatten()
    if kind == "forget_on_purpose":
        return ForgetOnPurpose(recipe["share"])
    if kind == "make_it_fair":
        return MakeItFair(fill_missing=recipe["fill_missing"])
    if kind == "unshrink":
        return Unshrink(recipe["size"])
    if kind == "fuzzy_middle":
        return FuzzyMiddle(recipe["size"])
    if kind == "ask_the_neighbors":
        then = recipe["then"]
        return AskTheNeighbors(recipe["count"], then=None if then is None else ACTIVATIONS[then])
    raise BadFileError(
        f'this file has a layer of the kind "{kind}", which this smolbrain doesn\'t know.',
        try_this="pip install --upgrade smolbrain",
    )


def _attention_recipe(layer: PayAttention) -> dict[str, Any]:
    """The settings of an attention, the ones that aren't the usual ones only."""
    found: dict[str, Any] = {"only_looks_back": layer.only_looks_back}
    if layer.share_labels is not None:
        found["share_labels"] = layer.share_labels
    if layer.spins:
        found["spins"] = True
        found["spin_speed"] = layer.spin_speed
    if not layer.with_biases:
        found["biases"] = False
    return found


def _changes_recipe(layer: PayAttention | ThinkingBlock) -> dict[str, Any]:
    """The little changes (LoRA) of a layer: for each table, its sizes and rank."""
    found = {
        name: [change.down.shape[0], change.up.shape[1], change.rank]
        for name, change in layer.little_changes.items()
        if isinstance(change, LittleChange)
    }
    return {"little_changes": found} if found else {}


def _changes_from(layer: PayAttention | ThinkingBlock, recipe: dict[str, Any]) -> None:
    for name, (inputs, outputs, rank) in recipe.items():
        layer.little_changes[name] = LittleChange(inputs, outputs, rank)


def _attention_settings(recipe: dict[str, Any]) -> dict[str, Any]:
    return {
        "only_looks_back": recipe.get("only_looks_back", False),
        "share_labels": recipe.get("share_labels"),
        "spins": recipe.get("spins", False),
        "spin_speed": recipe.get("spin_speed", 10_000.0),
        "biases": recipe.get("biases", True),
    }


def _activation_name(layer: Neurons | PatternFinder) -> str | None:
    then = layer.then
    if then is None:
        return None
    name = getattr(then, "__name__", repr(then))
    if ACTIVATIONS.get(name) is not then:
        raise WrongThingError(
            f"bro.keep() knows smolbrain's own activations, not {name}: a file can't hold a "
            "function.",
            try_this="use one of " + ", ".join(ACTIVATIONS) + ", or sb.keep_numbers(bro, file)",
        )
    return str(name)


def _answers_recipe(output: Answers) -> dict[str, Any]:
    if isinstance(output, YesOrNo):
        return {"kind": "yes_or_no"}
    if isinstance(output, (OneOf, SomeOf)):
        kind = "one_of" if isinstance(output, OneOf) else "some_of"
        return {"kind": kind, "choices": output.names or [output.count]}
    if isinstance(output, ANumber):
        return {"kind": "a_number", "count": output.neurons}
    if isinstance(output, NextWord):
        return {"kind": "next_word", "pieces": output.pieces}
    if isinstance(output, LessNoise):
        return {
            "kind": "less_noise",
            "steps": output.steps,
            "shape": None if output.shape is None else list(output.shape),
        }
    if isinstance(output, Itself):
        return {
            "kind": "itself",
            "shape": None if output.shape is None else list(output.shape),
            "then": None if output.then is None else "squash01",
            "per_pixel": output.per_pixel,
        }
    raise WrongThingError(
        f"bro.keep() knows smolbrain's own kinds of answers, not {type(output).__name__}.",
        try_this="sb.keep_numbers(bro, file) keeps only the numbers",
    )


def _answers_from(recipe: dict[str, Any]) -> Answers:
    kind = recipe["kind"]
    if kind == "yes_or_no":
        return yes_or_no()
    if kind == "one_of":
        return one_of(*recipe["choices"])
    if kind == "some_of":
        return some_of(*recipe["choices"])
    if kind == "a_number":
        return a_number(recipe["count"])
    if kind == "next_word":
        return next_word(recipe["pieces"])
    if kind == "less_noise":
        cleaner = less_noise(recipe["steps"])
        if recipe.get("shape") is not None:
            cleaner.sees(tuple(recipe["shape"]))
            cleaner.then = activations.squash01
            cleaner._decided = True
        return cleaner
    if kind == "itself":
        copy = itself()
        if recipe.get("shape") is not None:
            copy.sees(tuple(recipe["shape"]))
        copy.then = activations.squash01 if recipe.get("then") == "squash01" else None
        copy.per_pixel = recipe.get("per_pixel")
        copy._decided = recipe.get("shape") is not None
        return copy
    raise BadFileError(
        f'this file has answers of the kind "{kind}", which this smolbrain doesn\'t know.',
        try_this="pip install --upgrade smolbrain",
    )


def _learns(bro: Brain) -> list[str]:
    return [name for name, value in bro.what_it_knows().items() if value.blame_me]


def _not_kept(what: str, again: str) -> None:
    teach(
        NotKeptWarning,
        f"{what}: a file can't hold a function, so it isn't kept.",
        try_this=f"after sb.open(...), call {again} again before learning more",
        stacklevel=5,
    )
