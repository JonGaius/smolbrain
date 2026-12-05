"""``sb.summon(name)``: a brain that already learned, made by someone else.

Teaching a language model to write well takes thousands of computers for weeks.
Nobody does that on a laptop. But once it's done, its numbers are just a file:
anyone can download them, and use the brain.

``sb.summon("smollm2-135m")`` downloads SmolLM2-135M-Instruct, made by Hugging
Face (Apache 2.0 license): 135 million numbers, which learned from 2 trillion
pieces of text, then from conversations, to chat. The files are kept in
``~/.cache/smolbrain/``: only the first time is long.

Inside, the same layers as the Blabber of chapter 11, with four refinements
(chapter 12): ``keep_it_steady(center=False)``, attention that ``spins``, heads
that ``share_labels``, ``gated`` neurons. smolbrain reads its numbers, and puts
each one in its place in its own layers.

Any model built like it (Llama's way) can be summoned from a folder holding its
``config.json``, ``tokenizer.json`` and ``model.safetensors``:
``sb.summon("path/to/folder")``.

Its serious name is ``from_pretrained``.

Dictionary, section 10.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smolbrain.core import Numbers, zeros
from smolbrain.data.datasets.registry import RemoteFile, cache_folder, fetch
from smolbrain.errors import BadFileError, NotFoundError
from smolbrain.layers import KeepItSteady, ThinkingBlock, WordToNumbers
from smolbrain.llm.blabber import Blabber, Design
from smolbrain.llm.chat import ChatStyle
from smolbrain.llm.tokenizer import Chopper
from smolbrain.storage import read_smol

__all__ = ["KNOWN", "from_pretrained", "summon"]

_SMOLLM = (
    "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/"
    "12fd25f77366fa6b3b4b768ec3050bf629380bac/"
)


@dataclass(frozen=True)
class Known:
    """A brain smolbrain knows where to find."""

    about: str
    config: RemoteFile
    chopper: RemoteFile
    numbers: RemoteFile


#: The brains ``sb.summon`` can download by name.
KNOWN: dict[str, Known] = {
    "smollm2-135m": Known(
        about="SmolLM2-135M-Instruct, by Hugging Face (Apache 2.0)",
        config=RemoteFile(
            "smollm2-135m/config.json",
            _SMOLLM + "config.json",
            "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
            "1 KB",
        ),
        chopper=RemoteFile(
            "smollm2-135m/tokenizer.json",
            _SMOLLM + "tokenizer.json",
            "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
            "2.0 MB",
        ),
        numbers=RemoteFile(
            "smollm2-135m/model.safetensors",
            _SMOLLM + "model.safetensors",
            "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
            "257 MB",
        ),
    ),
}

#: How many pieces a summoned brain reads at once, unless told otherwise.
CONTEXT = 2048


def summon(name: str | Path, *, context: int = CONTEXT, quiet: bool = False) -> Blabber:
    """A brain that already learned: ``"smollm2-135m"``, or a folder holding one.

    ``context``: how many pieces it reads at once, at most (``remember_up_to``).
    """
    folder, label, about = _files(name)
    config = _config(folder / "config.json")
    chopper = chopper_from_file(folder / "tokenizer.json")
    design = _design(config)
    bro = Blabber(label, size=label, context=context, chopper=chopper, design=design)
    numbers = read_smol(folder / "model.safetensors").numbers
    _put_numbers(bro, numbers, config)
    if "<|im_start|>" in chopper.special and "<|im_end|>" in chopper.special:
        bro.chat_style = ChatStyle()
    count = sum(n.size for n in numbers.values())
    bro.diary.write(
        "size",
        f"it was summoned: {about}. {design.blocks} thinking blocks of {design.heads} heads, "
        f"{design.numbers} numbers per piece, {count:,} numbers that already learned.",
    )
    bro.diary.write("chopper", f"it cuts text with its own {chopper}.")
    if not quiet:
        chats = " it learned to chat." if bro.chat_style is not None else ""
        print(f'summoned "{label}": {about}, {count:,} numbers.{chats}')
    return bro


#: Serious alias of :func:`summon`.
from_pretrained = summon


def chopper_from_file(path: Path) -> Chopper:
    """The chopper of a ``tokenizer.json`` file (byte-pair encoding, from bytes)."""
    found = _json(path)
    model = found.get("model") or {}
    if model.get("type") != "BPE" or "ByteLevel" not in json.dumps(found.get("pre_tokenizer")):
        raise BadFileError(
            f'"{path}" describes a chopper smolbrain can\'t use: only byte-pair encoding '
            "from bytes (like GPT-2, Llama 3 and SmolLM) is known.",
            try_this="summon a brain whose tokenizer.json says BPE and ByteLevel",
        )
    vocab: dict[str, int] = model["vocab"]
    special = {token["content"]: token["id"] for token in found.get("added_tokens", [])}
    size = max([*vocab.values(), *special.values()]) + 1
    pieces = [""] * size
    for piece, number in {**vocab, **special}.items():
        pieces[number] = piece
    glued: list[tuple[int, int]] = []
    made: list[int] = []
    for merge in model["merges"]:
        left, right = merge.split(" ") if isinstance(merge, str) else merge
        glued.append((vocab[left], vocab[right]))
        made.append(vocab[left + right])
    digits = '"individual_digits": true' in json.dumps(found.get("pre_tokenizer"))
    return Chopper(
        pieces,
        glued,
        made=made,
        from_bytes=True,
        special=sorted(special, key=special.__getitem__),
        digits_alone=digits,
    )


def _files(name: str | Path) -> tuple[Path, str, str]:
    """The folder holding the three files, the brain's name, and who made it."""
    if isinstance(name, str) and name in KNOWN:
        known = KNOWN[name]
        for file in (known.config, known.chopper, known.numbers):
            fetch(file, name)
        return cache_folder() / name, name, known.about
    folder = Path(name).expanduser()
    if folder.is_dir():
        missing = [
            file
            for file in ("config.json", "tokenizer.json", "model.safetensors")
            if not (folder / file).is_file()
        ]
        if missing:
            raise NotFoundError(
                f'the folder "{folder}" has no {missing[0]}: a brain to summon needs '
                "config.json, tokenizer.json and model.safetensors.",
                try_this="download the three files of the model into that folder",
            )
        return folder, folder.name, f"from the folder {folder}"
    raise NotFoundError(
        f'I don\'t know a brain called "{name}", and there is no folder with that name.',
        try_this="sb.summon(" + ", ".join(f'"{known}"' for known in KNOWN) + "), or a folder",
    )


def _json(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise BadFileError(
            f'"{path}" can\'t be read as JSON ({error}).',
            try_this="download the file again",
        ) from error
    if not isinstance(found, dict):
        raise BadFileError(f'"{path}" is not what I expected.', try_this="download it again")
    return found


def _config(path: Path) -> dict[str, Any]:
    config = _json(path)
    if config.get("model_type") != "llama":
        raise BadFileError(
            f'"{path}" describes a brain of the kind "{config.get("model_type")}": smolbrain '
            "knows how to summon the ones built like Llama (Llama, SmolLM...).",
            try_this="summon a model whose config.json says model_type: llama",
        )
    return config


def _design(config: dict[str, Any]) -> Design:
    heads = int(config["num_attention_heads"])
    shared = int(config.get("num_key_value_heads", heads))
    return Design(
        numbers=int(config["hidden_size"]),
        blocks=int(config["num_hidden_layers"]),
        heads=heads,
        middle=int(config["intermediate_size"]),
        gated=True,
        share_labels=None if shared == heads else shared,
        spins=True,
        spin_speed=float(config.get("rope_theta", 10_000.0)),
        center=False,
        biases=False,
    )


def _put_numbers(bro: Blabber, numbers: dict[str, Numbers], config: dict[str, Any]) -> None:
    """Each number of the file, in its place: Hugging Face's names, smolbrain's layers.

    Their tables are written (outputs, inputs); smolbrain's are (inputs, outputs):
    each one is turned (transposed) on the way in.
    """

    def take(name: str) -> Numbers:
        if name not in numbers:
            raise BadFileError(
                f'the numbers of this brain have no "{name}".',
                try_this="summon a model built like Llama, with its own model.safetensors",
            )
        return numbers[name]

    def table(name: str) -> Numbers:
        return Numbers(take(name).data.T, blame_me=True)

    def scale(name: str) -> Numbers:
        return Numbers(take(name).data, blame_me=True)

    first = bro.layers[0]
    assert isinstance(first, WordToNumbers)
    first.weights = Numbers(take("model.embed_tokens.weight").data, blame_me=True)
    blocks = [layer for layer in bro.layers if isinstance(layer, ThinkingBlock)]
    for i, block in enumerate(blocks):
        start = f"model.layers.{i}."
        block.steady_before_looking.scale = scale(start + "input_layernorm.weight")
        block.attention.questions = table(start + "self_attn.q_proj.weight")
        block.attention.labels = table(start + "self_attn.k_proj.weight")
        block.attention.contents = table(start + "self_attn.v_proj.weight")
        block.attention.mix = table(start + "self_attn.o_proj.weight")
        block.steady_before_thinking.scale = scale(start + "post_attention_layernorm.weight")
        block.gate_weights = table(start + "mlp.gate_proj.weight")
        block.wide_weights = table(start + "mlp.up_proj.weight")
        block.back_weights = table(start + "mlp.down_proj.weight")
    last = bro.layers[-1]
    assert isinstance(last, KeepItSteady)
    last.scale = scale("model.norm.weight")
    answers = bro.answer_layer
    assert answers is not None
    # Many models use the same table to read pieces and to answer them ("tied").
    # smolbrain keeps two copies: simpler, and it costs only memory.
    tied = config.get("tie_word_embeddings", False) or "lm_head.weight" not in numbers
    answers.weights = table("model.embed_tokens.weight" if tied else "lm_head.weight")
    answers.biases = zeros(answers.count, blame_me=True)
