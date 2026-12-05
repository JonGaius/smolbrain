"""The ``.smol`` file: a brain's numbers, and the words to rebuild it.

A ``.smol`` file is three parts, one after the other:

1. 8 bytes: how long part 2 is (a whole number, smallest byte first);
2. a description, as text (JSON): the name, shape and place of every group of
   numbers, and the brain's *recipe* (its layers, what it answers...);
3. the numbers themselves, as raw bytes, one group after the other.

That's the *safetensors* format, used all over the deep learning world: other
tools can open a ``.smol`` file and find its numbers. smolbrain adds two things
inside the description: the recipe, and a fingerprint (SHA-256) of the numbers,
to notice a damaged file.

Why not Python's ``pickle``, like many libraries? Because opening a pickle file
can run any code hidden inside it. A ``.smol`` file holds only numbers and
words: opening one can never run anything.

Dictionary, section 11.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smolbrain.backend import get_backend
from smolbrain.core import Numbers
from smolbrain.errors import BadFileError, NotFoundError

__all__ = ["SmolFile", "read_smol", "write_smol"]

#: The safetensors names of the kinds of numbers smolbrain stores.
DTYPES = {
    "float16": "F16",
    "float32": "F32",
    "float64": "F64",
    "int8": "I8",
    "int16": "I16",
    "int32": "I32",
    "int64": "I64",
    "uint8": "U8",
    "bool": "BOOL",
}
_FROM_NAME = {name: dtype for dtype, name in DTYPES.items()}
#: Bytes taken by one number of each kind.
SIZES = {"F16": 2, "F32": 4, "F64": 8, "I8": 1, "I16": 2, "I32": 4, "I64": 8, "U8": 1, "BOOL": 1}
#: Read, but never written: bfloat16, the 16-bit numbers of models made elsewhere.
#: They are read as float32 (each one is the first half of a float32).
SIZES["BF16"] = 2
#: A description longer than this is not a real one: the file is something else.
LONGEST_DESCRIPTION = 100_000_000


@dataclass
class SmolFile:
    """What :func:`read_smol` found in a file."""

    #: Every group of numbers, by name.
    numbers: dict[str, Numbers]
    #: The recipe written by smolbrain, or ``None`` for numbers saved by another tool.
    about: dict[str, Any] | None
    #: The size of the file, in bytes.
    size: int


def write_smol(path: Path, numbers: Mapping[str, Numbers], about: Mapping[str, Any]) -> int:
    """Write ``numbers`` and the recipe ``about`` to ``path``. Returns the file's size.

    The file is first written next to the real one, then renamed: if something goes
    wrong halfway, the previous version of the file is still there, untouched.
    """
    backend = get_backend()
    description: dict[str, Any] = {}
    chunks: list[bytes] = []
    start = 0
    for name, value in numbers.items():
        raw = backend.to_bytes(value.data)
        description[name] = {
            "dtype": _kind_of(name, value.dtype),
            "shape": list(value.shape),
            "data_offsets": [start, start + len(raw)],
        }
        chunks.append(raw)
        start += len(raw)
    data = b"".join(chunks)
    description["__metadata__"] = {
        "format": "smolbrain",
        "fingerprint": hashlib.sha256(data).hexdigest(),
        "smolbrain": json.dumps(dict(about), ensure_ascii=False),
    }
    text = json.dumps(description, ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 8)  # the numbers start at a multiple of 8 bytes
    whole = len(text).to_bytes(8, "little") + text + data

    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".draft")
    draft.write_bytes(whole)
    os.replace(draft, path)
    return len(whole)


def read_smol(path: Path) -> SmolFile:
    """Read a ``.smol`` file (or any safetensors file). Opening it never runs code."""
    if not path.is_file():
        raise NotFoundError(
            f'there is no file "{path}".' + _did_you_mean(path), try_this=_where(path)
        )
    whole = path.read_bytes()
    description = _description(path, whole)
    start = 8 + int.from_bytes(whole[:8], "little")
    data = whole[start:]
    metadata = description.pop("__metadata__", None) or {}
    fingerprint = metadata.get("fingerprint")
    if fingerprint is not None and fingerprint != hashlib.sha256(data).hexdigest():
        raise BadFileError(
            f'"{path}" is damaged: its numbers don\'t match the fingerprint written when it was '
            "kept.",
            try_this="get the file again, or keep the brain again with bro.keep()",
        )
    numbers = {name: _numbers(path, name, entry, data) for name, entry in description.items()}
    about = json.loads(metadata["smolbrain"]) if "smolbrain" in metadata else None
    return SmolFile(numbers=numbers, about=about, size=len(whole))


# ---------------------------------------------------------------- helpers


def _kind_of(name: str, dtype: str) -> str:
    if dtype not in DTYPES:
        raise BadFileError(
            f'"{name}" holds numbers of the kind {dtype}, which a .smol file can\'t store.',
            try_this="one of: " + ", ".join(DTYPES),
        )
    return DTYPES[dtype]


def _description(path: Path, whole: bytes) -> dict[str, Any]:
    """Part 2 of the file, read and checked. Anything strange means: not a .smol file."""
    length = int.from_bytes(whole[:8], "little") if len(whole) >= 8 else -1
    try:
        if not 0 < length <= min(len(whole) - 8, LONGEST_DESCRIPTION):
            raise ValueError
        description = json.loads(whole[8 : 8 + length].decode("utf-8"))
        if not isinstance(description, dict):
            raise ValueError
    except (ValueError, UnicodeDecodeError):
        raise BadFileError(
            f'"{path}" is not a .smol file: it doesn\'t start with the description of its numbers.',
            try_this="a .smol file is made by bro.keep(file). check the file name",
        ) from None
    return description


def _numbers(path: Path, name: str, entry: Any, data: bytes) -> Numbers:
    try:
        kind, shape = entry["dtype"], [int(size) for size in entry["shape"]]
        begin, end = (int(offset) for offset in entry["data_offsets"])
        if kind not in SIZES or end - begin != math.prod(shape) * SIZES[kind] or end > len(data):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise BadFileError(
            f'"{path}" is damaged: the description of "{name}" doesn\'t match its numbers.',
            try_this="get the file again, or keep the brain again with bro.keep()",
        ) from None
    if kind == "BF16":
        array = get_backend().read_bfloat16(data[begin:end], tuple(shape))
        return Numbers(array, dtype="float32")
    dtype = _FROM_NAME[kind]
    array = get_backend().read_bytes(data[begin:end], tuple(shape), dtype)
    return Numbers(array, dtype=dtype)


def _did_you_mean(path: Path) -> str:
    folder = path.parent
    if not folder.is_dir():
        return ""
    names = [entry.name for entry in folder.iterdir() if entry.is_file()]
    close = difflib.get_close_matches(path.name, names, n=1)
    return f' did you mean "{path.with_name(close[0])}"?' if close else ""


def _where(path: Path) -> str:
    if path.is_absolute():
        return "check the folder and the name of the file"
    return f"files are looked for from the folder {Path.cwd()}"
