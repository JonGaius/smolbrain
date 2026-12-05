"""A tiny brain built like Llama, written in a folder as Hugging Face would."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from smolbrain.llm.tokenizer import BYTE_LETTERS

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
MERGES = [("h", "e"), ("l", "l"), ("he", "ll"), ("Ġ", "w"), ("o", "r"), ("Ġw", "or")]

#: The sizes of the tiny brain.
CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "intermediate_size": 12,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-5,
    "tie_word_embeddings": True,
}


def tokenizer_json() -> dict[str, Any]:
    vocab: dict[str, int] = {piece: i for i, piece in enumerate(SPECIAL)}
    for letter in BYTE_LETTERS.values():
        vocab[letter] = len(vocab)
    for left, right in MERGES:
        vocab[left + right] = len(vocab)
    return {
        "added_tokens": [{"id": i, "content": piece} for i, piece in enumerate(SPECIAL)],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Digits", "individual_digits": True},
                {"type": "ByteLevel", "add_prefix_space": False},
            ],
        },
        "model": {
            "type": "BPE",
            "vocab": {k: v for k, v in vocab.items() if k not in SPECIAL},
            "merges": [f"{a} {b}" for a, b in MERGES],
        },
    }


def random_numbers(vocab: int, seed: int = 0) -> dict[str, NDArray[Any]]:
    rng = np.random.default_rng(seed)
    size, middle = CONFIG["hidden_size"], CONFIG["intermediate_size"]
    each = size // CONFIG["num_attention_heads"]
    shared = each * CONFIG["num_key_value_heads"]

    def table(rows: int, cols: int) -> NDArray[Any]:
        return (rng.standard_normal((rows, cols)) * 0.5).astype(np.float32)

    found = {"model.embed_tokens.weight": table(vocab, size)}
    for i in range(CONFIG["num_hidden_layers"]):
        start = f"model.layers.{i}."
        found[start + "input_layernorm.weight"] = (1 + 0.1 * rng.standard_normal(size)).astype(
            np.float32
        )
        found[start + "post_attention_layernorm.weight"] = np.ones(size, np.float32)
        found[start + "self_attn.q_proj.weight"] = table(size, size)
        found[start + "self_attn.k_proj.weight"] = table(shared, size)
        found[start + "self_attn.v_proj.weight"] = table(shared, size)
        found[start + "self_attn.o_proj.weight"] = table(size, size)
        found[start + "mlp.gate_proj.weight"] = table(middle, size)
        found[start + "mlp.up_proj.weight"] = table(middle, size)
        found[start + "mlp.down_proj.weight"] = table(size, middle)
    found["model.norm.weight"] = np.ones(size, np.float32)
    # Rounded to what bfloat16 can hold, so that reading them back gives the same.
    return {
        name: (value.view(np.uint32) & 0xFFFF0000).view(np.float32) for name, value in found.items()
    }


def write_bfloat16(path: Path, numbers: dict[str, NDArray[Any]]) -> None:
    header: dict[str, Any] = {}
    chunks, start = [], 0
    for name, value in numbers.items():
        raw = (value.view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(value.shape),
            "data_offsets": [start, start + len(raw)],
        }
        chunks.append(raw)
        start += len(raw)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(chunks))


def make_llama(folder: Path, seed: int = 0) -> dict[str, NDArray[Any]]:
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer = tokenizer_json()
    vocab = len(SPECIAL) + len(tokenizer["model"]["vocab"])
    (folder / "config.json").write_text(json.dumps({**CONFIG, "vocab_size": vocab}))
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer))
    numbers = random_numbers(vocab, seed)
    write_bfloat16(folder / "model.safetensors", numbers)
    return numbers


def llama_scores(numbers: dict[str, NDArray[Any]], ids: list[int]) -> NDArray[Any]:
    """What the tiny brain answers, computed the way Hugging Face does, in plain NumPy."""
    size = CONFIG["hidden_size"]
    heads, shared = CONFIG["num_attention_heads"], CONFIG["num_key_value_heads"]
    each = size // heads

    def rms(x: NDArray[Any], w: NDArray[Any]) -> NDArray[Any]:
        steady: NDArray[Any] = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w
        return steady

    count = len(ids)
    turns = CONFIG["rope_theta"] ** (-np.arange(0, each, 2) / each)
    angles = np.outer(np.arange(count), turns)
    angles = np.concatenate([angles, angles], -1)
    cos, sin = np.cos(angles), np.sin(angles)

    def rotate(x: NDArray[Any]) -> NDArray[Any]:
        half = x.shape[-1] // 2
        return np.concatenate([-x[..., half:], x[..., :half]], -1)

    x = numbers["model.embed_tokens.weight"][ids].astype(np.float64)
    for i in range(CONFIG["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = rms(x, numbers[p + "input_layernorm.weight"])
        q = (h @ numbers[p + "self_attn.q_proj.weight"].T).reshape(count, heads, each)
        k = (h @ numbers[p + "self_attn.k_proj.weight"].T).reshape(count, shared, each)
        v = (h @ numbers[p + "self_attn.v_proj.weight"].T).reshape(count, shared, each)
        q, k, v = q.transpose(1, 0, 2), k.transpose(1, 0, 2), v.transpose(1, 0, 2)
        q = q * cos + rotate(q) * sin
        k = k * cos + rotate(k) * sin
        k = np.repeat(k, heads // shared, 0)
        v = np.repeat(v, heads // shared, 0)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(each)
        s = np.where(np.triu(np.ones((count, count)), 1) > 0, -1e9, s)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = (s @ v).transpose(1, 0, 2).reshape(count, size)
        x = x + o @ numbers[p + "self_attn.o_proj.weight"].T
        h = rms(x, numbers[p + "post_attention_layernorm.weight"])
        g = h @ numbers[p + "mlp.gate_proj.weight"].T
        u = h @ numbers[p + "mlp.up_proj.weight"].T
        x = x + (g / (1 + np.exp(-g)) * u) @ numbers[p + "mlp.down_proj.weight"].T
    x = rms(x, numbers["model.norm.weight"])
    scores: NDArray[Any] = x @ numbers["model.embed_tokens.weight"].T
    return scores
