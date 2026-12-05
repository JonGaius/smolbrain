"""summon (chapter 12): a brain that already learned, read from Hugging Face's files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import smolbrain as sb
from smolbrain.llm.generation import write_after
from smolbrain.llm.summon import KNOWN, chopper_from_file

from .tiny_llama import llama_scores, make_llama


@pytest.fixture
def llama_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "tiny-llama"
    make_llama(folder)
    return folder


def test_summon_reads_a_folder_like_hugging_face(
    llama_folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bro = sb.summon(llama_folder)
    said = capsys.readouterr().out
    assert said.startswith('summoned "tiny-llama": from the folder ')
    assert said.endswith("numbers. it learned to chat.\n")
    assert bro.chat_style is not None
    assert bro.context == 2048
    block = bro.layers[1]
    assert repr(block) == (
        "thinking_block(heads=4, middle=12, gated=True, only_looks_back=True, "
        "share_labels=2, spins=True, size=8)"
    )
    assert repr(bro.layers[-1]) == "keep_it_steady(center=False)"
    assert not any(isinstance(layer, sb.PositionTag) for layer in bro.layers)
    assert sb.from_pretrained is sb.summon
    assert "it was summoned: from the folder" in bro.why()


def test_its_answers_are_the_ones_of_the_original(llama_folder: Path) -> None:
    numbers = make_llama(llama_folder)
    bro = sb.summon(llama_folder, quiet=True)
    ids = bro.chopper.numbers("hello world") if bro.chopper else []
    with sb.no_blame():
        ours = bro.think(sb.Numbers([ids])).data[0]
    expected = llama_scores(numbers, ids)
    assert np.abs(ours - expected).max() < 1e-3


def test_remembering_writes_the_same_as_reading_everything_again(llama_folder: Path) -> None:
    numbers = make_llama(llama_folder)
    bro = sb.summon(llama_folder, quiet=True)
    assert bro.chopper is not None
    written = write_after(bro, "hello", max_pieces=6, weirdness=0)
    # Greedy, the slow way: the whole text read again for each piece.
    ids = bro.chopper.numbers("hello")
    for _ in range(6):
        ids.append(int(llama_scores(numbers, ids)[-1].argmax()))
    assert written == bro.unchop(ids[len(bro.chopper.numbers("hello")) :])
    # Longer than its context: it forgets, and reads the last half again.
    bro.remember_up_to(4)
    seen: list[int] = []
    block = bro.layers[1]
    assert isinstance(block, sb.ThinkingBlock)
    attention = block.attention
    original = attention.think

    def spy(x: sb.Numbers) -> sb.Numbers:
        out = original(x)
        assert attention._memory is not None
        seen.append(attention._memory[0].shape[2])
        return out

    attention.think = spy  # type: ignore[method-assign]
    write_after(bro, "hello world", max_pieces=7, weirdness=0)
    assert max(seen) <= 4
    assert seen[:3] == [4, 2, 3]  # the last 4 pieces, then half of them, then one more


def test_the_chopper_of_a_tokenizer_file(llama_folder: Path) -> None:
    chopper = chopper_from_file(llama_folder / "tokenizer.json")
    assert repr(chopper) == "chopper(265 pieces, 6 glued, from bytes)"
    assert chopper.chop("hello world") == ["hell", "o", "Ġwor", "l", "d"]
    text = "<|im_start|>user\nCafé 42 🙂<|im_end|>"
    numbers = chopper.numbers(text)
    assert numbers[0] == 1
    assert numbers[-1] == 2
    assert chopper.chop("42") == ["4", "2"]  # each digit on its own
    assert chopper.unchop(numbers) == text
    # Half a letter is shown as the replacement character, until the rest comes.
    first = chopper.numbers("é")[:1]
    assert chopper.unchop(first) == "\N{REPLACEMENT CHARACTER}"
    again = sb.Chopper.from_recipe(chopper.recipe())
    assert again.numbers(text) == numbers
    assert again.special == chopper.special


def test_summon_by_name_uses_the_files_already_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SMOLBRAIN_HOME", str(tmp_path))
    make_llama(tmp_path / "smollm2-135m")
    bro = sb.summon("smollm2-135m", quiet=True)
    assert bro.name == "smollm2-135m"
    assert "SmolLM2-135M-Instruct, by Hugging Face" in bro.diary.lines["size"]
    assert "smollm2-135m" in KNOWN


def test_summon_explains_what_is_wrong(tmp_path: Path, llama_folder: Path) -> None:
    with pytest.raises(sb.NotFoundError, match='don\'t know a brain called "gpt-9"'):
        sb.summon("gpt-9")
    (tmp_path / "empty").mkdir()
    with pytest.raises(sb.NotFoundError, match=r"has no config\.json"):
        sb.summon(tmp_path / "empty")
    config = json.loads((llama_folder / "config.json").read_text())
    (llama_folder / "config.json").write_text(json.dumps({**config, "model_type": "gpt2"}))
    with pytest.raises(sb.BadFileError, match='of the kind "gpt2"'):
        sb.summon(llama_folder)
    (llama_folder / "config.json").write_text("{not json")
    with pytest.raises(sb.BadFileError, match="can't be read as JSON"):
        sb.summon(llama_folder)
    (llama_folder / "config.json").write_text("[1]")
    with pytest.raises(sb.BadFileError, match="not what I expected"):
        sb.summon(llama_folder)
    (llama_folder / "tokenizer.json").write_text(json.dumps({"model": {"type": "WordPiece"}}))
    with pytest.raises(sb.BadFileError, match="only byte-pair encoding"):
        chopper_from_file(llama_folder / "tokenizer.json")


def test_summon_needs_every_number(tmp_path: Path) -> None:
    from .tiny_llama import write_bfloat16

    folder = tmp_path / "broken"
    numbers = make_llama(folder)
    del numbers["model.norm.weight"]
    write_bfloat16(folder / "model.safetensors", numbers)
    with pytest.raises(sb.BadFileError, match=r'have no "model\.norm\.weight"'):
        sb.summon(folder, quiet=True)


def test_an_untied_answer_table(tmp_path: Path) -> None:
    from .tiny_llama import write_bfloat16

    folder = tmp_path / "untied"
    numbers = make_llama(folder)
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "tie_word_embeddings": False}))
    numbers["lm_head.weight"] = numbers["model.embed_tokens.weight"] * 2
    write_bfloat16(folder / "model.safetensors", numbers)
    bro = sb.summon(folder, quiet=True)
    assert bro.answer_layer is not None
    assert bro.answer_layer.weights is not None
    assert np.allclose(bro.answer_layer.weights.data, numbers["lm_head.weight"].T)
