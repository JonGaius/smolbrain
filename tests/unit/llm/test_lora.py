"""Learning a bit more (chapter 12): dont_touch, LoRA, QLoRA, merging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import smolbrain as sb
from smolbrain.efficiency import Squeezed
from smolbrain.layers import LittleChange
from smolbrain.llm.lora import little_changes_of

from .tiny_llama import make_llama

PAIRS = [("hello", "world"), ("hell", "o world")]


@pytest.fixture
def llama_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "tiny-llama"
    make_llama(folder)
    return folder


@pytest.fixture
def chatty(llama_folder: Path) -> sb.Blabber:
    sb.same_luck(0)
    return sb.summon(llama_folder, quiet=True)


def scores(bro: sb.Blabber, text: str = "hello world") -> NDArray[np.float32]:
    assert bro.chopper is not None
    with sb.no_blame():
        found: NDArray[np.float32] = bro.think(sb.Numbers([bro.chopper.numbers(text)])).data
    return found


def test_little_changes_start_by_changing_nothing() -> None:
    sb.same_luck(0)
    change = LittleChange(6, 4, rank=2)
    assert repr(change) == "little_change(rank=2)"
    assert change.down.shape == (6, 2)
    assert change.up.shape == (2, 4)
    assert change.strength == 8
    assert np.all(change(sb.random(3, 5, 6)).data == 0)
    assert change.as_table().shape == (6, 4)


def test_it_learns_only_its_little_changes(chatty: sb.Blabber) -> None:
    before = {name: n.data.copy() for name, n in chatty.what_it_knows().items()}
    first = scores(chatty)
    history = chatty.learn_a_bit_more(PAIRS * 2, times=3, quiet=True)
    assert history.losses[-1] < history.losses[0]
    changes = little_changes_of(chatty)
    assert len(changes) == 2 * 2  # questions and contents, in 2 blocks
    for name, numbers in chatty.what_it_knows().items():
        if "little_changes" in name:
            assert numbers.blame_me
        else:
            assert not numbers.blame_me
            assert np.array_equal(numbers.data, before[name]), name
    assert not np.allclose(scores(chatty), first)
    assert "little changes of rank 8 (LoRA)" in chatty.why()
    assert "of its attentions: 448 numbers learn (8.14% of 5,505)" in chatty.why()
    assert sb.Blabber.finetune is sb.Blabber.learn_a_bit_more


def test_only_the_answers_are_learned(chatty: sb.Blabber) -> None:
    data = chatty._conversations(PAIRS, window=128)
    assert chatty.chopper is not None
    answers = data.answers.tolist()
    asked = chatty.chopper.numbers(
        "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging "
        "Face<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    )
    told = chatty.chopper.numbers("world<|im_end|>")
    assert answers[0][: len(asked) - 1] == [-1] * (len(asked) - 1)
    assert answers[0][len(asked) - 1 : len(asked) - 1 + len(told)] == told
    assert data.inputs.shape[0] == 2
    with pytest.raises(sb.BadDataError, match="longer than a window of 8"):
        chatty.learn_a_bit_more(PAIRS, window=8)


def test_merging_keeps_what_it_learned(chatty: sb.Blabber) -> None:
    chatty.learn_a_bit_more(PAIRS, times=2, quiet=True)
    learned = scores(chatty)
    chatty.merge_what_it_learned()
    assert little_changes_of(chatty) == []
    assert np.allclose(scores(chatty), learned, atol=1e-4)
    assert all(n.blame_me for n in chatty.learnable())
    assert chatty.learnable()
    assert "were merged into its tables" in chatty.why()
    assert sb.Blabber.merge_lora is sb.Blabber.merge_what_it_learned
    with pytest.raises(sb.NoDataError, match="no little changes to merge"):
        chatty.merge_what_it_learned()


def test_qlora_learns_on_squeezed_tables(
    llama_folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sb.same_luck(0)
    squeezed = sb.summon(llama_folder, quiet=True, context=64)
    squeezed.squeeze(4, quiet=True)
    with pytest.raises(sb.WrongThingError, match="squeezed"):
        squeezed.be_wrong_less("hello world " * 30, quiet=True)
    sb.same_luck(0)
    fresh = sb.summon(llama_folder, quiet=True)
    room = fresh.weigh().in_memory
    history = fresh.learn_a_bit_more(PAIRS, times=2, fit_in=room // 2)
    assert "squeezed to 8 bits" in capsys.readouterr().out
    assert history.losses[-1] < history.losses[0]
    assert any(isinstance(n, Squeezed) for n in fresh.what_it_knows().values())
    assert all(not isinstance(n, Squeezed) for n in fresh.what_it_knows().values() if n.blame_me)
    with pytest.raises(sb.WrongThingError, match="can't take in what it learned"):
        fresh.merge_what_it_learned()


def test_a_brain_with_little_changes_is_kept_whole(chatty: sb.Blabber, tmp_path: Path) -> None:
    chatty.learn_a_bit_more(PAIRS, times=1, quiet=True)
    chatty.squeeze(4, quiet=True)
    chatty.keep(tmp_path / "tuned", quiet=True)
    again = sb.open(tmp_path / "tuned")
    assert isinstance(again, sb.Blabber)
    assert len(little_changes_of(again)) == 4
    assert np.allclose(scores(again), scores(chatty), atol=1e-5)
    assert again._untouched == chatty._untouched
    again.learn_a_bit_more(PAIRS, times=1, quiet=True)  # it can go on learning


def test_learn_a_bit_more_from_text_and_folders(tmp_path: Path) -> None:
    sb.same_luck(0)
    bard = sb.Blabber("bard", context=8)
    bard.here_is_stuff("to be or not to be " * 20, quiet=True)
    bard.be_wrong_less(quiet=True)
    history = bard.learn_a_bit_more("to be or not " * 20, window=8, quiet=True)
    assert len(history.losses) == 1
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text("not to be " * 20)
    (notes / "b.md").write_text("or not " * 20)
    bard.learn_a_bit_more(notes, window=8, check_with="to be " * 20, quiet=True)
    assert len(bard.history.check_losses) == 1
    (tmp_path / "empty").mkdir()
    with pytest.raises(sb.NoDataError, match=r"no \.txt or \.md files"):
        bard.learn_a_bit_more(tmp_path / "empty")
    with pytest.raises(sb.BadDataError, match="from 2 to its context"):
        bard.learn_a_bit_more("to be", window=9)
    with pytest.raises(sb.WrongThingError, match="never learned to chat"):
        bard.learn_a_bit_more([("q", "a")], window=8)
    with pytest.raises(sb.WrongThingError, match='no table called "wings"'):
        sb.Blabber("other", context=8, chopper=bard.chopper).learn_a_bit_more(
            "to be or not " * 20, window=8, where=("wings",)
        )


def test_dont_touch_and_touch_again() -> None:
    sb.same_luck(0)
    bro = sb.Brain("flowers")
    bro.thinks_with(8, 8)
    bro.here_is_stuff(sb.datasets.flowers())
    bro.be_wrong_less(times=1, quiet=True)
    first = bro.layers[0]
    assert isinstance(first, sb.Neurons)
    assert first.weights is not None
    before = first.weights.data.copy()
    bro.dont_touch(bro.layers[:-1])
    assert "groups of its numbers don't learn anymore" in bro.why()
    bro.be_wrong_less(times=2, quiet=True)
    assert np.array_equal(first.weights.data, before)
    assert bro.answer_layer is not None
    assert bro.answer_layer.weights is not None
    assert bro.answer_layer.weights.blame_me
    bro.touch_again()
    assert first.weights.blame_me
    assert "don't learn anymore" not in bro.why()
    assert sb.Brain.freeze is sb.Brain.dont_touch
    assert sb.Brain.unfreeze is sb.Brain.touch_again
    with pytest.raises(sb.WrongThingError, match="takes layers"):
        bro.dont_touch("everything")  # type: ignore[arg-type]
    bro.dont_touch()
    assert not bro.learnable()
