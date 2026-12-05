"""Whole texts (chapter 11): from_text, split, peek, and the shakespeare dataset."""

from pathlib import Path

import pytest

import smolbrain as sb
from smolbrain.data import datasets
from smolbrain.data.datasets.registry import RemoteFile

POEM = "Shall I compare thee\nto a summer's day?\nThou art more lovely\n"


def test_from_text(tmp_path: Path) -> None:
    file = tmp_path / "poem.txt"
    file.write_text(POEM, encoding="utf-8")
    text = sb.from_text(file)
    assert text.text == POEM
    assert text.name == "poem"
    assert len(text) == len(POEM)
    assert str(text) == POEM
    assert repr(text) == 'Text("poem": 61 characters)'
    assert sb.from_text(str(file), name="sonnet").name == "sonnet"
    assert sb.TextDataset is sb.from_text


def test_from_text_explains_its_mistakes(tmp_path: Path) -> None:
    with pytest.raises(sb.BadDataError, match="there is no file"):
        sb.from_text(tmp_path / "nothing.txt")
    (tmp_path / "empty.txt").write_text("")
    with pytest.raises(sb.BadDataError, match="is empty"):
        sb.from_text(tmp_path / "empty.txt")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe\xfa")
    with pytest.raises(sb.BadDataError, match="UTF-8") as error:
        sb.from_text(tmp_path / "image.png")
    assert error.value.try_this is not None
    assert ".txt" in error.value.try_this


def test_split_keeps_the_end_of_a_text() -> None:
    text = sb.Text("abcdefghij", "letters")
    learn, later = sb.split(text, keep_for_later=0.3)
    assert (learn.text, later.text) == ("abcdefg", "hij")
    assert later.name == "letters"
    with pytest.raises(sb.BadDataError, match="between 0 and 1"):
        sb.split(text, keep_for_later=1.5)


def test_peek_at_a_text(capsys: pytest.CaptureFixture[str]) -> None:
    sb.peek(sb.Text(POEM, "poem"), 2)
    shown = capsys.readouterr().out
    assert shown.startswith("poem: 61 characters, 12 words, 4 lines")
    assert "  Shall I compare thee\n  to a summer's day?\n" in shown
    assert "lovely" not in shown


def test_shakespeare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    monkeypatch.setenv("SMOLBRAIN_HOME", str(tmp_path / "cache"))
    source = tmp_path / "input.txt"
    source.write_text(POEM, encoding="utf-8")
    fake = RemoteFile(
        "shakespeare.txt", source.as_uri(), hashlib.sha256(source.read_bytes()).hexdigest(), "1 KB"
    )
    monkeypatch.setattr(datasets, "SHAKESPEARE", fake)
    text = sb.datasets.shakespeare()
    assert text == sb.Text(POEM, "shakespeare")
