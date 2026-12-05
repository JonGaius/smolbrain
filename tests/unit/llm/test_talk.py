"""Talking (chapter 12): act_like, talk_with, talk, remember_up_to."""

from __future__ import annotations

from pathlib import Path

import pytest

import smolbrain as sb
from smolbrain.llm.chat import ChatStyle, as_messages, chat_text

from .tiny_llama import make_llama


@pytest.fixture
def llama_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "tiny-llama"
    make_llama(folder)
    return folder


@pytest.fixture
def chatty(llama_folder: Path) -> sb.Blabber:
    sb.same_luck(0)
    return sb.summon(llama_folder, quiet=True)


def test_a_conversation_is_one_text() -> None:
    style = ChatStyle()
    assert chat_text(style, "You are kind.", [("user", "Hi!")]) == (
        "<|im_start|>system\nYou are kind.<|im_end|>\n"
        "<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n"
    )


def test_conversations_in_every_shape() -> None:
    assert as_messages("Hi!") == [("user", "Hi!")]
    assert as_messages(["Hi!", "Hello.", "How are you?"]) == [
        ("user", "Hi!"),
        ("assistant", "Hello."),
        ("user", "How are you?"),
    ]
    assert as_messages([{"role": "system", "content": "Be kind."}, ("you", "Hi")]) == [
        ("system", "Be kind."),
        ("user", "Hi"),
    ]
    with pytest.raises(sb.WrongThingError, match="needs a conversation"):
        as_messages([])
    with pytest.raises(sb.WrongThingError, match="can't tell who said what"):
        as_messages([42])
    with pytest.raises(sb.BadDataError, match='comes from "robot"'):
        as_messages([("robot", "beep")])
    with pytest.raises(sb.BadDataError, match="nothing to answer"):
        as_messages(["Hi!", "Hello."])


def test_talk_with_answers(chatty: sb.Blabber) -> None:
    answer = chatty.talk_with("hello", max_pieces=5)
    assert isinstance(answer, str)
    assert answer == answer.strip()
    again = chatty.chat_with(["hello", answer, "world"], max_pieces=3, weirdness=0)
    assert isinstance(again, str)


def test_act_like_writes_the_first_message(chatty: sb.Blabber) -> None:
    chatty.act_like("a grumpy librarian")
    assert chatty.role == "You are a grumpy librarian."
    chatty.act_like("Answer in French.")
    assert chatty.role == "Answer in French."
    assert "it acts like this" in chatty.why()
    assert sb.Blabber.system_prompt is sb.Blabber.act_like
    with pytest.raises(sb.BadDataError, match="needs who to be"):
        chatty.act_like("  ")


def test_old_messages_are_forgotten_when_too_long(chatty: sb.Blabber) -> None:
    chatty.remember_up_to(60)
    assert chatty.context == 60
    assert "it reads up to 60 pieces at once" in chatty.why()
    long = ["hello world " * 3] * 5
    assert isinstance(chatty.talk_with(long, max_pieces=4), str)
    assert sb.Blabber.context_length is sb.Blabber.remember_up_to
    with pytest.raises(sb.BadDataError, match="at least 2"):
        chatty.remember_up_to(1)


def test_talk_in_the_terminal(
    chatty: sb.Blabber, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    said = iter(["hello", "world", "bye"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(said))
    chatty.talk(max_pieces=3)
    out = capsys.readouterr().out
    assert out.startswith('talking with "tiny-llama". an empty line, or "bye", to stop.')
    assert out.count("tiny-llama: ") == 2

    def ended(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", ended)
    assert chatty.chat_with() is None


def test_a_bard_never_learned_to_chat() -> None:
    sb.same_luck(0)
    bard = sb.Blabber("bard", context=8)
    bard.here_is_stuff("to be or not to be " * 10, quiet=True)
    with pytest.raises(sb.WrongThingError, match="never learned to chat"):
        bard.talk_with("hello")
    with pytest.raises(sb.WrongThingError, match="never learned to chat"):
        bard.act_like("a poet")
    bard.remember_up_to(8)
    bard._built()
    with pytest.raises(sb.BadDataError, match="only learned 8 places"):
        bard.remember_up_to(9)


def test_a_chatty_brain_is_kept_with_its_role(chatty: sb.Blabber, tmp_path: Path) -> None:
    chatty.act_like("a poet")
    chatty.keep(tmp_path / "chatty", quiet=True)
    again = sb.open(tmp_path / "chatty")
    assert isinstance(again, sb.Blabber)
    assert again.chat_style == chatty.chat_style
    assert again.role == "You are a poet."
    assert again.design == chatty.design
    sb.same_luck(1)
    one = chatty.talk_with("hello", max_pieces=4, weirdness=0)
    assert again.talk_with("hello", max_pieces=4, weirdness=0) == one
