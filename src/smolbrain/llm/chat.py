"""``talk``, ``talk_with``, ``act_like``: conversations.

A language model only ever continues a text. To chat, the conversation is
written as one text, with special pieces that say who speaks::

    <|im_start|>system
    You are a patient teacher.<|im_end|>
    <|im_start|>user
    What is a neuron?<|im_end|>
    <|im_start|>assistant

and the brain continues it: it writes the assistant's message, then its own
``<|im_end|>``, which means "I'm done". A brain learns to do that after its first
training, in a second one, on thousands of conversations written this way. A
brain that never saw any (like the bard of chapter 11) can't chat: it continues
the text, any text.

The first message, the *system* one, says who the brain should be: that's
``act_like``. Its serious name is the *system prompt*, and the way of writing a
conversation is the *chat template* (this one is called ChatML).

Dictionary, section 10.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from smolbrain.errors import BadDataError, WrongThingError
from smolbrain.llm.generation import write_after

if TYPE_CHECKING:
    from smolbrain.llm.blabber import Blabber

__all__ = ["ChatStyle", "as_messages", "chat_text", "reply"]

#: The roles in a conversation, and the other names smolbrain accepts for them.
ROLES = {
    "user": "user",
    "you": "user",
    "assistant": "assistant",
    "bro": "assistant",
    "brain": "assistant",
    "system": "system",
}


@dataclass(frozen=True)
class ChatStyle:
    """How a conversation is written for a brain that learned to chat."""

    #: The piece that starts a message, followed by who speaks.
    start: str = "<|im_start|>"
    #: The piece that ends a message.
    end: str = "<|im_end|>"
    #: Who the brain is, when ``act_like`` was never called.
    usual_role: str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"

    def message(self, role: str, text: str) -> str:
        return f"{self.start}{role}\n{text}{self.end}\n"


def chat_text(style: ChatStyle, role: str, messages: Sequence[tuple[str, str]]) -> str:
    """The whole conversation as one text, ending where the brain starts to answer."""
    written = style.message("system", role)
    written += "".join(style.message(who, text) for who, text in messages)
    return written + f"{style.start}assistant\n"


def as_messages(history: object) -> list[tuple[str, str]]:
    """A conversation, in any of the shapes smolbrain accepts, as (role, text) pairs.

    - one text: a single question;
    - a list of texts: you, then the brain, then you... (it ends with you);
    - a list of ``(role, text)`` pairs, or of ``{"role": ..., "content": ...}``
      dictionaries (the usual shape of chat APIs).
    """
    if isinstance(history, str):
        history = [history]
    if not isinstance(history, (list, tuple)) or not history:
        raise WrongThingError(
            "talk_with() needs a conversation: a question, or a list of messages.",
            try_this='bro.talk_with("What is a neuron?"), or a list: '
            '["Hi!", "Hello! How can I help?", "What is a neuron?"]',
        )
    found: list[tuple[str, str]] = []
    for place, message in enumerate(history):
        found.append(_one_message(place, message))
    if found[-1][0] != "user":
        raise BadDataError(
            "the last message of the conversation is the brain's own: there's nothing to answer.",
            try_this="end the conversation with a message from you (the user)",
        )
    return found


def reply(
    bro: Blabber,
    messages: list[tuple[str, str]],
    *,
    max_pieces: int,
    weirdness: float,
    live: bool,
) -> str:
    """What ``bro`` answers to the conversation ``messages``."""
    style = _needs_chat(bro)
    system = [text for who, text in messages if who == "system"]
    role = system[-1] if system else bro.role or style.usual_role
    talk = [(who, text) for who, text in messages if who != "system"]
    text = chat_text(style, role, talk)
    # Too long to read at once: forget the oldest messages, keep the last one.
    while len(talk) > 1 and bro.count_pieces(text) + max_pieces > bro.context:
        talk = talk[1:]
        text = chat_text(style, role, talk)
    chopper = bro._needs_chopper()
    ends = frozenset(
        chopper.numbers(style.end) + chopper.numbers(style.start) + chopper.numbers("<|endoftext|>")
    )
    written = write_after(
        bro, text, max_pieces=max_pieces, weirdness=weirdness, live=live, ends=ends
    )
    return written.strip()


def _one_message(place: int, message: object) -> tuple[str, str]:
    if isinstance(message, str):
        return ("user" if place % 2 == 0 else "assistant", message)
    if isinstance(message, dict) and "role" in message and "content" in message:
        role, text = message["role"], message["content"]
    elif isinstance(message, (list, tuple)) and len(message) == 2:
        role, text = message
    else:
        raise WrongThingError(
            f"message {place + 1} of the conversation is a {type(message).__name__}: "
            "I can't tell who said what.",
            try_this='a text, a pair ("user", "Hi!"), or {"role": "user", "content": "Hi!"}',
        )
    if role not in ROLES or not isinstance(text, str):
        raise BadDataError(
            f'message {place + 1} comes from "{role}": in a conversation, messages come from '
            '"user" (you), "assistant" (the brain) or "system" (who the brain should be).',
            try_this='("user", "What is a neuron?")',
        )
    return ROLES[role], text


def _needs_chat(bro: Blabber) -> ChatStyle:
    if bro.chat_style is None:
        raise WrongThingError(
            f'brain "{bro.name}" never learned to chat: it only continues text, any text. '
            "a conversation would just be more text to continue.",
            try_this='bro.make_stuff_up("ROMEO:") to let it write, or '
            'sb.summon("smollm2-135m") for a brain that learned to chat',
        )
    return bro.chat_style
