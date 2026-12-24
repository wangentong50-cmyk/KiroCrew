"""Text that comes in from a channel, shortened before it reaches the chat, keeps no part of a credential.

Each test puts a credential across the point where one channel path shortens the text,
drives that path to the text the turn is given, and reads it the way a reader gets it:
redacted. ``test_credential_cut.py`` covers the cut itself.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from kiro_crew.channel_host import deliver
from kiro_crew.discord import transport_dispatch_interactions as dti
from kiro_crew.discord.client_gateway import DiscordTargetMessage
from kiro_crew.security import redact
from kiro_crew.slack import events_block_text as ebt
from kiro_crew.slack import format as slack_format
from kiro_crew.slack import interactions
from kiro_crew.slack import interactions_modals as modals
from kiro_crew.telegram.client import TELEGRAM_MAX_TEXT, TelegramClient
from kiro_crew.testing.synthetic_credentials import github_classic

_SECRET = github_classic()
#: How much of the credential the limit leaves on the kept side.
_KEPT = 24


def _across(limit: int) -> str:
    """A text whose credential starts ``_KEPT`` characters before *limit*."""
    room = limit - _KEPT
    filler = ("word " * (room // 5 + 1))[: room - 1] + " "
    return filler + _SECRET + " more words" * 200


def _clean(text: str) -> None:
    """*text* as its reader gets it holds no piece of the credential, from either end."""
    read = redact(text)
    assert "word" in read
    assert _SECRET[:10] not in read
    assert _SECRET[-10:] not in read


def test_a_telegram_reply_quotes_no_part_of_a_credential() -> None:
    quoted = TelegramClient._reply_context_payload(
        {"reply_to_message": {"text": _across(TELEGRAM_MAX_TEXT)}}
    )
    _clean(quoted)


def test_a_discord_quoted_message_keeps_no_part_of_a_credential() -> None:
    target = DiscordTargetMessage(message_id="1", author_id="2", text=_across(dti._QUOTE_MAX_CHARS))
    _clean(dti._quoted_message_turn(target))


@pytest.mark.parametrize("make", ["plain", "json"])
def test_a_channel_host_event_keeps_no_part_of_a_credential(make: str) -> None:
    text = _across(deliver._TEXT_MAX)
    if make == "plain":
        event = {
            "eventId": "chat:bot-main:1",
            "name": "message.received",
            "cursor": "1",
            "data": {"conversation_id": "C1", "message_id": "m1", "user_id": "U1", "text": text},
        }
        _clean(deliver.event_text("chat", event))
    else:
        _clean(deliver.mcp_event_text("gh", {"eventId": "e", "name": "n", "data": {"body": text}}))


def test_a_slack_bot_attachment_keeps_no_part_of_a_credential() -> None:
    event = {"attachments": [{"fallback": _across(ebt._MAX_RECOVERED_TEXT_CHARS)}]}
    _clean(ebt._extract_trusted_bot_attachment_text(event))


@pytest.mark.asyncio
async def test_a_forwarded_slack_message_keeps_no_part_of_a_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orch = MagicMock()
    orch.slack.views_open = AsyncMock()
    monkeypatch.setattr(interactions, "_orch", orch)
    monkeypatch.setattr(interactions, "_get_forward_callback", lambda: "fwd")
    monkeypatch.setattr(interactions, "is_allowed_user", lambda _u: True)
    payload: dict[str, Any] = {
        "callback_id": "fwd",
        "trigger_id": "t1",
        "user": {"id": "U1"},
        "channel": {"id": "C1"},
        "message": {
            "text": _across(3000),
            "ts": "1.2",
            "user": "U2",
            "files": [{"name": _across(120)}],
        },
    }
    await modals._handle_message_shortcut(payload)
    view = orch.slack.views_open.await_args.args[1]
    _clean(json.loads(view["private_metadata"])["text"])
    _clean(view["blocks"][0]["text"]["text"])
    _clean(json.loads(view["private_metadata"])["files"][0]["name"])


def test_an_over_long_event_id_keeps_the_header_and_no_part_of_a_credential() -> None:
    long_id = "a." * ((200 - _KEPT) // 2) + _SECRET + ".z" * 200
    line = deliver.mcp_event_text("gh", {"eventId": long_id, "name": "n", "data": {"text": "word"}})
    head, _, body = line.rpartition(" ")
    assert body == "word"
    assert head.startswith("[MCP event, untrusted] [gh n] [event a.a.")
    # The redaction placeholder holds brackets; none of them reaches the header.
    assert (head.count("["), head.count("]")) == (3, 3)
    assert _SECRET[:10] not in line


def test_over_long_packed_json_keeps_the_header_and_no_part_of_a_credential() -> None:
    pad = "w," * ((deliver._TEXT_MAX - _KEPT) // 2 - 20)
    data = {"a": "word", "b": pad + _SECRET, "c": "v," * deliver._TEXT_MAX}
    line = deliver.mcp_event_text("gh", {"eventId": "e", "name": "n", "data": data})
    head = '[MCP event, untrusted] [gh n] [event e] {"a":"word","b":"w,'
    assert line.startswith(head)
    assert len(line) > deliver._TEXT_MAX
    assert _SECRET[:10] not in line


@pytest.mark.parametrize("unit", ["a", "中", "あ"])
def test_a_long_name_with_no_space_is_shortened_not_dropped(unit: str) -> None:
    assert deliver.display_name(unit * 100) == unit * deliver.NAME_MAX


def test_a_long_name_keeps_no_part_of_a_credential() -> None:
    name = deliver.display_name("n." * ((deliver.NAME_MAX - _KEPT) // 2) + _SECRET + ".z" * 50)
    assert name.startswith("n.n.")
    assert _SECRET[:10] not in name


@pytest.mark.parametrize("shorten", ["event", "telegram", "discord", "bot", "forwarded_file"])
def test_long_text_with_no_space_keeps_its_start(shorten: str) -> None:
    packed = "intro " + "w," * 20_000
    if shorten == "event":
        out = deliver._framed(packed)
    elif shorten == "telegram":
        out = TelegramClient._reply_context_payload({"reply_to_message": {"text": packed}})
    elif shorten == "discord":
        out = dti._quoted_message_turn(
            DiscordTargetMessage(message_id="1", author_id="2", text=packed)
        )
    elif shorten == "bot":
        out = ebt._extract_trusted_bot_attachment_text({"attachments": [{"fallback": packed}]})
    else:
        out = slack_format.forwarded_files_from_slack([{"name": packed}])[0].name
    assert "intro w,w,w," in out
    assert out.count("w,") >= 100


def test_text_within_its_limit_is_left_as_written() -> None:
    text = f"note [x] {_SECRET} end"
    assert deliver._framed(text) == text
    assert deliver._json_framed(json.dumps({"a": text})) == json.dumps({"a": text})
    assert deliver._token(_SECRET) == _SECRET
    assert deliver.display_name(_SECRET) == _SECRET
    assert _SECRET in TelegramClient._reply_context_payload({"reply_to_message": {"text": text}})
    assert ebt._extract_trusted_bot_attachment_text({"attachments": [{"fallback": text}]}) == text
    assert slack_format.forwarded_files_from_slack([{"name": text}])[0].name == text


def test_no_async_code_frames_an_event_on_the_event_loop() -> None:
    """An over-long event is redacted whole, up to the size of one server line."""
    framers = {"mcp_event_text", "_message_text"}
    direct = []
    for path in sorted(Path(deliver.__file__).parent.glob("*.py")):
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(function, ast.AsyncFunctionDef):
                continue
            for node in ast.walk(function):
                if isinstance(node, ast.Call):
                    name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                    if name in framers:
                        direct.append(f"{path.name}:{node.lineno} {name}")
    assert not direct
