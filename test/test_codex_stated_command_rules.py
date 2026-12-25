"""A codex command that is shown under a title of its own is asked under the command rules.

codex-acp (2.13.0) names a command that Codex parsed as one read, search or listing by that
("Read file 'note.txt'") and gives no arguments with the call. Only its approval request
states the command. The frames here are recorded ones, with shortened paths.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from dashboard_approval_helpers import _context_builder
from governance_chokepoints_helpers import _install, _isolate  # noqa: F401 - autouse
from turn_harness import (
    APPROVED,
    OVERRIDDEN_ONCE,
    REJECTED,
    ScriptedProvider,
    SlotSpec,
    TurnScript,
    run_turn,
)

from kiro_crew import mate_held_rules
from kiro_crew.acp._dispatch import build_permission_event, parse_session_update
from kiro_crew.acp.types import (
    EVENT_COMPLETE,
    EVENT_TEXT_CHUNK,
    STOP_REASON_END_TURN,
    AcpEvent,
    JsonRpcMessage,
)
from kiro_crew.acp_backends import ACP_BACKEND_CLAUDE, ACP_BACKEND_CODEX
from kiro_crew.dashboard import chat_runner, child_deny_override
from kiro_crew.hooks import (
    HOOK_EVENT_PRE_TOOL_USE,
    TOOL_ALLOW,
    TOOL_DENY,
    HookManager,
    ScriptHookResult,
    hook_gate_kwargs,
    hooks_config_from_config_dict,
)
from kiro_crew.providers.acp_turns import _to_llm_event

PARENT = "01a2aea6-10f8"
CHILD = f"{PARENT}:subagent:01a2aea6-23c1"
#: command -> the kind and title of its first frame, and of its request.
READS = {
    "cat note.txt": ("read", "Read file '/ws/note.txt'"),
    "rg hello note.txt": ("search", "Search for 'hello' in note.txt"),
    "ls": ("read", "List files"),
}
_POLICY = {"version": 1, "boot": {"fail_closed": True}}
_AFTER = AcpEvent(kind=EVENT_TEXT_CHUNK, text="and on it goes")  # each turn goes on with it
_DONE = AcpEvent(kind=EVENT_COMPLETE, stop_reason=STOP_REASON_END_TURN)
_MODES = {
    "ask": SlotSpec(key="chat-1-1785"),
    "reads": SlotSpec(key="chat-1-1785", trust_reads=True),
    "trust": SlotSpec(key="chat-1-1785", trust=True),
    "yolo": SlotSpec(key="chat-1-1785", yolo=True),
}


def _event(
    command: str, session: str = PARENT, *, backend: str = ACP_BACKEND_CODEX, **more: Any
) -> AcpEvent:
    """The request's event as the dashboard gets it, after the first frame; a command not in
    READS runs as codex sends an ordinary one, with its arguments in the first frame."""
    raw = {"command": command, "cwd": "/ws", **more}
    kind, title = READS.get(command, ("execute", command))
    first: dict[str, Any] = {
        "sessionUpdate": "tool_call",
        "toolCallId": "call_8bfc",
        "kind": kind,
        "title": title,
        "status": "in_progress",
    }
    if command not in READS:
        first["rawInput"] = dict(raw)
    names = ("tool_input", "tool_input_redacted", "shell", "raw_params", "diff_path")
    names += ("mcp_server_name", "tool_name", "harness_tool_name")
    shared: dict[str, Any] = {f"{name}_cache": {} for name in names}
    shared.update(cache_scope=session, harness_backend=backend)
    parse_session_update(first, **shared)
    request = JsonRpcMessage.from_dict(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "session/request_permission",
            "params": {
                "sessionId": session,
                "toolCall": {
                    "toolCallId": "call_8bfc",
                    "title": title,
                    "rawInput": raw,
                    "kind": "execute",
                    "status": "pending",
                },
                "options": [
                    {"optionId": "allow_once", "name": "Yes, proceed", "kind": "allow_once"},
                    {"optionId": "cancel", "name": "No", "kind": "reject_once"},
                ],
            },
        }
    )
    event, _options = build_permission_event(request, **shared)
    assert event is not None
    if session != PARENT:
        event.sub_session_id = session
    return _to_llm_event(event)


def _gate(*rules: str) -> HookManager:
    manager = HookManager(hooks_config_from_config_dict({}))
    manager._follow_denied_file = lambda: None  # type: ignore[method-assign]
    manager._config.denied_commands_user_added = [
        SimpleNamespace(id=f"u{n}", pattern=rule, enabled=True, note="")
        for n, rule in enumerate(rules)
    ]
    return manager


def _verdict(event: AcpEvent, *rules: str, **surface: Any) -> Any:
    return _gate(*rules).on_tool_call(event.title, **surface, **hook_gate_kwargs(event))


both = pytest.mark.parametrize("session", [PARENT, CHILD], ids=["main", "sub-agent"])


@both
@pytest.mark.parametrize("command", ["cat note.txt", "rg hello note.txt", "python3 -c 1"])
def test_an_owners_rule_reads_the_command(session, command):
    verdict = _verdict(_event(command, session), command)
    assert verdict.action == TOOL_DENY and verdict.tier == "deny-rules"


@both
@pytest.mark.parametrize("command", ["cat note.txt", "python3 -c 1"])
def test_a_policys_deny_reads_the_command(session, command):
    _install({**_POLICY, "commands": {"mode": "deny", "deny": ["cat *", "python3 *"]}})
    verdict = _verdict(_event(command, session))
    assert verdict.action == TOOL_DENY and verdict.tier == "governance"
    assert command in verdict.reason
    assert _verdict(_event("rg hello note.txt", session)).action == TOOL_ALLOW


@both
def test_a_policys_allow_list_admits_no_more_than_before(session):
    """The title is asked as before, so a listed command does not admit it."""
    _install({**_POLICY, "commands": {"mode": "allow", "allow": ["cat *"]}})
    assert _verdict(_event("cat note.txt", session)).action == TOOL_DENY


@both
def test_a_policys_tool_list_that_has_the_title_admits_the_read(session):
    """The command is no tool name, so only the ``commands`` scope is asked about it."""
    _install({**_POLICY, "tools": {"mode": "allow", "allow": ["Read file *"]}})
    assert _verdict(_event("cat note.txt", session)).action == TOOL_ALLOW


@both
def test_the_title_and_the_command_are_asked_of_one_policy(session, monkeypatch):
    """A profile that is loaded again between two questions could pass both of them."""
    from kiro_crew.platform import governance

    _install({**_POLICY, "commands": {"mode": "deny", "deny": ["python3 *"]}})
    asked = []
    real = governance.gate_decision
    monkeypatch.setattr(
        governance, "gate_decision", lambda *a, **k: asked.append((a, k)) or real(*a, **k)
    )
    assert _verdict(_event("cat note.txt", session)).action == TOOL_ALLOW
    assert len(asked) == 1 and "Running: cat note.txt" in asked[0][1]["extra_titles"]


@both
@pytest.mark.parametrize("command", sorted(READS))
@pytest.mark.parametrize("reads", [False, True])
def test_with_no_rule_that_matches_nothing_changes(session, command, reads):
    """The command can refuse a call and never grants it: no approval, and the event keeps
    its title, its kind and what it says about its own proof."""
    event = _event(command, session)
    assert _verdict(event, "python3 .*", trust_reads=reads).action == TOOL_ALLOW
    assert event.title == READS[command][1] and not event.is_shell
    assert not event.raw_params_trusted
    assert event.child_low_fidelity is (session == CHILD)


def test_another_harness_is_read_as_before():
    assert _event("cat note.txt", backend=ACP_BACKEND_CLAUDE).raw_tool_params is None


class _Provider(ScriptedProvider):
    """One that takes the rules a yes set aside, as the ACP client does."""

    async def approve_tool(
        self,
        request_id: str | int,
        *,
        always: bool = False,
        deny_waivers: frozenset[str] = frozenset(),
    ) -> bool:
        return await super().approve_tool(request_id, always=always)


async def _turn(
    event: AcpEvent, slot: SlotSpec, *rules: str, answer: Any = REJECTED, hooks: Any = None
) -> Any:
    def wire(ctx: Any) -> None:
        ctx.state.context_builder = _context_builder()
        ctx.state.context_builder.hooks = _gate(*rules)
        if hooks is not None:
            ctx.state._hook_store = hooks

    record = await run_turn(
        TurnScript(
            events=[dataclasses.replace(event, request_id="r1"), _AFTER, _DONE],
            answers={"r1": answer},
            user_row=False,
            setup=wire,
            provider=_Provider,
        ),
        slot=slot,
    )
    assert record.calls("approve_tool") or record.calls("reject_tool")  # the call was answered
    assert _AFTER.text in json.dumps(record.history_rows, default=str)  # and the turn went on
    return record


@pytest.mark.asyncio
@both
async def test_under_trust_a_rule_shows_its_card_with_the_command(session):
    trust = SlotSpec(key="chat-1-1785", trust=True)
    record = await _turn(_event("cat note.txt", session), trust, "cat note.txt")
    assert record.calls("approve_tool") == []
    (card,) = record.approval_cards
    assert "cat note.txt" in json.dumps(card) and "UNVERIFIED" not in json.dumps(card)


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("mode", ["ask", "reads", "trust", "yolo"])
async def test_a_rule_meets_the_read_as_it_meets_the_plain_command(session, mode):
    """The same card or none, and the same answer, as for the command that codex sends
    with its arguments."""
    slot = _MODES[mode]
    read = await _turn(_event("cat note.txt", session), slot, "cat note.txt")
    plain = await _turn(_event("cat note.md", session), slot, "cat note.md")
    assert len(read.approval_cards) == (mode != "yolo")
    assert json.dumps(_seen(read)) == json.dumps(_seen(plain)).replace("note.md", "note.txt")


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("yes", [False, True], ids=["yolo", "a-yes"])
@pytest.mark.parametrize(
    "scopes",
    [
        {"tools": {"mode": "deny", "deny": ["Read file *"]}},
        {"commands": {"mode": "allow", "allow": ["cat *"]}},
    ],
    ids=["denies-the-title", "allows-other-commands-than-the-title"],
)
async def test_what_passes_the_owners_rule_still_meets_the_policy(session, yes, scopes):
    """The owner's rule answers first. Once it is set aside, the policy refuses what it
    refuses with no such rule."""
    _install({**_POLICY, **scopes})
    assert _verdict(_event("cat note.txt", session)).action == TOOL_DENY
    slot = _MODES["trust" if yes else "yolo"]
    record = await _turn(
        _event("cat note.txt", session), slot, "cat note.txt", answer=OVERRIDDEN_ONCE
    )
    assert len(record.approval_cards) == yes
    assert record.calls("approve_tool") == [] and record.calls("reject_tool")
    (row,) = [row for row in record.audits() if row.get("request_id") == "r1"]
    assert row["metadata"]["reason"] == "deny_override_still_denied"


class _Hook:
    """A PreToolUse hook on "Read file *", which refuses when *blocks*. *asked* is what each
    fire got."""

    def __init__(self, blocks: bool) -> None:
        self.blocks, self.asked = blocks, []

    async def fire(self, event: str, *_args: Any, **kwargs: Any) -> list[ScriptHookResult]:
        if event != HOOK_EVENT_PRE_TOOL_USE:
            return []
        names = ("tool_name", "tool_input", "tool_match_names", "extra_hooks_tool_names")
        self.asked.append([kwargs[name] for name in names])
        if not (self.blocks and fnmatch.fnmatch(kwargs["tool_name"], "Read file *")):
            return []
        return [ScriptHookResult(hook_id="h1", hook_name="reads", event=event, exit_code=2)]


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("blocks", [False, True], ids=["hook-passes", "hook-blocks"])
async def test_past_the_owners_rule_everything_decides_as_with_no_rule(
    session, mode, blocks, monkeypatch
):
    """With a hook, a policy and a Bot's limit in place at once: once the rule is set aside,
    each of them gets the call as it gets it in a turn with no such rule."""
    _install({**_POLICY, "tools": {"mode": "allow", "allow": ["Read file *"]}})
    limit = {"capability": mate_held_rules.ANY, "text": "asks first"}
    monkeypatch.setattr(mate_held_rules, "_bot_rules", lambda *_: [limit])
    pins: list[str] = []
    monkeypatch.setattr(chat_runner, "pin_human_approval", lambda cmd, **_: pins.append(cmd))

    async def decided(answer: str, *rules: str) -> tuple[int, list[Any]]:
        hook = _Hook(blocks)
        pins.clear()
        event = _event("cat note.txt", session)
        record = await _turn(event, _MODES[mode], *rules, answer=answer, hooks=hook)
        # A notice to the agent names the call as the card does, so its text differs.
        calls = [
            (call.name, None if call.name == "steer" else call.args)
            for call in record.provider_calls
        ]
        return len(record.approval_cards), [calls, hook.asked, list(pins)]

    cards, plain = await decided(APPROVED)
    ruled_cards, ruled = await decided(OVERRIDDEN_ONCE, "cat note.txt")
    assert ruled == plain and len(plain[1]) == 1
    # A rule's card comes before the hooks, a limit's comes after them.
    assert ruled_cards == (mode != "yolo") and cards == (mode != "yolo" and not blocks)
    assert ("reject_tool" if blocks else "approve_tool") in [name for name, _args in plain[0]]


@pytest.mark.asyncio
@both
async def test_arguments_nested_too_deep_to_write_out_end_no_turn(session):
    """The rule still refuses the command, with no card, since no card could show the call."""
    deep: list[Any] = []
    for _ in range(sys.getrecursionlimit() * 2):
        deep = [deep]
    event = _event("cat note.txt", session, extra=deep)
    assert event.stated_command == "" and event.raw_tool_params["command"] == "cat note.txt"
    record = await _turn(event, _MODES["trust"])
    assert record.calls("approve_tool") and record.approval_cards == []
    record = await _turn(event, _MODES["trust"], "cat note.txt")
    assert record.calls("reject_tool") and record.approval_cards == []


@pytest.mark.asyncio
@both
async def test_a_rule_that_matches_the_title_too_is_asked_once(session):
    record = await _turn(
        _event("cat note.txt", session), _MODES["trust"], r"note\.txt", answer=OVERRIDDEN_ONCE
    )
    assert len(record.approval_cards) == 1
    assert record.calls("approve_tool") and record.calls("reject_tool") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["cat note.txt", "python3 -c 1"])
async def test_the_card_of_a_sub_agent_that_crew_started_shows_the_command(command):
    """Its run judges the event as it came, so only the card reads the command."""
    asked: list[Any] = []

    async def request_approval(*args: Any, **kwargs: Any) -> bool:
        asked.append((args[2], kwargs))
        return False

    event = _event(command)
    title = event.title
    await child_deny_override._ask_owner(
        SimpleNamespace(request_approval=request_approval),
        SimpleNamespace(key="chat-1-1785"),
        SimpleNamespace(request_id=7, event=event),
        command,
        "denied",
        None,
        "trust",
    )
    ((shown, card),) = asked
    assert shown == command and json.loads(card["tool_input"])["command"] == command
    assert card["deny_override"]["deny_override_command"] == command
    assert event.title == title and event.is_shell is (command not in READS)


@pytest.mark.parametrize("command", ["cat note.txt", "python3 -c 1"])
def test_only_a_read_states_a_command_of_its_own(command):
    assert _event(command).stated_command == (command if command in READS else "")


def _seen(record: Any) -> list[Any]:
    """What a person, the harness and the audit get from the turn, without its times
    and the random ids of its messages."""

    def timeless(row: Any) -> dict[str, Any]:
        kept = {key: value for key, value in dict(row).items() if key not in ("ts", "at", "id")}
        if isinstance(kept.get("meta"), dict):
            kept["meta"] = {key: value for key, value in kept["meta"].items() if key != "mid"}
        return kept

    return [
        [(call.name, call.args) for call in record.provider_calls],
        [timeless(card) for card in record.approval_cards],
        [
            timeless(row)
            for row in record.history_rows
            if _AFTER.text not in json.dumps(row, default=str)
        ],
        [timeless(row) for row in record.audits()],
    ]


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("command", sorted(READS))
async def test_with_no_rule_that_matches_the_whole_turn_is_the_same(session, mode, command):
    """Beside a turn whose request states no command, as it was read before."""
    event = _event(command, session)
    before = dataclasses.replace(event, raw_tool_params=None, stated_command="")
    now, then = [_seen(await _turn(each, _MODES[mode], "python3 .*")) for each in (event, before)]
    assert now == then
    if mode in ("trust", "yolo"):
        assert ("approve_tool", ("r1",)) in now[0] and now[1] == []
