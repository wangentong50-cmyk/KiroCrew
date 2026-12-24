"""Unit checks on one remote link (``resource_holder_http._RemoteLink``) and entry
classification, with no server: what goes out during a server's Retry-After, and
what a bearer that cannot be renewed does to the session.

The end-to-end cases against a fake Streamable HTTP server are in
``test_mcp_resource_subscription_remote.py``.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest

from kiro_crew.mcp_gateway import resource_holder_http as rh
from kiro_crew.mcp_gateway import resource_holder_net as net
from kiro_crew.mcp_gateway.resource_holder_http import RemoteToken, classify_entry

SERVER = "files"
URI = "kirofiles://artifact/art_1/comments"


def _bare_link() -> Any:
    async def tokens() -> Optional[RemoteToken]:
        return RemoteToken("tok-1", 0, "rev-1")

    async def connector(_url: str) -> Any:
        raise AssertionError("no connection is made here")

    return rh._RemoteLink(
        "k",
        "https://files.example/mcp",
        SERVER,
        tokens,
        connector,
        ping_interval_secs=30.0,
        reconnect_delay_secs=0.05,
        on_empty=lambda _link: None,
    )


@pytest.mark.asyncio
async def test_a_teardown_sends_no_delete_during_a_retry_after():
    deletes: list[str] = []

    class _Resp:
        def __init__(self, status: int, retry: str = "") -> None:
            self.status, self.headers = status, {"Retry-After": retry} if retry else {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

    class _Posts:
        def __init__(self, resp: _Resp) -> None:
            self.resp = resp

        def delete(self, url, **_kw):
            deletes.append(url)
            return self.resp

    link = _bare_link()
    net.note_retry_after("k", 300.0)  # the listen GET was throttled just now
    await link._end_upstream(_Posts(_Resp(204)))
    assert deletes == []  # no request during the server's wait
    net._RETRY_UNTIL.clear()
    await link._end_upstream(_Posts(_Resp(429, "120")))
    assert deletes and rh.retry_after_left("k") > 100  # the DELETE's own wait is kept


@pytest.mark.asyncio
async def test_a_live_session_sends_nothing_during_a_retry_after():
    sent: list[str] = []

    class _Posts:
        def post(self, url, **_kw):
            sent.append(url)
            raise AssertionError("a request went out during the server's wait")

    link = _bare_link()
    link._posts = _Posts()
    link._make_connector = lambda: None
    link._token = RemoteToken("tok-1", 0, "rev-1")
    # A reply to a server ping on this session was throttled just now.
    net.note_retry_after("k", 300.0)
    with pytest.raises(rh._Throttled):
        await link.request("resources/subscribe", {"uri": URI})
    with pytest.raises(rh._Throttled):
        await link._answer_server({"jsonrpc": "2.0", "id": 1, "result": {}})
    assert sent == []


@pytest.mark.asyncio
async def test_a_bearer_that_cannot_be_renewed_on_a_ping_ends_the_session():
    link = _bare_link()
    link._token = RemoteToken("tok-1", 0, "rev-1")
    link._live.set()

    async def refused(_answer: dict) -> None:
        raise rh._Unauthorized(link._sent_revision())

    async def cannot_mint() -> Optional[RemoteToken]:
        raise rh.SignInInProgress("the sign-in cannot be minted right now")

    link._answer_server = refused
    link._tokens = cannot_mint
    # The failure leaves the dispatch, so the stream reads no buffered update after it.
    with pytest.raises(rh.SignInInProgress):
        await link._dispatch({"jsonrpc": "2.0", "id": 7, "method": "ping"})
    assert link._kick.is_set() and not link.is_live  # the run loop reconnects or pauses
    with pytest.raises(ConnectionError):
        link._may_send()  # and nothing more goes out without a bearer


@pytest.mark.asyncio
async def test_a_ping_answer_refused_twice_stops_the_stream_and_pauses():
    link = _bare_link()
    link._token = RemoteToken("tok-1", 0, "rev-1")
    link._live.set()

    async def refused(_answer: dict) -> None:
        raise rh._Unauthorized(link._sent_revision())

    link._answer_server = refused  # the reader hands the same bearer back: refused again
    with pytest.raises(rh.HolderPaused) as paused:
        await link._dispatch({"jsonrpc": "2.0", "id": 7, "method": "ping"})
    assert paused.value.code == rh.PAUSED_SIGN_IN_REQUIRED
    assert link._kick.is_set() and not link.is_live
    # Recorded for the run loop too: raised into a subscribe's own caller, the
    # session task sees only the kick, and must pause rather than reconnect.
    assert link._auth_exhausted


def test_a_declared_helper_is_known_even_where_it_cannot_run(monkeypatch):
    from kiro_crew.agent_sdk import agent_specs, remote_mcp_grant

    spec = {"url": "https://files.example/mcp", "headersHelper": "print-token"}
    entry = classify_entry(spec)
    assert entry is not None and entry.helper_declared
    bare = classify_entry({"url": "https://files.example/mcp"})
    assert bare is not None and not bare.helper_declared
    # The session's stored entry keeps it, as it keeps everything classified.
    monkeypatch.setattr(remote_mcp_grant, "session_remote_element", lambda *_a, **_k: spec)
    monkeypatch.setattr(agent_specs, "session_mcp_server_is_disabled", lambda *_a, **_k: False)
    stored = rh.stored_entry("worker", SERVER, "/checkout")
    assert stored is not None and stored.helper_declared and stored.agent == "worker"


@pytest.mark.parametrize(
    "url", ["http://127.0.0.2:9/mcp", "http://[0:0:0:0:0:0:0:1]:9/mcp", "http://localhost:9/mcp"]
)
def test_plain_http_on_any_loopback_address_is_supported(url):
    entry = classify_entry({"url": url})
    assert entry is not None and not entry.unsupported
    remote = classify_entry({"url": "http://10.0.0.2:9/mcp"})
    assert remote is not None and remote.unsupported
