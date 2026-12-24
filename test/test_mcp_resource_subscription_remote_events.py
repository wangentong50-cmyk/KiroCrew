"""SEP-3415 events on a remote Streamable HTTP MCP server, held as subscriptions.

``rfc-mcp-events.md`` §4.2 to §4.5, first slice. An event key
(``mcp-event:<name>?<arguments>``) is subscribed like a resource URI; the remote
link holds it with ``events/stream`` on the loopback
:class:`FakeStreamableHttpServer`, keeps its cursor on the record, drops a
repeated ``eventId`` and wakes the session through the same sink.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from fake_streamable_http_mcp_server import FakeStreamableHttpServer
from test_mcp_resource_subscription_remote import SERVER, SESSION, _service, _Vault

from kiro_crew.mcp_gateway import resource_holder_http as rh
from kiro_crew.mcp_gateway.resource_events_http import (
    EventState,
    EventStreams,
    event_uri,
    parse_event_uri,
)
from kiro_crew.mcp_gateway.resource_holder import HolderPaused
from kiro_crew.mcp_gateway.resource_subscriptions import (
    EVENT_MAY_HAVE_CHANGED,
    EVENT_PAUSED,
    EVENT_UPDATED,
    REFUSED_DENIED,
    REFUSED_GATEWAY_UNAVAILABLE,
    RecordingSink,
    SubscribeRefused,
)
from kiro_crew.testing.wait import async_wait_until

COMMENTS = "files.comment.changed"
ARGS = {"artifactId": "art_1"}
KEY = event_uri(COMMENTS, ARGS)


@pytest_asyncio.fixture
async def server():
    fake = await FakeStreamableHttpServer(events_capable=True).start()
    yield fake
    await fake.stop()


@pytest.fixture(autouse=True)
def _no_leftover_links():
    yield
    assert not rh._LINKS, "a remote link outlived its holders"


async def _subscribe(service, uri: str = KEY) -> dict:
    return await service.subscribe(SESSION, SERVER, uri, instruction="read the new comment")


def _stored(tmp_path) -> dict:
    doc = json.loads((tmp_path / "store" / "subscriptions.json").read_text())
    records = doc if isinstance(doc, list) else doc.get("records", doc.get("holders", []))
    return next(r for r in records if r["session_key"] == SESSION).get("event_state", {})


def test_sessions_sharing_a_key_resume_from_the_less_advanced_state():
    streams = EventStreams(SimpleNamespace())  # type: ignore[arg-type]
    streams.adopt({KEY: {"cursor": "c.3", "seen": ["a", "b"], "delivered": 2}})
    streams.adopt({KEY: {"cursor": "c.2", "seen": ["a"], "delivered": 1}})
    assert streams.state[KEY].cursor == "c.2" and streams.state[KEY].seen == ["a"]
    streams.adopt({KEY: {"cursor": "c.3", "seen": ["a", "b"], "delivered": 2}})
    assert streams.state[KEY].cursor == "c.2"  # ahead: the held position serves it
    # Full id windows that overlap but neither contains the other: the count
    # still orders them, so the one further back wins.
    full = [str(i) for i in range(1, 257)]
    streams.adopt({KEY: {"cursor": "c.257", "seen": full[1:] + ["257"], "delivered": 257}})
    streams.adopt({KEY: {"cursor": "c.256", "seen": full, "delivered": 256}})
    assert streams.state[KEY].cursor == "c.2"  # c.2 (1 delivered) is still the furthest back
    legacy = EventState.from_json({"cursor": "c.0", "seen": ["a"]})
    assert legacy.delivered == 0 and legacy.to_json()["delivered"] == 0


@pytest.mark.asyncio
async def test_a_late_restored_session_behind_a_live_stream_reopens_it_from_its_cursor():
    streams = EventStreams(SimpleNamespace())  # type: ignore[arg-type]
    full = [str(i) for i in range(1, 257)]
    streams.adopt({KEY: {"cursor": "c.257", "seen": full[1:] + ["257"], "delivered": 257}})
    opened: list = []

    async def hold(uri, name, args, ready, *, resumed=False):
        opened.append((uri, streams.state[uri].cursor, resumed, ready.done()))
        await asyncio.Event().wait()

    streams._hold = hold  # type: ignore[method-assign]
    live = asyncio.create_task(asyncio.Event().wait())
    streams._tasks[KEY] = live
    streams.adopt({KEY: {"cursor": "c.257", "seen": full[1:] + ["257"], "delivered": 257}})
    streams.adopt({KEY: {"cursor": None, "seen": []}})  # nothing to replay from
    assert streams._tasks[KEY] is live and streams.state[KEY].cursor == "c.257"
    # The id windows roll over (2..257 against 1..256): incomparable as sets.
    streams.adopt({KEY: {"cursor": "c.256", "seen": full, "delivered": 256}})
    await asyncio.sleep(0)
    assert live.cancelled()
    assert opened == [(KEY, "c.256", True, True)] and streams.state[KEY].seen == full
    await streams.stop_all()


def test_an_event_key_round_trips_and_other_uris_are_not_event_keys():
    key = event_uri(COMMENTS, {"receiverId": "rcv_1", "artifactId": "art 1"})
    assert key == event_uri(COMMENTS, {"artifactId": "art 1", "receiverId": "rcv_1"})
    assert parse_event_uri(key) == (COMMENTS, {"artifactId": "art 1", "receiverId": "rcv_1"})
    assert parse_event_uri("kirofiles://artifact/art_1/comments") is None
    assert parse_event_uri("mcp-event:x?%5B%5D") is None
    assert parse_event_uri("mcp-event:x?" + "[" * 100_000 + "]" * 100_000) is None  # too deep
    restored = EventState.from_json({"cursor": "c" * 5000, "seen": ["a", 1] * 300})
    assert restored.cursor is None and len(restored.seen) == 256


@pytest.mark.asyncio
async def test_an_event_wakes_the_session_once_and_a_repeated_id_is_dropped(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    try:
        assert "result" in await _subscribe(service)
        assert server.calls.count("events/list") == 1
        assert "resources/subscribe" not in server.calls
        await async_wait_until(lambda: server.event_stream_count() == 1)
        assert server.stream_requests[0]["arguments"] == ARGS
        assert server.emit_event(COMMENTS, ARGS, "ev-a") == 1
        await async_wait_until(lambda: sink.of(EVENT_UPDATED, KEY))
        server.emit_event(COMMENTS, ARGS, "ev-a")
        server.emit_event(COMMENTS, {"artifactId": "art_2"}, "ev-b")
        server.emit_event(COMMENTS, ARGS, "ev-c")
        await async_wait_until(lambda: len(sink.of(EVENT_UPDATED, KEY)) == 2)
        await async_wait_until(lambda: _stored(tmp_path).get(KEY, {}).get("cursor") == "c.3")
        assert _stored(tmp_path)[KEY]["seen"] == ["ev-a", "ev-c"]
        assert _stored(tmp_path)[KEY]["delivered"] == 2
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_restart_resumes_from_the_stored_cursor_and_replays_no_seen_event(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    await _subscribe(service)
    await async_wait_until(lambda: server.event_stream_count() == 1)
    server.emit_event(COMMENTS, ARGS, "ev-a")
    await async_wait_until(lambda: _stored(tmp_path).get(KEY, {}).get("seen") == ["ev-a"])
    await service.close()
    await async_wait_until(lambda: server.event_stream_count() == 0)
    # Missed while down; the server replays from the stored cursor, ev-a included.
    server.emit_event(COMMENTS, ARGS, "ev-b")

    sink2 = RecordingSink()
    service2 = _service(tmp_path, sink2, vault, {"url": server.url})
    await service2.start()
    try:
        await async_wait_until(lambda: sink2.of(EVENT_UPDATED, KEY))
        assert server.stream_requests[-1]["cursor"] == "c.0"
        await async_wait_until(lambda: _stored(tmp_path)[KEY]["seen"] == ["ev-a", "ev-b"])
        assert len(sink2.of(EVENT_UPDATED, KEY)) == 1
    finally:
        await service2.close()


@pytest.mark.asyncio
async def test_unsubscribing_cancels_the_stream_and_forgets_its_state(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    try:
        await _subscribe(service)
        await async_wait_until(lambda: server.event_stream_count() == 1)
        server.emit_event(COMMENTS, ARGS)
        await async_wait_until(lambda: _stored(tmp_path).get(KEY))
        assert await service.unsubscribe(SESSION, SERVER, KEY)
        await async_wait_until(lambda: server.event_stream_count() == 0)
        assert len(server.cancelled) == 1
    finally:
        await service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["files.poll.only", "files.nothing"])
async def test_an_event_type_with_no_push_stream_is_refused(tmp_path, server, name):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    try:
        reply = await _subscribe(service, event_uri(name, ARGS))
        assert "error" in reply and "result" not in reply
        assert server.stream_requests == []
        assert service.records(SESSION) == [] or not service.records(SESSION)[0].uris
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_server_without_the_extension_refuses_an_event_key(tmp_path):
    fake = await FakeStreamableHttpServer().start()
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": fake.url})
    await service.start()
    try:
        reply = await _subscribe(service)
        assert "does not declare io.modelcontextprotocol/events" in reply["error"]["message"]
        assert "events/stream" not in fake.calls
    finally:
        await service.close()
        await fake.stop()


@pytest.mark.asyncio
async def test_a_server_with_events_and_no_resource_subscribe_holds_event_keys(tmp_path):
    fake = await FakeStreamableHttpServer(subscribe_capable=False, events_capable=True).start()
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": fake.url})
    await service.start()
    try:
        assert "result" in await _subscribe(service)
        await async_wait_until(lambda: fake.event_stream_count() == 1)
        fake.emit_event(COMMENTS, ARGS)
        await async_wait_until(lambda: sink.of(EVENT_UPDATED, KEY))
        # A resource URI on that server is refused without asking it.
        reply = await _subscribe(service, "kirofiles://artifact/art_1/comments")
        assert "resources.subscribe" in reply["error"]["message"]
        assert "resources/subscribe" not in fake.calls
    finally:
        await service.close()
        await fake.stop()


@pytest.mark.asyncio
async def test_a_truncated_stream_is_a_gap_and_terminated_pauses_the_key(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    try:
        server.truncate_next = True
        await _subscribe(service)
        await async_wait_until(lambda: sink.of(EVENT_MAY_HAVE_CHANGED, KEY))
        server.terminate_events("access_lost")
        await async_wait_until(lambda: sink.of(EVENT_PAUSED, KEY))
        assert "access_lost" in service.records(SESSION)[0].paused_uris[KEY]
        assert KEY not in service.records(SESSION)[0].uris
        # The holder left holding nothing keeps no backend pin.
        await async_wait_until(lambda: not service.pinned_backends())
        # Subscribing again opens a new stream.
        assert "result" in await _subscribe(service)
        await async_wait_until(lambda: server.event_stream_count() == 1)
        assert len(server.stream_requests) == 2
        server.emit_event(COMMENTS, ARGS)
        await async_wait_until(lambda: sink.of(EVENT_UPDATED, KEY))
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_the_first_cursor_is_kept_with_no_event_and_names_the_event(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    await _subscribe(service)
    assert server.stream_names == [COMMENTS]
    assert _stored(tmp_path)[KEY]["cursor"] == "c.0"
    await service.close()
    await async_wait_until(lambda: server.event_stream_count() == 0)
    server.emit_event(COMMENTS, ARGS, "ev-down")

    sink2 = RecordingSink()
    service2 = _service(tmp_path, sink2, vault, {"url": server.url})
    await service2.start()
    try:
        await async_wait_until(lambda: sink2.of(EVENT_UPDATED, KEY))
        assert server.stream_requests[-1]["cursor"] == "c.0"
    finally:
        await service2.close()


@pytest.mark.asyncio
async def test_a_throttled_stream_at_restore_is_retried_not_paused(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    await _subscribe(service)
    await service.close()
    await async_wait_until(lambda: server.event_stream_count() == 0)
    server.stream_throttle = 2

    sink2 = RecordingSink()
    service2 = _service(tmp_path, sink2, vault, {"url": server.url})
    await service2.start()
    try:
        await async_wait_until(lambda: server.event_stream_count() == 1)
        assert server.stream_throttle == 0
        record = service2.records(SESSION)[0]
        assert KEY in record.uris and KEY not in record.paused_uris
        server.emit_event(COMMENTS, ARGS)
        await async_wait_until(lambda: sink2.of(EVENT_UPDATED, KEY))
    finally:
        await service2.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("subscribe_capable", [False, True])
async def test_an_events_server_needs_no_listen_stream(tmp_path, subscribe_capable):
    fake = await FakeStreamableHttpServer(
        subscribe_capable=subscribe_capable, events_capable=True
    ).start()
    fake.get_status = 405
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": fake.url})
    await service.start()
    try:
        assert "result" in await _subscribe(service)
        await async_wait_until(lambda: fake.event_stream_count() == 1)
        fake.emit_event(COMMENTS, ARGS)
        await async_wait_until(lambda: sink.of(EVENT_UPDATED, KEY))
        # With no listen stream a resource URI gets no updates, so it is refused here.
        reply = await _subscribe(service, "kirofiles://artifact/art_1/comments")
        assert "resources.subscribe" in reply["error"]["message"]
        assert "resources/subscribe" not in fake.calls
    finally:
        await service.close()
        await fake.stop()


@pytest.mark.asyncio
async def test_an_event_wakes_only_once_its_id_is_on_disk(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    try:
        await _subscribe(service)
        await async_wait_until(lambda: server.event_stream_count() == 1)
        put, failures = service._store.put, []

        def failing_put(record, **kwargs):
            if not failures and record.event_state.get(KEY, {}).get("seen"):
                failures.append(record)
                raise OSError("disk full")
            return put(record, **kwargs)

        service._store.put = failing_put  # type: ignore[method-assign]
        server.emit_event(COMMENTS, ARGS, "ev-a")
        # Not reported while unsaved; the stream reopens from the saved cursor,
        # the server sends it again, and it is reported once, now saved.
        await async_wait_until(lambda: sink.of(EVENT_UPDATED, KEY))
        assert failures and len(server.stream_requests) == 2
        assert len(sink.of(EVENT_UPDATED, KEY)) == 1
        assert _stored(tmp_path)[KEY]["seen"] == ["ev-a"]
        server.emit_event(COMMENTS, ARGS, "x" * 300)
        await async_wait_until(lambda: len(sink.of(EVENT_UPDATED, KEY)) == 2)
        seen = _stored(tmp_path)[KEY]["seen"]  # an over-long id is kept as its digest
        assert seen[0] == "ev-a" and seen[1].startswith("sha256:") and len(seen[1]) < 300
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_stream_ended_before_its_subscribe_lands_refuses_it(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    try:
        server.terminate_on_open = "access_lost"
        reply = await _subscribe(service)
        assert "access_lost" in reply["error"]["message"]
        server.terminate_on_open = ""
        server.refuse_fragmented = True
        reply = await _subscribe(service, event_uri(COMMENTS, {"artifactId": "art_3"}))
        assert reply["error"]["message"] == "nope"  # read whole, not taken for a drop
        server.refuse_fragmented = False
        server.close_before_active = True
        with pytest.raises(SubscribeRefused) as refused:
            await _subscribe(service, event_uri(COMMENTS, {"artifactId": "art_2"}))
        assert refused.value.code == REFUSED_GATEWAY_UNAVAILABLE
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_terminated_key_on_a_live_link_leaves_nothing_behind(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    other = {"artifactId": "art_2"}
    try:
        await _subscribe(service)
        await _subscribe(service, event_uri(COMMENTS, other))
        await async_wait_until(lambda: server.event_stream_count() == 2)
        server.terminate_events("access_lost", ARGS)
        await async_wait_until(lambda: sink.of(EVENT_PAUSED, KEY))
        (link,) = rh._LINKS.values()
        await async_wait_until(lambda: KEY not in link._events._tasks)
        assert KEY not in link._events.state and KEY not in link._events._req_ids
        assert event_uri(COMMENTS, other) in link._events._tasks
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_key_ended_before_its_subscribe_is_saved_is_refused(tmp_path, server, monkeypatch):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    original = rh.RemoteResourceHolder.subscribe

    async def subscribe_then_end(self, uri):
        reply = await original(self, uri)
        if uri == KEY:  # the stream is live and the ref landed; the record is not saved
            (link,) = rh._LINKS.values()
            server.terminate_events("access_lost", ARGS)
            await async_wait_until(lambda: not link._refs.get(KEY))
        return reply

    try:
        await _subscribe(service, event_uri(COMMENTS, {"artifactId": "art_2"}))
        monkeypatch.setattr(rh.RemoteResourceHolder, "subscribe", subscribe_then_end)
        with pytest.raises(SubscribeRefused):
            await _subscribe(service)
        assert KEY not in service.records(SESSION)[0].uris
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_paused_key_ended_again_before_its_retry_is_saved_stays_paused(
    tmp_path, server, monkeypatch
):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    original = rh.RemoteResourceHolder.subscribe

    async def subscribe_then_end(self, uri):
        reply = await original(self, uri)
        if uri == KEY:
            (link,) = rh._LINKS.values()
            server.terminate_events("access_lost", ARGS)
            await async_wait_until(lambda: not link._refs.get(KEY))
        return reply

    try:
        await _subscribe(service, event_uri(COMMENTS, {"artifactId": "art_2"}))
        await _subscribe(service)
        server.terminate_events("access_lost", ARGS)
        await async_wait_until(lambda: KEY in service.records(SESSION)[0].paused_uris)
        monkeypatch.setattr(rh.RemoteResourceHolder, "subscribe", subscribe_then_end)
        with pytest.raises(SubscribeRefused):
            await _subscribe(service)
        record = service.records(SESSION)[0]
        assert KEY not in record.uris and KEY in record.paused_uris
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_forbidden_stream_reopen_pauses_only_that_key(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    other = event_uri(COMMENTS, {"artifactId": "art_2"})
    try:
        await _subscribe(service, other)
        await _subscribe(service)
        await async_wait_until(lambda: server.event_stream_count() == 2)
        server.forbid_streams = True
        server.close_event_streams(ARGS)
        await async_wait_until(lambda: sink.of(EVENT_PAUSED, KEY))
        record = service.records(SESSION)[0]
        assert KEY in record.paused_uris and other in record.uris
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_keep_alive_comments_do_not_hold_a_stalled_stream_open(tmp_path, server, monkeypatch):
    from kiro_crew.mcp_gateway import resource_events_http as ev

    # The stall window under test: only its expiry is asserted, never its length.
    monkeypatch.setattr(ev, "STREAM_READ_SECS", 0.5)  # flake-ok: stall window under test
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    stop = asyncio.Event()

    async def keep_alive():
        while not stop.is_set():
            for sid in server.live_sessions:
                for _name, _args, queue in server.sessions[sid].event_streams.values():
                    queue.put_nowait(b": keep-alive\n\n")
            await asyncio.sleep(0.1)

    task = asyncio.create_task(keep_alive())
    try:
        await _subscribe(service)
        # Only comments arrive after ``active``: the stream is reopened from its cursor.
        await async_wait_until(lambda: len(server.stream_requests) >= 2)
    finally:
        stop.set()
        await task
        await service.close()


@pytest.mark.asyncio
async def test_a_redirect_on_reopen_ends_the_key_instead_of_retrying():
    link = SimpleNamespace(server="files", _reconnect_delay=0.0, _make_connector=object)
    streams = EventStreams(link)  # type: ignore[arg-type]
    calls: list = []
    ended: list = []

    async def stream_once(uri, name, args, ready, *, resumed):
        calls.append(resumed)
        if not ready.done():
            ready.set_result({"jsonrpc": "2.0", "result": {}})
            raise ConnectionError("dropped")
        raise HolderPaused("redirected")

    async def end(uri, reason, ready):
        ended.append(reason)

    streams._stream_once = stream_once  # type: ignore[method-assign]
    streams._ended = end  # type: ignore[method-assign]
    ready = asyncio.get_running_loop().create_future()
    await asyncio.wait_for(streams._hold(KEY, COMMENTS, ARGS, ready), 5)
    assert calls == [False, True] and ended == ["redirected"]


@pytest.mark.asyncio
async def test_the_holder_refuses_to_send_a_method_outside_its_allowlist():
    link = SimpleNamespace(_posts=None)
    with pytest.raises(ValueError):
        await rh._RemoteLink._post(link, {"jsonrpc": "2.0", "id": 1, "method": "tools/call"})
    assert "events/list" in rh.ALLOWED_METHODS and "tools/call" not in rh.ALLOWED_METHODS


@pytest.mark.asyncio
async def test_a_long_event_id_is_still_deduplicated(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    long_id = "e" * 300
    try:
        await _subscribe(service)
        await async_wait_until(lambda: server.event_stream_count() == 1)
        server.emit_event(COMMENTS, ARGS, long_id)
        await async_wait_until(lambda: sink.of(EVENT_UPDATED, KEY))
        server.emit_event(COMMENTS, ARGS, long_id)
        server.emit_event(COMMENTS, ARGS, "ev-short")
        await async_wait_until(lambda: "ev-short" in _stored(tmp_path).get(KEY, {}).get("seen", []))
        assert len(sink.of(EVENT_UPDATED, KEY)) == 2  # the long id's replay was dropped
        assert _stored(tmp_path)[KEY]["seen"][0].startswith("sha256:")
    finally:
        await service.close()


def test_an_oversize_cursor_clears_the_replay_position():
    state = EventState(cursor="c.1")
    assert state.move("c" * 5000) and state.cursor is None
    assert not state.move("c" * 5000)  # already cleared: nothing to save


@pytest.mark.asyncio
async def test_an_oversize_event_frame_is_reported_as_a_gap(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    try:
        await _subscribe(service)
        await async_wait_until(lambda: server.event_stream_count() == 1)
        assert not sink.of(EVENT_MAY_HAVE_CHANGED, KEY)
        huge = b"event: message\ndata: " + b"x" * (rh.MAX_EVENT_BYTES + 10) + b"\n\n"
        for sid in server.live_sessions:
            for _name, _args, queue in server.sessions[sid].event_streams.values():
                queue.put_nowait(huge)
        await async_wait_until(lambda: sink.of(EVENT_MAY_HAVE_CHANGED, KEY))
        assert not sink.of(EVENT_UPDATED, KEY)
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_reopen_the_server_refuses_pauses_the_key(tmp_path, server):
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})
    await service.start()
    try:
        await _subscribe(service)
        await async_wait_until(lambda: server.event_stream_count() == 1)
        server.event_types = [t for t in server.event_types if t["name"] != COMMENTS]
        for sid in server.live_sessions:
            for _name, _args, queue in server.sessions[sid].event_streams.values():
                queue.put_nowait(None)  # the stream drops; its reopen is refused
        await async_wait_until(lambda: sink.of(EVENT_PAUSED, KEY))
        assert KEY in service.records(SESSION)[0].paused_uris
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_server_with_tools_switched_off_has_no_event_subscription(tmp_path, server):
    # RFC mcp-events section 7: a rule that denies a server's tools denies its events.
    sink, vault = RecordingSink(), _Vault()
    service = _service(tmp_path, sink, vault, {"url": server.url})

    async def denied_entry(_session_key: str, _name: str) -> rh.RemoteEntry:
        return rh.RemoteEntry(url=server.url, tools_denied=True)

    service._remote_entry = denied_entry
    await service.start()
    try:
        with pytest.raises(SubscribeRefused) as refused:
            await _subscribe(service)
        assert refused.value.code == REFUSED_DENIED
        assert server.calls == [] and server.event_stream_count() == 0
    finally:
        await service.close()
