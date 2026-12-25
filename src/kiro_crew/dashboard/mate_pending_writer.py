"""The single owner of a gateway's pending worker-report record.

Callers mutate ``mate_thread_wakes._pending(state)`` on the event loop, bump the
shared generation, and wake this writer. The writer alone loads and replaces
``pending.json``. A generation waiter learns whether the snapshot containing
its change landed, without owning or cancelling the write task.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from kiro_crew.dashboard import mate_pending_reports as store

logger = logging.getLogger(__name__)

PENDING_WRITE_RETRY_SECS = 60.0
DRAIN_TIMEOUT_SECS = 2.0

Pending = dict[str, dict[str, dict[str, Any]]]


def _copy(pending: Pending) -> Pending:
    return {
        key: {worker: dict(entry) for worker, entry in workers.items()}
        for key, workers in pending.items()
        if workers
    }


def generation(state: Any) -> int:
    value = getattr(state, "_mate_wakes_generation", 0)
    return value if isinstance(value, int) else 0


def _event(state: Any) -> asyncio.Event:
    event = getattr(state, "_mate_pending_write_event", None)
    if not isinstance(event, asyncio.Event):
        event = asyncio.Event()
        state._mate_pending_write_event = event
    return event


def _waiters(state: Any) -> list[tuple[int, asyncio.Future[bool]]]:
    return vars(state).setdefault("_mate_pending_write_waiters", [])


def _resolve(state: Any, through: int, landed: bool) -> None:
    kept: list[tuple[int, asyncio.Future[bool]]] = []
    for wanted, waiter in _waiters(state):
        if wanted <= through:
            if not waiter.done():
                waiter.set_result(landed)
        else:
            kept.append((wanted, waiter))
    state._mate_pending_write_waiters = kept
    state._mate_pending_write_result = (through, landed)
    if landed:
        state._mate_pending_written_generation = max(
            through, getattr(state, "_mate_pending_written_generation", 0)
        )


def _merge_loaded(state: Any, loaded: Pending) -> None:
    from kiro_crew.dashboard import mate_thread_wakes as wakes

    pending = wakes._pending(state)
    for key, workers in loaded.items():
        held = pending.setdefault(key, {})
        for worker, entry in workers.items():
            current = held.get(worker)
            if current is None:
                held[worker] = entry
            else:
                current["turns"] += entry["turns"]
    if loaded:
        logger.info("restored pending worker reports for %d thread(s)", len(loaded))
    for key in list(pending):
        wakes.schedule_flush(state, key)


def _load_or_set_aside() -> Pending:
    import time

    from kiro_crew.dashboard.crew_api_approval_records import set_aside

    path = store.record_path()
    try:
        return store.load(path)
    except (ValueError, RecursionError):
        moved = set_aside(path, time.time())
        logger.warning("pending worker report record was not valid; moved to %s", moved)
        return {}


def _save(snapshot: Pending, last_written: Pending | None) -> Pending:
    if store.fits(snapshot):
        if not store.save(store.record_path(), snapshot):
            raise OSError("pending worker report snapshot did not fit")
        return snapshot
    logger.warning("pending worker report record is full: new reports kept in memory only")
    if last_written is None:
        # A failed write leaves the durable state unknown, so read it back from the file;
        # one that cannot be read raises and the write fails closed.
        last_written = store.load(store.record_path())
    kept = {
        key: {
            worker: dict(entry)
            for worker, entry in workers.items()
            if worker in snapshot.get(key, {})
        }
        for key, workers in last_written.items()
        if key in snapshot
    }
    kept = {key: workers for key, workers in kept.items() if workers}
    if kept != last_written and not store.save(store.record_path(), kept):
        raise OSError("durable pending worker reports exceed the record size limit")
    return kept


async def _run(state: Any) -> None:
    from kiro_crew.dashboard import mate_thread_wakes as wakes

    last_written: Pending | None = None
    loaded = False
    write_failed = False
    retry: asyncio.TimerHandle | None = None
    event = _event(state)

    def arm_retry() -> None:
        nonlocal retry
        if retry is not None and not retry.cancelled():
            return

        def retry_write() -> None:
            nonlocal retry
            retry = None
            event.set()

        retry = asyncio.get_running_loop().call_later(wakes.PENDING_WRITE_RETRY_SECS, retry_write)

    while True:
        task = asyncio.current_task()
        if not loaded:
            try:
                last_written = await asyncio.to_thread(_load_or_set_aside)
                _merge_loaded(state, last_written)
                state._mate_wakes_taken_back = True
                loaded = True
            except Exception:
                logger.warning("pending worker reports could not be restored", exc_info=True)
                arm_retry()
        if not event.is_set() and task is not None:
            task.set_name("mate-pending-writer")
        await event.wait()
        if task is not None:
            task.set_name("mate-pending-writer-busy")
        event.clear()
        target = generation(state)
        snapshot = _copy(wakes._pending(state))
        try:
            if not loaded:
                raise OSError("pending worker report record has not been read")
            last_written = await asyncio.to_thread(_save, snapshot, last_written)
        except Exception:
            last_written = None
            write_failed = True
            logger.warning("pending worker reports could not be kept on disk", exc_info=True)
            _resolve(state, target, False)
            arm_retry()
            continue
        if retry is not None:
            retry.cancel()
            retry = None
        _resolve(state, target, True)
        if write_failed:
            write_failed = False
            for key in list(wakes._pending(state)):
                wakes.schedule_flush(state, key)


def start(state: Any) -> asyncio.Task[Any]:
    task = getattr(state, "_mate_pending_writer_task", None)
    if not isinstance(task, asyncio.Task) or task.done():
        task = asyncio.get_running_loop().create_task(_run(state), name="mate-pending-writer-busy")
        # The state attribute is the task's strong reference. It stays out of
        # ``_background_tasks``: the writer runs for the gateway's life, and that set
        # holds work its owners await to completion.
        state._mate_pending_writer_task = task
    return task


def changed(state: Any) -> int:
    state._mate_wakes_generation = generation(state) + 1
    start(state)
    _event(state).set()
    return generation(state)


async def written(state: Any, wanted: int) -> bool:
    result = getattr(state, "_mate_pending_write_result", (-1, False))
    if result[0] >= wanted:
        return bool(result[1])
    waiter = asyncio.get_running_loop().create_future()
    _waiters(state).append((wanted, waiter))
    start(state)
    return await waiter


async def drain(state: Any) -> bool:
    """Bound shutdown on the latest requested write. Never raises."""
    wanted = generation(state)
    if wanted <= 0:
        return True
    try:
        return await asyncio.wait_for(
            asyncio.shield(written(state, wanted)), timeout=DRAIN_TIMEOUT_SECS
        )
    except Exception:
        logger.warning("pending worker reports did not drain before shutdown", exc_info=True)
        return False
