"""A whole text over ``redaction._DECODED_TEXT_MAX`` is read as written only, as main reads it.

The decoded reading (``readings.json_reading``) costs several times the reading as written,
and many callers redact a whole text on the gateway's event loop. A stream's window, and
each read of its buffer that places a cut, is read decoded at any length, so the windows of
one value are read alike. A file diff decides once per side, before its first chunk.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path

import pytest

from kiro_crew.dashboard.file_diff import redact_stream
from kiro_crew.security import redaction, text_redaction
from kiro_crew.security.redaction import redact_credentials
from kiro_crew.security.redaction_structured import engine
from kiro_crew.security.text_redaction import StreamRedactor, redact
from kiro_crew.testing.synthetic_credentials import ALNUM, synth

#: Plain ASCII JSON three strings deep: every quote but the outer ones escaped.
_NESTED = (
    '{"m": "{\\"log\\": \\"{\\\\\\"api_key\\\\\\": \\\\\\"k9Fz2Lq8Rt0\\\\\\", '
    '\\\\\\"u\\\\\\": \\\\\\"x\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\"y\\\\\\"}\\"}"}\n'
)


def _filled(n: int) -> str:
    return (_NESTED * (n // len(_NESTED) + 1))[:n]


@pytest.fixture
def bound() -> int:
    """The bound, read when a test runs (``redaction._DECODED_TEXT_MAX``)."""
    return redaction._DECODED_TEXT_MAX


@pytest.fixture
def scanned(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The characters handed to ``engine._scan`` so far, in its one element."""
    seen = [0]
    real = engine._scan

    def counting(text: str, *args: object, **kwargs: object) -> object:
        seen[0] += len(text)
        return real(text, *args, **kwargs)

    monkeypatch.setattr(engine, "_scan", counting)
    return seen


def test_a_whole_text_over_the_bound_is_scanned_once(scanned: list[int], bound: int) -> None:
    for n in (bound, bound + 1, 4 * bound):
        text = _filled(n)
        scanned[0] = 0
        redact_credentials(text)
        if n > bound:
            assert scanned[0] == len(text), n
        else:
            assert scanned[0] > len(text), "the decoded reading did not run below the bound"


_SECRETS = [synth(24, ALNUM, 1), synth(20, ALNUM, 2), synth(40, ALNUM, 3)]


@pytest.mark.parametrize(
    ("line", "secret"),
    [
        (json.dumps({"api_key": _SECRETS[0]}), _SECRETS[0]),
        ("password=" + _SECRETS[1], _SECRETS[1]),
        ("Authorization: Bearer " + _SECRETS[2], _SECRETS[2]),
    ],
    ids=["json-member", "labelled", "bearer"],
)
@pytest.mark.parametrize("at", ["start", "middle", "end"])
def test_a_credential_main_masks_is_masked_above_the_bound(
    line: str, secret: str, at: str, bound: int
) -> None:
    pad = _filled(bound)
    text = {
        "start": line + "\n" + pad,
        "middle": pad[: len(pad) // 2] + "\n" + line + "\n" + pad[len(pad) // 2 :],
        "end": pad + "\n" + line,
    }[at]
    stream = StreamRedactor()
    for name, out in (("whole", redact(text)), ("one chunk", stream.feed(text) + stream.flush())):
        assert secret not in out, name


def test_a_stream_places_its_cut_by_its_window_s_reading_above_the_bound(bound: int) -> None:
    # A value only the decoded reading masks: the window masks it, so the cut keeps it whole.
    token = "hf_" + synth(34, ALNUM, 4)
    buf = _filled(bound) + "\n" + json.dumps({"out": "ok\n" + token}) + "\n"
    at = buf.index(token)
    assert any(start <= at < end for start, end in text_redaction._batch_spans(buf))


def test_a_file_diff_side_over_the_bound_does_main_s_work(
    tmp_path: Path, scanned: list[int], bound: int
) -> None:
    from kiro_crew.security.redaction_structured.readings import escapes_as_written

    src, dst = tmp_path / "side.txt", tmp_path / "side.out"

    def work(n: int, as_written: bool) -> int:
        src.write_text(_filled(n), encoding="utf-8")
        scanned[0] = 0
        with escapes_as_written() if as_written else contextlib.nullcontext():
            redact_stream.redact_file(
                src, dst, redact, deadline=math.inf  # flake-ok: an infinite deadline, never a wait
            )
        return scanned[0]

    assert work(bound + 1, False) == work(bound + 1, True)
    assert work(bound, False) > work(bound, True), "the decoded reading did not run below the bound"


def test_a_file_diff_side_is_read_as_a_whole_text_of_as_many_characters(
    tmp_path: Path, bound: int
) -> None:
    # Over the bound in bytes, not in characters: read decoded, as a whole text that long is.
    token = "hf_" + synth(34, ALNUM, 5)
    line = json.dumps({"msg": "\u4e2d\u6587" * 40}, ensure_ascii=False) + "\n"
    text = line * (bound // 2 // len(line)) + json.dumps({"out": "ok\n" + token}) + "\n"
    assert len(text) <= bound < len(text.encode())
    src, dst = tmp_path / "side.txt", tmp_path / "side.out"
    src.write_text(text, encoding="utf-8")

    redact_stream.redact_file(
        src, dst, redact, deadline=math.inf  # flake-ok: an infinite deadline, never a wait
    )

    out = dst.read_text(encoding="utf-8")
    assert token not in out
    assert out == redact(text)
