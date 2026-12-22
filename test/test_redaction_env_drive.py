"""A PowerShell ``$env:`` credential whose closing quote is not read is masked to the end of
its line or of the string it sits in, whichever comes first, and never further.

However long the value is, none of it shows past the tag; whatever opens it and however its
``=`` is spaced, the JSON record it sits in keeps every other field and still parses. A stream
writes what the whole text does at every split, until it has held a value 4 KiB.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from kiro_crew import security
from kiro_crew.security import text_redaction
from kiro_crew.security.redaction_structured import StreamRedactor, redact
from kiro_crew.security.redaction_structured.known_key import LITERAL_MIN, _written
from kiro_crew.security.redaction_structured.model import TAG as REDACTED
from kiro_crew.security.redaction_structured.model import TEXT_AFTER_TAG
from kiro_crew.testing.synthetic_credentials import ALNUM, github_classic, synth

QUOTES = {"single": "'", "double": '"'}
#: How the ``=`` is spaced; JSON writes the tab as ``\t``.
FORMS = {"glued": ("", ""), "spaced": (" ", " "), "tab": ("\t", "\t"), "blanks": (" " * 12,) * 2}
#: The string fields of :data:`RECORD`, as paths into it.
FIELDS = (("title",), ("cmd",), ("note",), ("meta", "k"), ("tail",))
RECORD = {
    "id": 7,
    "title": "deploy",
    "cmd": "cd C:/w; ./build.ps1",
    "note": "日本語：ＯＫ",
    "meta": {"k": "v", "n": 1.5},
    "tail": "end",
}


def _windows(value: str) -> list[str]:
    return [value[i : i + 8] for i in range(len(value) - 7)]


def _fed(text: str, size: int) -> tuple[str, list]:
    s = StreamRedactor()
    out = "".join(s.feed(text[i : i + size]) for i in range(0, len(text), size))
    return out + s.flush(), s.spans


def _everywhere(text: str, sizes: tuple[int, ...] = (1, 7, 64)) -> tuple[str, list]:
    """``redact(text)``, after checking that ``redact_credentials`` writes the same text, a stream
    fed *text* in pieces of each size the same text and spans, and both streams the same text in
    7-character pieces."""
    whole = redact(text)
    assert security.redact_credentials(text)[0] == whole[0]
    for size in sizes:
        assert _fed(text, size) == whole, size
    for stream in (security.StreamRedactor(), StreamRedactor()):
        fed = "".join(stream.feed(text[i : i + 7]) for i in range(0, len(text), 7))
        assert fed + stream.flush() == whole[0]
    return whole


def _split(text: str, cut: int) -> tuple[str, list]:
    s = StreamRedactor()
    out = s.feed(text[:cut]) + s.feed(text[cut:])
    return out + s.flush(), s.spans


def _with(record: dict, path: tuple[str, ...], text: str) -> dict:
    out = json.loads(json.dumps(record))
    *parents, last = path
    holder = out
    for key in parents:
        holder = holder[key]
    holder[last] = text
    return out


@pytest.mark.parametrize("quote", QUOTES)
@pytest.mark.parametrize("form", ["glued", "spaced"])
def test_a_value_past_the_literal_limit_is_masked_whole(quote: str, form: str) -> None:
    """A value of 520 characters with no closing quote: the mask runs past the 512 a quote is
    looked for in, to the end of its line or JSON string, so not even its last 8 show; single
    quoted in a record a JSON string encodes (a tool call's arguments), to that record's string
    (a double quote there is written ``\\\\\\"``, which is not read as one, as on main)."""
    value = synth(520, ALNUM, 50270)
    left, right = FORMS[form]
    head = f"Write-Host go; $env:API_KEY{left}={right}{QUOTES[quote]}"
    record = {"command": head + value, "next": "Write-Host done"}
    for text, want in (
        (f"{head}{value}\nWrite-Host done", f"{head}{TEXT_AFTER_TAG}\nWrite-Host done"),
        (json.dumps(record), json.dumps({**record, "command": head + TEXT_AFTER_TAG})),
        (
            json.dumps({"args": json.dumps(record)}),
            json.dumps({"args": json.dumps({**record, "command": head + TEXT_AFTER_TAG})}),
        ),
    )[: 3 if quote == "single" else 2]:
        whole = _everywhere(text, (1, 7, 64, 512))
        assert whole[0] == want
        assert not any(w in whole[0] for w in _windows(value))


def test_a_stream_masks_a_value_whose_end_has_not_come_within_its_hold() -> None:
    """A stream holds a value whose end it has not read 4 KiB from its start, then masks it with
    the rest of its line, even where the whole text ends it at its JSON string: the next line is
    sent, and no part of the value is."""
    value = synth(6000, ALNUM, 50271)
    head = "$env:API_KEY = '"
    text = f"{head}{value}\nWrite-Host done"
    assert _fed(text, 256)[0] == redact(text)[0] == f"{head}{TEXT_AFTER_TAG}\nWrite-Host done"
    text = json.dumps({"c": head + value, "d": "x"}) + "\nnext"
    assert json.loads(redact(text)[0].split("\n")[0]) == {"c": head + TEXT_AFTER_TAG, "d": "x"}
    assert _fed(text, 256)[0] == '{"c": "' + head + TEXT_AFTER_TAG + "\nnext"


def test_a_line_of_values_masked_into_each_other_is_masked_once_it_runs_past_the_hold() -> None:
    """A line of values each masked into the next, past 4 KiB: both streams mask it from its first
    value as soon as the run is 4 KiB long, as the whole text masks it, instead of holding the
    line to its end, and then send the next line."""
    unit = "$env:API_KEY = 'ab\u2019cd $env:PASSWORD = \"$(Get-Secret -Name 'a') "
    text = "Write-Host go; " + unit * 200 + "\nWrite-Host done\n"
    head = "Write-Host go; $env:API_KEY = '" + TEXT_AFTER_TAG
    assert redact(text)[0] == head + "\nWrite-Host done\n"
    for stream in (StreamRedactor(), security.StreamRedactor()):
        assert "".join(stream.feed(text[i : i + 1024]) for i in range(0, 8192, 1024)) == head
        rest = "".join(stream.feed(text[i : i + 1024]) for i in range(8192, len(text), 1024))
        assert rest + stream.flush() == "\nWrite-Host done\n"


@pytest.mark.parametrize("side", ["before", "after"])
def test_a_stream_reads_a_drive_name_only_within_its_look_behind(side: str) -> None:
    """With about 1,100 blanks between the drive's name and its quoted value, more than a stream
    looks back for that name, the whole text masks the value and both streams show it, as main
    shows it; with 900 blanks both streams mask it too."""
    value = synth(16, ALNUM, 50276)
    for blanks, shown in ((900, False), (1100, True)):
        eq = " " * blanks + "=" if side == "before" else "=" + " " * blanks
        text = f"$env:API_KEY{eq}'{value}'; run\n"
        assert value not in redact(text)[0]
        assert value not in security.redact_credentials(text)[0]
        for stream in (StreamRedactor(), security.StreamRedactor()):
            fed = "".join(stream.feed(text[i : i + 64]) for i in range(0, len(text), 64))
            assert (value in fed + stream.flush()) is shown, (blanks, type(stream))


def _drive_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Where :func:`.env_drive._drive_value` is called from now on, one start per call."""
    from kiro_crew.security.redaction_structured import env_drive

    calls: list[int] = []
    read = env_drive._drive_value

    def counted(rd, vs, gate, key, **kw):  # type: ignore[no-untyped-def]
        calls.append(vs)
        return read(rd, vs, gate, key, **kw)

    monkeypatch.setattr(env_drive, "_drive_value", counted)
    return calls


def test_a_whole_text_over_the_bound_is_read_without_the_drive_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A whole text longer than 256 KiB never calls the drive's value reader, counted, not timed;
    one at the bound does, and so does a stream's window over it."""
    from kiro_crew.security import redaction

    line = f"$env:API_KEY = 'Zq8Lm4Rt9Vw2{synth(8, ALNUM, 50277)}\n"
    over = line * (redaction._WHOLE_READ_MAX // len(line) + 1)
    at = over[: redaction._WHOLE_READ_MAX]
    calls = _drive_reads(monkeypatch)
    security.redact_credentials(over)
    assert calls == []
    security.redact_credentials(at)
    assert calls
    calls.clear()
    previous = redaction._TOKEN_PARAM_EXEMPT_SUSPENDED.get()
    redaction._TOKEN_PARAM_EXEMPT_SUSPENDED.set(True)
    try:
        security.redact_credentials(over)
    finally:
        redaction._TOKEN_PARAM_EXEMPT_SUSPENDED.set(previous)
    assert calls


def test_what_main_masks_is_still_masked_in_a_whole_text_over_the_bound() -> None:
    """Over the bound a text is read as main reads it: a value glued to the drive's ``=`` is masked
    to its first quote, a whole scoped variable and a value with blanks around the ``=`` are shown,
    and every other credential is masked as below the bound."""
    from kiro_crew.security import redaction

    a, b, c = (synth(16, ALNUM, 50278 + k) for k in range(3))
    token = github_classic(seed=50281)
    lines = (
        f"$env:API_KEY='{a}'; run",
        f'$Env:DB_PASSWORD="{b}"',
        f'{{"cmd": "$env:API_KEY=\'{c}", "d": "it\'s"}}',
        f"export GITHUB_TOKEN={token}",
        '$env:API_KEY="$env:OTHER"',
        f"$env:API_KEY = '{a}{b}'",
    )
    pad = "x" * redaction._WHOLE_READ_MAX + "\n"
    out = security.redact_credentials(pad + "\n".join(lines))[0][len(pad) :].split("\n")
    assert out == [
        f"$env:API_KEY='{REDACTED}'; run",
        f'$Env:DB_PASSWORD="{REDACTED}"',
        f'{{"cmd": "$env:API_KEY=\'{REDACTED}\'s"}}',
        f"export GITHUB_TOKEN={REDACTED}",
        '$env:API_KEY="$env:OTHER"',
        f"$env:API_KEY = '{a}{b}'",
    ]


_CASES = list(itertools.product(QUOTES, FORMS, (511, 512, 513, 1100)))


@pytest.mark.parametrize(
    "quote, form, n, turn",
    [(*case, turn) for turn, case in enumerate(_CASES)],
    ids=["-".join(map(str, case)) for case in _CASES],
)
def test_a_cut_off_value_in_one_field_keeps_every_other_field(
    quote: str, form: str, n: int, turn: int
) -> None:
    """Any one string field of a record replaced by a cut-off assignment: the redacted record
    parses, every other field is unchanged, that field keeps its text up to the opening quote,
    and no 8 characters of the value show; ASCII-escaped or not, whole and at every split of a
    stream (one field and escaping per case, turning through them all)."""
    value = synth(n, ALNUM, 50272 + n)
    left, right = FORMS[form]
    head = f"run: $env:API_KEY{left}={right}{QUOTES[quote]}"
    windows = _windows(value)
    for i, (path, ascii_only) in enumerate(itertools.product(FIELDS, (True, False))):
        text = json.dumps(_with(RECORD, path, head + value), ensure_ascii=ascii_only)
        whole = redact(text)
        assert json.loads(whole[0]) == _with(RECORD, path, head + TEXT_AFTER_TAG)
        assert not any(w in whole[0] for w in windows)
        assert json.loads(security.redact_credentials(text)[0]) == json.loads(whole[0])
        if i == turn % (len(FIELDS) * 2):
            for cut in range(1, len(text)):
                assert _split(text, cut) == whole, cut


_SHORT = list(itertools.product(QUOTES, FORMS, range(LITERAL_MIN + 3)))


@pytest.mark.parametrize(
    "quote, form, n", _SHORT, ids=["-".join(map(str, case)) for case in _SHORT]
)
def test_a_short_cut_off_value_keeps_the_next_member_unless_main_reads_into_it(
    quote: str, form: str, n: int
) -> None:
    """A cut-off value of 0 to 8 characters whose next member holds an apostrophe: single quoted
    and glued to its ``=``, at any length, it is masked on to that apostrophe, as main's reading
    of it runs, the member between included; spaced, it is masked to its string's end at any
    length, and double quoted from :data:`LITERAL_MIN`, a shorter one shown as on main, and the
    record keeps every member; compact or not, as written or (single quoted, with no tab, which
    is written ``\\\\t`` there) in a record a JSON string encodes, whole and streamed."""
    value = synth(n, ALNUM, 50275 + n) if n else ""
    left, right = FORMS[form]
    head = f"$env:API_KEY{left}={right}{QUOTES[quote]}"
    record = {"id": "1", "text": head + value, "next": "It's ready", "id2": "2"}
    if n and quote == "single" and form == "glued":
        want = {"id": "1", "text": head + TEXT_AFTER_TAG + "'s ready", "id2": "2"}
    else:
        masked = n >= LITERAL_MIN or (n > 0 and quote == "single")
        want = {**record, "text": head + (TEXT_AFTER_TAG if masked else value)}
    nesting = (False, True) if quote == "single" and form != "tab" else (False,)
    for separators, nested in itertools.product(((", ", ": "), (",", ":")), nesting):
        text = json.dumps(record, separators=separators)
        text = json.dumps({"args": text}) if nested else text
        read = (lambda s: json.loads(json.loads(s)["args"])) if nested else json.loads
        whole = redact(text)
        assert read(whole[0]) == want
        assert read(security.redact_credentials(text)[0]) == want
        for size in (1, 7, 64):
            assert _fed(text, size) == whole, size


@pytest.mark.parametrize("eq", ["=", " = "])
def test_prose_before_a_quote_never_shortens_the_mask(eq: str) -> None:
    """Prose whose ``, "`` looks like a member after a JSON value (after a digit, or a word ending
    in ``e`` or ``l`` as ``true``, ``false`` and ``null`` do), and a JSON record after a log
    prefix on its line, are no JSON the grammar reads from a line's start: a ``"`` in the value
    is a character of it, so the value and the text after it are masked to the end of the line,
    never only up to that ``"``; whole and streamed."""
    for lead in ('For example, "', 'In step 2, "', 'Use the file, "', 'Then call, "'):
        for opener, value, rest in (
            ("'", "Ab3dE", '", "Zr4tW8xQ2\'"'),
            ("'", "Ab", '", "Zr4tW8xQ2\'"'),
            ('\\"', "Ab3dE", '", 7]\\""'),
        ):
            head = f"{lead}$env:API_KEY{eq}{opener}"
            for text in (
                head + value + rest,
                "2026-12-25 INFO {" + head[len(lead) - 1 :] + value + rest,
            ):
                start = text.index(opener, text.index("$env:")) + len(opener)
                assert _everywhere(text)[0] == text[:start] + TEXT_AFTER_TAG, text


@pytest.mark.parametrize("eq", ["=", " = "])
def test_a_json_line_the_grammar_refuses_is_prose(eq: str) -> None:
    """A value that starts a line with ``{`` or ``[`` but that JSON's grammar refuses before it
    closes and its line ends, right after a string's close, a token later, past the value that
    closed, on a later line of an indented record, or by the end of the text while it is still
    open, holds no verified string: a ``"`` in the drive value is a character of it, so the value
    and the text after it are masked to the end of the line, never only up to that ``"``; whole,
    through ``redact_credentials`` and in both streams. One level down a refusal, or the end of
    the string around the record, leaves the value to the reading of that string."""
    head = f"$env:DB_PASSWORD{eq}'"
    for lead, rest in (
        ('{"step": "deploy", "cmd": "', 'xK9#pQ" Lm2vQ8wR4z\'; ./run.ps1"}'),
        ('{"step": "deploy", "cmd": "', 'xK9#pQ"]Lm2vQ8wR4z\'; ./run.ps1"}'),
        ('{"msg": "running ', 'Zq8v"Nk2LmP4xR7tY\'", "lvl": 1}'),
        ('{"c": "', 'xK9#pQ", Lm2vQ8wR4z\'"}'),
        ('{"c": "', "xK9#pQ\"} Lm2vQ8wR4z'"),
        ('["pwsh", "-c", "', "xK9#pQ\"] Lm2vQ8wR4z'"),
    ):
        text = lead + head + rest
        assert _everywhere(text)[0] == text[: len(lead + head)] + TEXT_AFTER_TAG, text
    pair = 'xK9#pQ", "Lm2vQ8wR4z\'"'
    for text in (
        '{\n  "c": "' + head + pair + "\n  oops\n}",
        'For example:\n{"c": "' + head + pair + "\nThat sets it.",
        '{"c": "' + head + pair,
        '[[[{"c": "' + head + pair,
        '{\n  "c": "' + head + pair + "\n",
        '{"c": "' + head + pair + "\r\noops",
    ):
        whole = _everywhere(text)
        assert whole[0].startswith(text[: text.index("xK9#")] + TEXT_AFTER_TAG), text
        assert "Lm2v" not in whole[0]
    record = '{\n  "c": "' + head + 'abcdef",\n  "d": "It\'s"\n}'
    cut = record.index("abcdef")
    assert redact(record)[0] == record[:cut] + TEXT_AFTER_TAG + record[cut + 6 :]
    for nested in (
        '{"a": "{\\"c\\": \\"' + head + 'xK9#pQ\\" Lm2vQ8wR4z\'\\"}"}',
        '{"a": "{\\"c\\": \\"' + head + 'xK9#pQ\\", \\"Lm2vQ8wR4z\'\\""}',
        '{"a": "{\\"c\\": \\"' + head + 'xK9#pQ\\", \\"Lm2vQ8wR4z\'\\"\\n oops"}',
    ):
        whole = redact(nested)
        assert "xK9#" not in whole[0] and "Lm2v" not in whole[0], nested
        assert _fed(nested, 7) == whole and security.redact_credentials(nested)[0] == whole[0]


@pytest.mark.parametrize("eq", ["=", " = "])
def test_a_string_the_end_of_the_text_leaves_open_refuses_its_line(eq: str) -> None:
    """The end of the text inside a JSON string that never closed refuses its line as a line
    break there does, and so does the end of a string one level down whose decoded content
    leaves a string open: no string on that line ends the mask, so the value's second piece
    after the earlier ``"`` is masked, as with a line break after it; whole, through
    ``redact_credentials`` and in both streams."""
    head = f"$env:API_KEY{eq}'abcdefgh"
    for text in (
        '{"cmd": "' + head + '", "n": "ijklmn12\'',
        '["' + head + '", "ijklmn12\'',
        '{"m": "{\\"cmd\\": \\"' + head + '\\", \\"n\\": \\"ijklmn12\'"}',
    ):
        for tail in ("", "\n"):
            whole = _everywhere(text + tail)
            assert "ijkl" not in whole[0] and "abcd" not in whole[0], text + tail


def test_a_value_nested_past_the_depth_bound_is_prose() -> None:
    """A JSON value nested deeper than the read's depth bound is prose from the bracket past it:
    a value with a ``"`` in it there is masked to the end of its line, whole and in both
    streams, one at the bound keeps its string's end, and the state a stream carries over a
    long run of open brackets holds no more than the bound, at either level."""
    from kiro_crew.security.redaction_structured import json_lex

    bound = json_lex._DEPTH_MAX
    head = "$env:DB_PASSWORD = '"
    for depth, past in ((bound, False), (bound + 1, True)):
        text = "[" * depth + '"' + head + 'xK9#pQ", "Lm2vQ8wR4z\'"' + "]" * depth
        start = depth + 1 + len(head)
        rest = "" if past else text[start + 6 :]
        assert _everywhere(text, (64,))[0] == text[:start] + TEXT_AFTER_TAG + rest, depth
    for lead in ("", '["'):
        state = json_lex.json_after(None, lead + "[" * bound)
        level = state.inner if lead else state
        assert level is not None and level.depth == bound
        state = json_lex.json_after(None, lead + "[" * (bound * 4))
        level = state.inner if lead else state
        assert level is not None and level.depth == 0 and level.stack is None


def test_a_read_resumed_inside_an_escape_keeps_the_string_it_opens() -> None:
    """A stream carries the read's state from a cut anywhere, inside an escape too: a read
    resumed from that state, read in any two pieces, ends a value's string where the read of
    the whole text does, so a string one level down whose opening quote the cut splits
    (``\\`` | ``"``, or inside ``\\u0022``) keeps its end; and both streams mask a record one
    level down as the whole text does for every length of its cut-off value."""
    from kiro_crew.security.redaction_structured import json_lex

    inner = '{"cmd": "$env:API_KEY = \'abcdefgh", "n": "it\'s"}'
    for text in (json.dumps({"m": inner}), json.dumps({"m": inner}).replace('\\"', "\\u0022")):
        cs, n = text.index("abcdefgh"), len(text)
        want = json_lex.JsonRead(text, n, True, 0, None).end_at(cs)
        assert want is not None and text[want : want + 2] in ('\\"', "\\u"), text
        for start in range(1, cs):
            for k0 in {0, start // 2, start - 1}:
                state = json_lex.json_after(json_lex.json_after(None, text[:k0]), text[k0:start])
                assert json_lex.JsonRead(text, n, True, start, state).end_at(cs) == want, start
    for size in range(1, 31):
        head = "$Env:token = '" + "q" * size
        text = json.dumps({"args": json.dumps({"command": head, "e": "it's"})})
        whole = _everywhere(text)
        assert "it's" in whole[0] and "qqq" not in whole[0], size


@pytest.mark.parametrize("quote", ["'", '"', '\\"'])
@pytest.mark.parametrize("eq", ["=", " = "])
def test_a_value_the_end_of_the_text_cuts_is_masked_as_at_a_line_end(quote: str, eq: str) -> None:
    """A value the end of the text cuts, as a failed command's stderr ends once its last line
    break is stripped, is masked as the same value cut by a line break: a plain one of 24
    characters and a lookup cut inside its ``$(``, also one cut inside its ``\\"`` closer; whole
    and streamed (a piece that ends there is held until the stream flushes)."""
    for value in (synth(24, ALNUM, 50276), "$(Get-Secret -Name OpenAI", synth(12, ALNUM, 50277)):
        if value.startswith("$") and quote == "'":
            continue
        text = f"Error: $env:API_KEY{eq}{quote}{value}"
        assert (
            redact(text)[0] == redact(text + "\n")[0][:-1] == text[: -len(value)] + TEXT_AFTER_TAG
        )
        if quote == '\\"':
            text += "\\"
            assert redact(text)[0] == text[: -len(value) - 1] + TEXT_AFTER_TAG
        _everywhere(text)


@pytest.mark.parametrize("eq", ["=", " = "])
def test_a_quote_ends_the_mask_only_inside_a_string(eq: str) -> None:
    """A ``"`` ends the mask of a cut-off value only where it ends a string JSON's grammar read
    from a line that starts with ``{`` or ``[``. After a quote in a sentence, an inch mark,
    ``echo "``, a word and ``:`` or ``,``, or first on a line, whatever follows it (``": "Z``,
    ``", "Z``, ``": 1, "``, ``"]L``, ``":Z``, ``":7m``, ``"u``), also 1,100 characters into a
    line with no ``"``, it is a character of the value, also of one opened by ``\\"``, so the
    value is masked to the end of its line, never less than main masks it. In such a string it
    ends it, so a record keeps every member, however long or indented the record is, also in a
    record a JSON string encodes, where a closed value holding its quotes is masked between its
    own; whole and streamed."""
    head = f"$env:API_KEY{eq}'"
    for value in (
        'xK9#pQ"]Lm2vQ8wR4z',
        '{"user":"svc","pass":"Zq8vN2kLmP4xR7tY"}',
        'Ab3dE9":Zr4tW8xQ2',
        'Ab3dE":Zr4tW8xQ2',
        'Qz":7mW9rT2xK4pL8vN3',
    ):
        for lead in (
            "",
            "Write-Host 'He said \"hi'; ",
            '5" screen; ',
            'echo "; ',
            '# a "b\n',
            'Set it with: "',
            '"',
            "x" * 1100 + " ",
        ):
            text = f"{lead}{head}{value}'; ./run.ps1"
            assert _everywhere(text, (1, 64))[0] == lead + head + TEXT_AFTER_TAG
    for value in ('Ab3dE": "Zr4tW8xQ2', 'Ab3dE", "Zr4tW8xQ2', 'Q": 1, "x": "Zr4tW8xQ2'):
        for lead in (
            "",
            "Write-Host 'He said \"hi'; ",
            'Set it with: "',
            'Running: "',
            'Hello, "',
            '"',
            '"Write-Host hi; ',
            '# a "b\n',
        ):
            text = f"{lead}{head}{value}'; ./run.ps1\""
            assert _everywhere(text)[0] == lead + head + TEXT_AFTER_TAG
    escaped = f'$env:API_KEY{eq}\\"'
    for value in ('Ab3dE": "Zr4tW8xQ2', 'Ab3dE", 7]', 'Ab3dE\u2019xQ2": "Zr4tW8'):
        for lead in ('Set it with: "', 'pwsh -c "', 'Running: "', '"'):
            text = f'{lead}{escaped}{value}\\"; exit"'
            assert _everywhere(text, (1, 64))[0] == lead + escaped + TEXT_AFTER_TAG
    value = synth(16, ALNUM, 50274)
    for lead, indent in itertools.product(("", "x" * 1100), (None, 2)):
        record = {"detail": lead, "c": head + value, "d": "it is", "session": "origin"}
        text = json.dumps(record, indent=indent)
        whole = _everywhere(text, (7, 1024))
        assert json.loads(whole[0]) == {**record, "c": head + TEXT_AFTER_TAG}
    inner = {"c": head + '{"user":"svc","pass":"Zq8vN2kLmP4xR7tY"}\'', "d": "it's"}
    for record in ({"c": head + value, "d": "it is"}, inner):
        text = json.dumps({"args": json.dumps(record)})
        want = {**record, "c": head + (TEXT_AFTER_TAG if record is not inner else REDACTED + "'")}
        assert json.loads(json.loads(redact(text)[0])["args"]) == want
        assert _fed(text, 7) == redact(text)


@pytest.mark.parametrize("eq", ["=", " = "])
def test_a_quote_escaped_twice_never_closes_a_drive_value(eq: str) -> None:
    """A tool call's ``arguments`` that ``json.dumps`` wrote twice spells a curly quote
    ``\\\\u2019``, which no reading decodes: a single-quoted value whose doubled quote has that
    as either half (``'It’'s…'``, ``'It'’s…'``) is masked from its opening quote to the end of the
    string one level up, so none of it shows and the record still parses; a doubled ``''`` there
    is read as before, the command after it kept; whole, streamed and on the cron path."""
    tail = synth(16, ALNUM, 50310)
    for value, kept in (
        (f"It\u2019's-{tail}'", False),
        (f"It'\u2019s-{tail}'", False),
        (f"It''s-{tail}'", True),
    ):
        command = f"$env:API_KEY{eq}'{value}; Write-Host done"
        text = json.dumps({"name": "shell", "arguments": json.dumps({"command": command})})
        whole = _everywhere(text)
        assert tail not in whole[0]
        assert json.loads(whole[0])["name"] == "shell"
        assert ("Write-Host done" in whole[0]) is kept
        assert text_redaction.redact(text, escaped_quotes=True) == whole[0]


@pytest.mark.parametrize("eq", ["=", " = "])
def test_a_value_holding_a_lookup_is_masked_past_any_later_assignment(eq: str) -> None:
    """A double-quoted value holding a lookup that is not one whole flat lookup is masked to the
    end of its line or JSON string, whatever ``$env:`` assignment comes later: one whole flat
    lookup as a second statement (``; $env:TOKEN = "$(gh auth token)"; run``), or one inside the
    value's lookup, under any name and whether or not it is read, where the text after the lookup
    is the value's; and a lookup holding a curly quote that ``json.dumps`` escapes (``\\u201d``) is
    no flat lookup; plain and in a JSON record, whole and streamed."""
    tail = synth(14, ALNUM, 50311)
    head = f'$env:API_KEY{eq}"'
    for rest in (
        '$(Get-Secret -Name \'x\')"; $env:TOKEN = "$(gh auth token)"; run',
        f'$(Get-Item \'a\'; $env:B = "$(hostname)") {tail}"',
        f'$(Set-Item x; $env:PATH = "$(hostname)"){tail}"; run',
        f'$($env:STAMP = "$(Get-Date -Format \'yyyyMMdd\')"; $env:STAMP)-{tail}"',
        f'$(Get-Date)ab$($env:STAMP = "$(Get-Item "a")"){tail}"; echo ok',
        f'$(Get-Item \u201d)"){tail}"; echo ok',
        f'$(Get-Item \u2019)"){tail}\u2019){tail}"; echo ok',
    ):
        text = head + rest
        assert _everywhere(text)[0] == head + TEXT_AFTER_TAG
        out = _everywhere(json.dumps({"command": text, "session": "s1"}, indent=2))[0]
        assert tail not in out and json.loads(out)["session"] == "s1"
        assert redact(out)[0] == out


@pytest.mark.parametrize("drive", ["$env:", "$Env:"])
def test_a_line_of_values_holding_a_lookup_is_masked_once_to_its_end(drive: str) -> None:
    """A line of double-quoted values each holding a lookup that is not flat: the first is
    masked to the end of the line or JSON string past every later assignment, so a stream holds
    it its 4 KiB and then masks the rest of the line with it, in a JSON record the record's close
    too; no lookup shows either way."""
    line = f"{drive}API_KEY = \"$(Get-Secret -Name 'a')\"; " * 200
    head = f'{drive}API_KEY = "'
    record = json.dumps({"c": line}, ensure_ascii=False)
    whole = redact(line)
    assert whole[0] == head + TEXT_AFTER_TAG
    for size in (7, 1024):
        assert _fed(line, size) == whole
    assert redact(record)[0] == json.dumps({"c": head + TEXT_AFTER_TAG}, ensure_ascii=False)
    assert _fed(record, 1024)[0] == '{"c": "' + head.replace('"', '\\"') + TEXT_AFTER_TAG


class _Searched(str):
    """A ``str`` that counts the characters its ``find`` calls read: up to the end of what each
    finds, or its whole range when it finds nothing."""

    read = 0

    def find(self, sub, start=None, end=None):  # type: ignore[no-untyped-def,override]
        at = 0 if start is None else start
        stop = len(self) if end is None else min(end, len(self))
        k = super().find(sub, start, end)
        _Searched.read += max(0, (k + len(sub) if k != -1 else stop) - at)
        return k


#: A transcript of values each masked to the end of its line: one a line (LF or CRLF), or all on
#: one line; as written or as the one string of a JSON record (``notify()`` text, say).
_TRANSCRIPTS = {
    "lf": lambda line, n: (line + "\n") * n,
    "crlf": lambda line, n: (line + "\r\n") * n,
    "one line": lambda line, n: line * n,
}


@pytest.mark.parametrize("shape", _TRANSCRIPTS)
@pytest.mark.parametrize("in_json", [False, True], ids=["plain", "json"])
def test_a_transcript_of_values_masked_to_their_line_end_is_searched_in_linear_work(
    shape: str, in_json: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each value is masked to the end of its line or JSON string, and finding that end reads no
    more of the text the more of it follows: the characters the reader's searches read per
    character of text stay flat from 200 values to 1,600, counted through the text's own
    ``find``, never timed."""
    from kiro_crew.security.redaction_structured import known_key

    made = known_key._Reader.__init__

    def counted(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        made(self, *args, **kwargs)
        self.orig = _Searched(self.orig)

    monkeypatch.setattr(known_key._Reader, "__init__", counted)
    line = "$env:API_KEY = \"$(Get-Secret -Name 'a')x\"; "
    rates = []
    for n in (200, 1600):
        text = _TRANSCRIPTS[shape](line, n)
        if in_json:
            text = json.dumps({"text": text, "session": "s1"})
        _Searched.read = 0
        out = redact(text)[0]
        masks = 1 if in_json or shape == "one line" else n
        assert out.count(TEXT_AFTER_TAG) == masks and "Get-Secret" not in out
        rates.append(_Searched.read / len(text))
    assert rates[0] < 16, rates
    assert rates[1] <= rates[0] * 1.25, rates


#: How a lookup's argument is quoted inside its ``$( )``: either quote, escaped with a backtick
#: or a backslash, or doubled.
_ARG_QUOTES = ('"', "'", '`"', '\\"', '""', "''", "\u201d", "\u2019")
#: Where in a lookup its quoted argument sits: first, between two words, last.
_ARG_AT = (
    "$({q}yyyy{q} | Write-Output)",
    "$(Get-Date -Format {q}yyyy{q} -AsUTC)",
    "$(Get-Date {q}yyyy{q})",
)
#: The pieces a generated drive value is built of: a flat lookup, one holding a token that its
#: own row masks, one with a quoted argument (also a curly quote, which ``json.dumps`` escapes), a
#: nested one, one that sets another ``$env:`` name inside it and one cut off before its ``)``, a
#: braced, bare or scoped variable, a written run and a blank.
_PIECES = st.one_of(
    st.sampled_from(("Get-Date -Format yyyy", "Get-Secret -Name OpenAI", "hostname")).map(
        lambda cmd: ("lookup", f"$({cmd})")
    ),
    st.just(("keyed lookup", f"$(Get-Secret -Token {github_classic()})")),
    st.tuples(st.sampled_from(_ARG_AT), st.sampled_from(_ARG_QUOTES)).map(
        lambda at: ("quoted lookup", at[0].format(q=at[1]))
    ),
    st.sampled_from(
        ("$(Write-Output $(hostname))", '$(Join-Path $(Get-Date -Format "yyyy") x)')
    ).map(lambda lookup: ("nested lookup", lookup)),
    st.sampled_from(
        (
            "$($env:STAMP = \"$(Get-Date -Format 'yyyy')\"; $env:STAMP)",
            '$(Set-Item x; $env:B = "$(hostname)")',
            "$($env:B = 'v')",
        )
    ).map(lambda lookup: ("assigning lookup", lookup)),
    st.sampled_from(("$(Get-Date -Format yyyy", '$(Get-Date -Format "yyyy')).map(
        lambda lookup: ("open lookup", lookup)
    ),
    st.sampled_from(("${token}", "${x}", "$pw", "$apiKey", "$env:GITHUB_TOKEN")).map(
        lambda ref: ("reference", ref)
    ),
    st.tuples(st.integers(1, 14), st.integers(0, 61)).map(
        lambda n: ("written", synth(n[0], ALNUM, 50300 + n[1]))
    ),
    st.just(("blank", " ")),
)


#: Values for the examples below: a lookup, then a written run; one whole lookup.
_DATED = [("lookup", "$(Get-Date -Format yyyy)"), ("written", "Suffix")]
_QUOTED = [("quoted lookup", '$(Get-Date -Format "yyyy")'), ("written", "Suffix")]
_OPENAI = [("lookup", "$(Get-Secret -Name OpenAI)")]


def _examples(*cases: tuple[Any, ...]) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Hypothesis ``@example`` for each case, its last three arguments ``True, False, 7`` unless
    it gives them."""

    def add(test: Callable[..., None]) -> Callable[..., None]:
        for case in reversed(cases):
            test = example(*case, *(True, False, 7)[len(case) - 5 :])(test)
        return test

    return add


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.lists(_PIECES, min_size=1, max_size=4),
    st.sampled_from(("'", '"')),
    st.sampled_from(("=", " = ")),
    st.sampled_from(("API_KEY", "DB_PASSWORD")),
    st.sampled_from(("", "; echo ok", "\nWrite-Host done")),
    st.booleans(),
    st.booleans(),
    st.sampled_from((1, 7, 64)),
)
@_examples(
    (_DATED, '"', " = ", "DB_PASSWORD", ""),
    (_DATED, "'", "=", "DB_PASSWORD", ""),
    (_OPENAI, "'", " = ", "API_KEY", "; echo ok", True, False, 1),
    ([("keyed lookup", f"$(Get-Secret -Token {github_classic()})")], '"', "=", "API_KEY", ""),
    (_QUOTED, '"', " = ", "DB_PASSWORD", ""),
    (_QUOTED, '"', "=", "DB_PASSWORD", "; echo ok", True, True),
)
def test_a_drive_value_shows_only_as_one_whole_lookup_or_reference_or_a_value_no_label_masks(
    pieces: list[tuple[str, str]],
    quote: str,
    eq: str,
    label: str,
    tail: str,
    closed: bool,
    in_json: bool,
    size: int,
) -> None:
    """A quoted value on the ``$env:`` drive stays as written only when it is one whole flat
    lookup (``"$(Get-Secret -Name OpenAI)"``) or one whole reference in double quotes, which
    PowerShell expands, or a value main's literal gate leaves after any label (shorter than 6
    characters, a placeholder); a value that only starts with a lookup
    (``"$(Get-Date -Format yyyy)Suffix"``), one holding a lookup with a quoted argument
    (``"$(Get-Date -Format "yyyy")Suffix"``, also a curly one ``json.dumps`` escapes), a nested
    one, one setting another ``$env:`` name (``$($env:STAMP = "...")``), whatever that name, a
    cut-off one, or one single-quoted, which PowerShell writes as it is, shows none of its written
    runs before or after a lookup: lookups,
    references and written runs mixed in any order, either quote, glued or spaced, closed or cut
    off, on its own or in a JSON record, whole and streamed; redacting the result again leaves it
    as it is. In single quotes a lone ``'`` or curly single quote inside a lookup closes the value,
    so what follows it is no part of it."""
    value = "".join(text for _, text in pieces)
    head = f"$env:{label}{eq}{quote}"
    text = head + value + (quote if closed else "") + tail
    if in_json:
        text = json.dumps({"command": text, "session": "s1"})
    out = redact(text)[0]
    assert _fed(text, size)[0] == out
    assert redact(out)[0] == out
    if in_json:
        assert json.loads(out)["session"] == "s1"
    # One whole lookup or reference, also a scoped variable whose name a written run lengthens
    # (``$env:GITHUB_TOKENab12``), is expanded in double quotes.
    name = value.removeprefix("$env:")
    whole = (
        closed
        and quote == '"'
        and (
            (len(pieces) == 1 and pieces[0][0] in ("lookup", "reference"))
            or (name != value and all(ch in ALNUM or ch == "_" for ch in name))
        )
    )
    if whole:
        assert out == text
    closes_early = quote == "'" and any(
        q in run.replace("''", "") for _, run in pieces for q in "'\u2018\u2019\u201a\u201b"
    )
    if whole or closes_early or len(value) < LITERAL_MIN or not _written(value):
        return
    assert out != text
    assert not any(kind == "written" and len(run) >= 4 and run in out for kind, run in pieces)
