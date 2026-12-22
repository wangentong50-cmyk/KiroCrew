"""PowerShell's ``$env:`` drive: where a quoted value set on it ends, and how far its mask runs.

:mod:`.known_key` reads a quoted value after the drive's ``=``
(:func:`.known_key._quoted_on_the_env_drive`) with :func:`_drive_value`; the rest of this module
serves it. A value PowerShell closes is masked between its quotes; one whose close is not read is
masked to the end of its line. Inside a JSON string that JSON's own grammar verified
(:mod:`.json_lex`), either mask ends at the latest where that string ends, but never before main's
own reading of a value glued to its ``=`` ends (:func:`_clamped`).
"""

from __future__ import annotations

from bisect import bisect_left

from kiro_crew.default_ignorable import DEFAULT_IGNORABLE

from .charsets import KEY_CHARS, KEY_MAX, ascii_lower
from .headers import _HOLD_MAX
from .json_lex import OPEN, JsonRead
from .known_key import (
    _MASK_HEAD,
    LITERAL_MAX,
    LITERAL_MIN,
    _closes,
    _literal_value,
    _More,
    _one_scoped_variable,
    _quoted_on_the_env_drive,
    _Reader,
    _value_after_sep,
)
from .model import PLAN_TAGS, TAIL_LINE

# What a plain literal on the ``$env:`` drive holds none of: a quote (also one of the curly
# quotes PowerShell reads as one), a backtick, a backslash or a line end (:func:`_plain_close`).
_DRIVE_STOPS = frozenset("'\"`\\\u2018\u2019\u201a\u201b\u201c\u201d\u201e\r\n")
# What a flat subexpression ``$( ... )`` on the drive holds none of: a quote, a backtick, a
# ``$``, a bracket or a line end (:func:`_one_subexpression`).
_FLAT_STOPS = (_DRIVE_STOPS - {"\\"}) | frozenset("$()[]{}")
# PowerShell's two quote families, single and double: the quotes that end a string a drive
# value opens with a quote of the family (as written, curly, or full-width, which the CJK pass
# reads as one), any two of which in a row are one quote written doubled (:func:`_plain_close`).
_SINGLE_CLOSERS = frozenset("'\u2018\u2019\u201a\u201b\uff07")
_DOUBLE_CLOSERS = frozenset('"\u201c\u201d\u201e\uff02')
# The quotes PowerShell itself reads as one family, which the readings of a value that is no
# plain literal close it with (:func:`_literal_end`): no full-width quote, which PowerShell
# reads as a character of the string and only the CJK pass folds onto a quote.
_PS_SINGLE = _SINGLE_CLOSERS - {"\uff07"}
_PS_DOUBLE = _DOUBLE_CLOSERS - {"\uff02"}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _quote_of(rd: _Reader, j: int, family: frozenset[str], in_json: bool) -> bool:
    """Whether a quote of *family* starts at *j*, as written or JSON-escaped (``\\"``, or a
    ``\\u`` escape such as ``\\u2019``, which ``json.dumps`` writes for a curly quote); in a
    JSON string (*in_json*), a ``"`` as written ends that string, so it is none."""
    if (ch := rd.raw(j)) != "\\":
        return ch in family and not (in_json and ch == '"')
    ch, w = _decoded(rd, j)
    return ch in family and (w == 6 or ch == '"')


def _escaped_again(rd: _Reader, j: int) -> bool:
    """Whether a ``\\uXXXX`` escape escaped again starts at *j*: two or more backslashes, ``u``
    and four hex digits, as a JSON string a further level down writes a character, a quote
    included (``\\\\u2019`` for ``’``). No reading decodes it, so no close is taken inside a
    value that holds one or right before one."""
    k = j
    while rd.raw(k) == "\\" and k - j <= LITERAL_MAX:
        k += 1
    return k - j > 1 and rd.raw(k) == "u" and all(rd.raw(k + n) in _HEX_DIGITS for n in range(1, 5))


def _plain_close(rd: _Reader, cs: int, closer: str) -> int | None:
    """Where the drive value from *cs* closes when it is one plain literal of at most
    :data:`LITERAL_MAX` characters: no quote, backtick or backslash (:data:`_DRIVE_STOPS`) before
    its *closer* on its line, and no quote of the *closer*'s family right after it (``''``,
    ``'’``, ``""``, ``"”``, as written or JSON-escaped, :func:`_quote_of`), which PowerShell reads
    as one quote written doubled, nor a ``\\u`` escape escaped again (:func:`_escaped_again`);
    else None. A streamed piece that ends before its close asks for more; one the end of the text
    cuts is no plain literal, so it is masked as one not closed."""
    e = cs
    while e - cs < LITERAL_MAX and (ch := rd.at(e)) and ch not in _DRIVE_STOPS:
        e += 1
    if not _closes(rd, e, closer) or _escaped_again(rd, e + len(closer)):
        return None
    family = _SINGLE_CLOSERS if closer[-1] in _SINGLE_CLOSERS else _DOUBLE_CLOSERS
    return None if _quote_of(rd, e + len(closer), family, in_json=closer == '\\"') else e


def _one_subexpression(rd: _Reader, cs: int, closer: str) -> bool:
    """Whether the double-quoted drive value from *cs* is one flat subexpression
    (``"$(Get-Secret -Name OpenAI -AsPlainText)"``), which names a command, not a value: ``$(``,
    at most :data:`LITERAL_MAX` characters with none of :data:`_FLAT_STOPS`, then ``)`` and
    *closer*, read as :func:`_plain_close` reads it. After a JSON-escaped ``\\"`` they are read
    JSON-decoded (:func:`_decoded`), so an escape that writes a quote (``\\u201d``) is one."""
    if closer[-1] != '"' or rd.raw(cs) != "$" or rd.raw(cs + 1) != "(":
        return False
    e = cs + 2
    while e - cs < LITERAL_MAX:
        ch, w = _decoded(rd, e) if closer == '\\"' else (rd.at(e), 1)
        if not ch or ch in _FLAT_STOPS:
            break
        e += w
    if e - cs >= LITERAL_MAX or rd.raw(e) != ")":
        return False
    return rd.raw(e + 1) == closer[0] and _plain_close(rd, e + 1, closer) is not None


_LINE_ENDS = ("", "\n", "\r")
# What a value's own reading gives where no quote after it is taken for its close, a ``$(`` in
# double quotes or a ``\u`` escape escaped again (:func:`_reading_close`): its mask runs to the end
# of its line or JSON string, past any later assignment (:func:`_literal_end`).
_UNTRUSTED = (-1, False)
# How a reading takes a drive value's characters (:func:`_char`): as written, folded (the CJK
# pass), backslash-escaped, JSON-decoded, or JSON-decoded and backslash-escaped.
_AS_WRITTEN, _FOLDED, _ESCAPED, _JSON_DECODED, _JSON_ESCAPED = range(5)


def _decoded(rd: _Reader, j: int) -> tuple[str, int]:
    """The JSON-decoded character at *j* and how many characters it spans: ``\\uXXXX`` one, a
    backslash and the character after it that character (not before a line end), and a ``"`` as
    written, which ends the JSON string, none (``""``), so the line ends there too."""
    ch = rd.raw(j)
    if ch == '"':
        return "", 1
    if ch != "\\" or (nxt := rd.raw(j + 1)) in _LINE_ENDS:
        return ch, 1
    code = "".join(rd.raw(j + k) for k in range(2, 6)) if nxt == "u" else ""
    if len(code) == 4 and all(c in _HEX_DIGITS for c in code):
        return chr(int(code, 16)), 6
    return nxt, 2


def _char(rd: _Reader, j: int, how: int) -> tuple[str, int]:
    """The character a reading (:data:`_AS_WRITTEN` and the others) takes at *j*, and how
    many characters of the text it spans; escaped, a backslash and the character after it
    are no quote (a blank)."""
    if how == _FOLDED:
        return rd.at(j), 1
    if how < _JSON_DECODED:
        ch = rd.raw(j)
        if how == _ESCAPED and ch == "\\" and rd.raw(j + 1) not in _LINE_ENDS:
            return " ", 2
        return ch, 1
    ch, w = _decoded(rd, j)
    if how == _JSON_ESCAPED and ch == "\\" and (nxt := _decoded(rd, j + w))[0]:
        return " ", w + nxt[1]
    return ch, w


def _reading_close(
    rd: _Reader, cs: int, quotes: frozenset[str], double: bool, how: int, strict: bool
) -> tuple[int, bool] | None:
    """How far one reading of the drive value from *cs* takes it (:func:`_char`), and whether
    it closes there: at the first of *quotes* that is not one of two in a row, which PowerShell
    reads as one quote written doubled; in a *double* quoted value a backtick escapes the character
    after it. One that does not close runs to where its line, or in a decoded reading the JSON
    string, ends. None past :data:`LITERAL_MAX` characters. When *strict*, as a value's own
    reading is, :data:`_UNTRUSTED` at a ``\\u`` escape escaped again inside the value or right
    after a quote (:func:`_escaped_again`), or in a *double* quoted value at a ``$(``, after which
    no quote is taken for its close; else, as :func:`_line_end` looks at a later value, a flat
    ``$( ... )`` (none of :data:`_FLAT_STOPS` inside) is read to its ``)`` and any other ``$(``
    gives None."""
    i = cs
    while i - cs <= LITERAL_MAX:
        if strict and rd.raw(i) == "\\" and rd.raw(i - 1) != "\\" and _escaped_again(rd, i):
            return _UNTRUSTED
        ch, w = _char(rd, i, how)
        if ch in _LINE_ENDS:
            return i, False
        if ch in quotes:
            if strict and _escaped_again(rd, i + w):
                return _UNTRUSTED
            nxt, nw = _char(rd, i + w, how)
            if nxt not in quotes:
                return i, True
            w += nw
        elif double and ch == "`":
            nxt, nw = _char(rd, i + w, how)
            if nxt in _LINE_ENDS:
                return i + w, False
            w += nw
        elif double and ch == "$" and (paren := _char(rd, i + w, how))[0] == "(":
            if strict:
                return _UNTRUSTED
            w += paren[1]
            while (sub := _char(rd, i + w, how))[0] not in _FLAT_STOPS and sub[0]:
                w += sub[1]
            if sub[0] != ")":
                return None
            w += sub[1]
        i += w
    return None


def _drive_at(rd: _Reader, i: int) -> int | None:
    """Where the value opens of another ``$env:`` assignment of a quoted value, whatever its
    name, that starts at *i*, with any blanks or none around its ``=``
    (:func:`_quoted_on_the_env_drive`); else None."""
    if ascii_lower("".join(rd.at(i + n) for n in range(5))) != "$env:":
        return None
    k = i + 5
    while (ch := rd.at(k)) and ch in KEY_CHARS and k - i <= KEY_MAX + 5:
        k += 1
    j = rd.blanks(k, escaped_tab=True, hold=True) if k > i + 5 else None
    if j is None or rd.at(j) != "=":
        return None
    j = rd.blanks(j + 1, escaped_tab=True, hold=True)
    return j if j is not None and _quoted_on_the_env_drive(rd, i + 5, j) else None


def _json_end(rd: _Reader, cs: int) -> int | None:
    """Where the JSON string a drive value starting at *cs* sits in ends
    (:meth:`.json_lex.JsonRead.end_at`, read from ``rd.json_from``, which a stream carries): its
    closing quote, past every position (:data:`.json_lex.OPEN`) while a stream piece ends before
    that quote or before the end of its line, or None outside a string JSON's grammar verified,
    where only the end of the line ends a mask."""
    if rd.json_read is None:
        start, state = rd.json_from or (0, None)
        rd.json_read = JsonRead(rd.orig, rd.n, rd.final, start, state)
    return rd.json_read.end_at(cs)


def _string_end(rd: _Reader, cs: int, until: int, jend: int | None) -> int:
    """*until*, or before it the first end of a line from the drive value's start *cs*, or *jend*,
    the end of the JSON string the value sits in (:func:`_json_end`). The line ends are indexed
    once per reader (``rd.line_ends``), so a text of many such values is searched once."""
    stop = until if jend is None else min(until, jend)
    if rd.line_ends is None:
        rd.line_ends = sorted(_found_all(rd.orig, "\n") + _found_all(rd.orig, "\r"))
    k = bisect_left(rd.line_ends, cs)
    return rd.line_ends[k] if k < len(rd.line_ends) and rd.line_ends[k] < stop else max(cs, stop)


def _found_all(text: str, ch: str) -> list[int]:
    """Every index of *ch* in *text*, in order."""
    found: list[int] = []
    k = text.find(ch)
    while k != -1:
        found.append(k)
        k = text.find(ch, k + 1)
    return found


def _rest_of_line(rd: _Reader, cs: int, jend: int | None) -> int:
    """Where the line, or the JSON string (*jend*), the drive value from *cs* sits in ends, as
    :func:`_line_end` ends a mask no later assignment stops, read off the reader's index of line
    ends (:func:`_string_end`): a stream piece that ends before it asks for more."""
    stop = rd.n if jend is None else min(jend, rd.n)
    end = _string_end(rd, cs, stop, None)
    if end < stop or (jend is not None and jend <= rd.n) or rd.final:
        return end
    raise _More


def _line_end(rd: _Reader, cs: int, unread: bool, jend: int | None) -> int:
    """Where the mask of a drive value from *cs* whose close is not read ends at least, in one
    forward scan: at the end of its line or of the JSON string it sits in (*jend*; not at an
    escaped line break, which a PowerShell string runs on past), however far on, never between a
    backslash and the character after it, and never past the next ``$env:`` assignment of a quoted
    value (:func:`_drive_at`), so a line of them costs its length. With *unread* (a value a
    reading does not read to its end, which may hold any assignment), only one unread too stops
    it, read as :func:`_reading_close` reads a later value."""
    lead = _past_ignorable(rd, cs)
    e = cs
    while (jend is None or e < jend) and rd.raw(e) not in _LINE_ENDS:
        if (
            e > lead
            and rd.at(e) == "$"
            and (vs := _drive_at(rd, e)) is not None
            and (not unread or None in _reads(rd, vs, strict=False))
        ):
            return e
        e += 2 if rd.raw(e) == "\\" and rd.raw(e + 1) not in _LINE_ENDS else 1
    return e if jend is None else min(e, jend)


def _reads(rd: _Reader, vs: int, strict: bool = True) -> set[tuple[int, bool] | None]:
    """How far each reading of the drive value opened at *vs* takes it (:func:`_literal_end`),
    *strict* as :func:`_reading_close` says."""
    opener = '\\"' if rd.raw(vs) == "\\" else rd.raw(vs)
    cs = vs + len(opener)
    double = opener[-1] in _DOUBLE_CLOSERS
    ps = _PS_DOUBLE if double else _PS_SINGLE
    if opener == '\\"':
        readings = [(frozenset('"'), _JSON_ESCAPED), (ps, _JSON_DECODED)]
    else:
        readings = [(frozenset(opener), _ESCAPED if opener == '"' else _AS_WRITTEN)]
        if opener in ps:
            readings.append((ps, _AS_WRITTEN))
        if opener == "'":
            readings.append((ps, _JSON_DECODED))
        if rd.cjk:
            readings.append((ps, _FOLDED))
    return {_reading_close(rd, cs, quotes, double, how, strict) for quotes, how in readings}


def _literal_end(rd: _Reader, cs: int, opener: str, jend: int | None) -> tuple[int, bool]:
    """Where the drive value from *cs*, opened by *opener* and no plain literal, ends, and whether
    that is where PowerShell closes it. It is read as PowerShell reads a string
    (:func:`_reading_close`) in each spelling the text may be in: its own quotes as written; the
    opening quote alone, so a curly quote inside it, or a quote after a backslash in double quotes,
    is read as written (a full-width quote is no quote but in the folded reading); JSON-decoded,
    after ``'`` or ``\\"`` (after ``\\"`` a decoded backslash also escapes the character after it);
    and folded, in the CJK pass. When every reading closes it at one quote, not past the end of
    its line or of the JSON string it sits in (*jend*), it ends there, so the text after it stays;
    else, not closed, as far as the furthest reading takes it and at least to the ``$env:``
    assignment that stops it (:func:`_line_end`), or, where its own reading takes no quote for its
    close (:data:`_UNTRUSTED`), to the end of its line or JSON string whatever follows
    (:func:`_rest_of_line`), never past that end (:func:`_string_end`), even where a reading runs
    further."""
    reads = _reads(rd, cs - len(opener))
    if len(reads) == 1 and (read := next(iter(reads))) and read[1]:
        if _string_end(rd, cs, read[0], jend) == read[0]:
            return read[0], True
    if _UNTRUSTED in reads:
        floor = _rest_of_line(rd, cs, jend)
    else:
        floor = _line_end(rd, cs, None in reads, jend)
    return _string_end(rd, cs, max([floor, *(r[0] for r in reads if r)]), jend), False


def _past_ignorable(rd: _Reader, i: int) -> int:
    """Where the run of default-ignorable characters (``U+200B``) at *i* ends."""
    while (ch := rd.raw(i)) and ord(ch) in DEFAULT_IGNORABLE:
        i += 1
    return i


def _drive_value(
    rd: _Reader, vs: int, gate: str, key: str, glued: bool = False
) -> tuple[int, int, str] | None:
    """The quoted value at *vs* set on the ``$env:`` drive. A plain literal and one flat
    subexpression (:func:`_one_subexpression`) are read as any quoted value, and one double-quoted
    whole scoped variable such as ``"$env:OTHER"``, which PowerShell expands, is not read. In
    double quotes no quote after a ``$(`` is taken for the close, as one may sit inside it
    (``"$(Get-Date -Format "yyyy")Suffix"``), so a double-quoted value holding a ``$(`` is that
    one subexpression whole or is masked as one not closed (``"$(Get-Date)Suffix"`` too), to the
    end of its line or JSON string whatever assignment follows (:data:`_UNTRUSTED`); for
    ``secret_literal`` a single-quoted plain literal led by ``$(`` (``'$(Get-Secret)'``, which
    single quotes write as it is) is gated as any other quoted literal
    (:func:`.known_key._literal_value`), not left as a command as the gate leaves one. Neither
    holds for a plain literal holding an earlier mask, which only such a whole one shows (another
    row masked inside it), so redaction stays a fixed point. For ``secret_literal`` any other
    value is masked from after its opening quote to where PowerShell closes it, or, not closed, as
    far as :func:`_literal_end` takes it and never short of where it is read as any quoted value,
    its start in ``rd.past_literal`` so its tag says the text after it is masked too. A stream holds it
    :data:`~.headers._HOLD_MAX` characters, then masks one whose end it has not read to the end of
    its line (``TAIL_LINE``). A placeholder, after any default-ignorable characters, and a value
    shorter than :data:`LITERAL_MIN` that does not close are read as any quoted value. Whichever
    span is chosen ends where :func:`_clamped` ends it, never before main's own reading ends when
    the value is *glued* to its name's ``=``, the one spelling main reads. So a value shows only
    when it is one whole subexpression, one whole reference, or one the gate leaves after any
    label (short, a placeholder)."""
    opener = '\\"' if rd.raw(vs) == "\\" else rd.raw(vs)
    cs = vs + len(opener)
    span = found = _value_after_sep(rd, vs, gate, key)
    jend: int | None = None
    close = _plain_close(rd, cs, opener)
    held = close is not None and _MASK_HEAD in rd.orig[cs:close]
    if close is not None and not held and opener[-1] in _DOUBLE_CLOSERS:
        if "$(" in rd.orig[cs:close]:
            close = None
    if close is not None or _one_subexpression(rd, cs, opener):
        if opener[-1] == '"' and _one_scoped_variable(rd, cs, opener):
            span = None
        elif (
            gate == "secret_literal"
            and close is not None
            and not held
            and rd.orig.startswith("$(", cs)
        ):
            span = _literal_value(rd, cs, close, opener)
    elif gate == "secret_literal" and not any(
        rd.orig.startswith(tag, _past_ignorable(rd, cs)) for tag in PLAN_TAGS
    ):
        jend = _json_end(rd, cs)
        try:
            end, closed = _literal_end(rd, cs, opener, jend)
            tail = ""
        except _More:
            if rd.n - cs < _HOLD_MAX:
                raise
            end, closed, tail = rd.n, False, TAIL_LINE
        if found and found[1] > end:
            end, closed, tail = found[1], False, found[2]
        if end > cs and (closed or end - cs >= LITERAL_MIN):
            span = cs, end, tail
            if not closed:
                rd.past_literal.add(cs)
    return _clamped(rd, cs, span, jend, found[1] if found and glued else cs)


def _clamped(
    rd: _Reader, cs: int, span: tuple[int, int, str] | None, jend: int | None, floor: int
) -> tuple[int, int, str] | None:
    """*span*, the mask of the drive value starting at *cs*, ended at the latest at the end of the
    JSON string the value sits in (:func:`_json_end` unless *jend* says), so a JSON record keeps
    its other members, however few characters that end leaves it, but never before *floor*, where
    main's own reading of a glued value ends: that end only shortens the mask this module runs on
    past it. None when it leaves none. Outside such a string the span stands. A stream piece that
    holds such a string's close before the span's end but not yet the rest of its line, which
    decides whether that close ends the string, asks for more until its hold; a span a stream cuts
    at its hold (one with a tail) holds no such end before the window's, and the stream drops the
    rest of its line."""
    if span is None or span[2]:
        return span
    start, end, _ = span
    if end <= floor:
        return span
    if jend is None and any(rd.orig.find(ch, start, end) != -1 for ch in '"\\'):
        jend = _json_end(rd, cs)
    if jend == OPEN and rd.n - cs < _HOLD_MAX and rd.json_read is not None:
        close = rd.json_read.close_of(cs)
        if close is not None and close < end:
            raise _More
    if jend is None or end <= jend:
        return span
    end = max(jend, floor)
    return (start, end, "") if end > start else None
