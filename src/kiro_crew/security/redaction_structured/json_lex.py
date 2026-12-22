"""Where a JSON string ends, read forward by JSON's own grammar (RFC 8259), with the values
``NaN``, ``Infinity`` and ``-Infinity`` Python's ``json`` writes for a float that is not finite.

A text is prose until a line whose first character no blank is ``{`` or ``[``; from there it
is read as one JSON value until that value closes, and from the first character the grammar
refuses it is prose again until the next such line. Once that value closes, only blanks may
follow it on its line. The decoded content of each string that read takes is read the same
way one level down, its start and each decoded line break a line's start. A string is verified
once the grammar has read the whole value it sits in, to its close and the end of that line,
and, one level down, the string around it is verified too: a refusal anywhere in a value takes
back every string the value holds. The end of the text, and one level down the end of the
string around it, ends a value still open there as a refusal does. :meth:`JsonRead.end_at` gives the closing quote of the
innermost verified string a position sits in. Nothing else is read: JSON after a log prefix
on its line is prose.

A stream carries the read's state over the text it has sent (:func:`json_after`), so each
piece is read from the state the whole text is in at its start, however far back the record
began; the read costs one pass over the text.
"""

from __future__ import annotations

import sys
from bisect import bisect_left, bisect_right

# Where a level is: prose at a line's start, prose until the next line break, in a value, or
# past the value that closed on this line, where only blanks may follow it.
_LINE, _WAIT, _JSON, _AFTER = range(4)
# What a value expects next: a name or ``}``, a name, a ``:``, a value or ``]``, a value, or a
# ``,`` or the close of the innermost container.
_NAME_OR_CLOSE, _NAME, _COLON, _VALUE_OR_CLOSE, _VALUE, _NEXT = range(6)
_BREAKS = "\r\n"
_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_HEX = frozenset("0123456789abcdefABCDEF")
_LITERALS = {"t": "rue", "f": "alse", "n": "ull", "N": "aN", "I": "nfinity"}
#: What :meth:`JsonRead.end_at` gives for a string a piece ends in before its close or before
#: the end of its line, more text to follow: past every position the piece holds.
OPEN = sys.maxsize
#: The open containers, innermost first: ``(bracket, the ones around it)``, None when there are
#: none, so pushing, popping and copying cost the same at any depth.
_Stack = tuple[str, "_Stack"] | None
#: The most containers a level holds open; a bracket past them is refused, so the line is prose
#: and a drive mask in it runs to the end of its line, and a stream's carried state stays small.
_DEPTH_MAX = 512


def _number(state: str, ch: str) -> str | None:
    """A JSON number's state after *ch*: ``-``, ``0``, an integer ``i``, ``.``, a fraction ``f``,
    ``e``, an exponent's sign ``s`` or its digits ``x``; ``""`` where the number ends before
    *ch*, None where the grammar refuses it."""
    digit = "0" <= ch <= "9"
    if state in "-.s":
        return None if not digit else {"-": "0" if ch == "0" else "i", ".": "f", "s": "x"}[state]
    if state == "e":
        return "x" if digit else "s" if ch in "+-" else None
    if digit and state != "0":
        return state
    if ch == "." and state in "0i":
        return "."
    return "e" if ch in "eE" and state in "0if" else ""


class JsonState:
    """One level of the read: JSON's grammar over characters, each at a position in the text,
    with where each of its strings opens and closes (*opens*, *closes*; None while a stream
    carries the state, which keeps no positions), the first of them not yet verified, all in the
    value being read (*pending*), and the level a string's content is read on (*inner*)."""

    __slots__ = (
        "mode",
        "stack",
        "depth",
        "expect",
        "num",
        "lit",
        "esc",
        "esc_at",
        "name",
        "inner",
        "opens",
        "closes",
        "pending",
    )

    def __init__(self, inner: JsonState | None = None) -> None:
        self.mode = _LINE
        self.stack: _Stack = None
        self.depth = 0
        self.expect = _VALUE
        self.num = ""
        self.lit = ""
        # None outside a string; "" in one; "\\" after its backslash; "u" and the hex digits so far.
        self.esc: str | None = None
        self.esc_at = 0
        self.name = False
        self.inner = inner
        self.opens: list[int] | None = None
        self.closes: list[int | None] | None = None
        self.pending = 0

    def copy(self) -> JsonState:
        new = JsonState(None if self.inner is None else self.inner.copy())
        for slot in ("mode", "stack", "depth", "expect", "num", "lit", "esc", "esc_at", "name"):
            setattr(new, slot, getattr(self, slot))
        return new

    def restart(self) -> None:
        """A line's start: the start or the end of the string whose content this level reads."""
        self.drop()
        self.mode, self.stack, self.depth, self.num, self.lit = _LINE, None, 0, "", ""
        self._settle()

    def end_text(self) -> None:
        """The text this level reads ends here: a value still open is refused, and one that
        closed is accepted."""
        if self.esc is not None or self.mode == _JSON:
            self._refuse("\n")
        else:
            self._settle()

    def _settle(self) -> None:
        """The value read is accepted to the end of the line it closed on: its strings are
        verified."""
        if self.opens is not None:
            self.pending = len(self.opens)

    def drop(self) -> None:
        """Leave the string being read unverified (the string around this level ended)."""
        if self.esc is not None and self.opens is not None and self.closes is not None:
            if self.closes and self.closes[-1] is None:
                self.opens.pop()
                self.closes.pop()
        if self.esc is not None and self.inner is not None:
            self.inner.restart()
        self.esc = None

    def feed(self, ch: str, at: int) -> None:
        if (esc := self.esc) is not None:
            self._string(esc, ch, at)
        elif self.mode == _JSON:
            self._token(ch, at)
        elif ch in _BREAKS:
            self.mode = _LINE
            self._settle()
        elif ch in " \t" or self.mode == _WAIT:
            return
        elif self.mode == _AFTER:
            self._refuse(ch)
        elif ch in "{[":
            self.mode, self.stack, self.depth = _JSON, (ch, None), 1
            self.expect = _NAME_OR_CLOSE if ch == "{" else _VALUE_OR_CLOSE
        else:
            self.mode = _WAIT

    def _refuse(self, ch: str) -> None:
        """The grammar refuses *ch*: the line is prose, and no string the value holds is
        verified."""
        if self.opens is not None and self.pending < len(self.opens):
            self.take_back(self.opens[self.pending])
        self.drop()
        self.stack, self.depth, self.num, self.lit = None, 0, "", ""
        self.mode = _LINE if ch in _BREAKS else _WAIT

    def take_back(self, at: int) -> None:
        """Leave every string from *at* on unverified, and the ones a level down they hold."""
        assert self.opens is not None and self.closes is not None
        k = bisect_left(self.opens, at)
        if self.inner is not None and self.inner.opens is not None and k < len(self.opens):
            self.inner.take_back(self.opens[k])
        del self.opens[k:], self.closes[k:]
        self.pending = min(self.pending, k)

    def _done(self) -> None:
        """A value ended: the next member or element, or only blanks once the outermost closed."""
        if self.stack:
            self.expect = _NEXT
        else:
            self.mode = _AFTER

    def _string(self, esc: str, ch: str, at: int) -> None:
        if esc == "":
            if ch == '"':
                self.esc = None
                if self.closes is not None:
                    self.closes[-1] = at
                if self.inner is not None:
                    self.inner.end_text()
                    self.inner.restart()
                if self.name:
                    self.expect = _COLON
                else:
                    self._done()
            elif ch == "\\":
                self.esc, self.esc_at = "\\", at
            elif ch < " ":
                self._refuse(ch)
            elif self.inner is not None:
                self.inner.feed(ch, at)
        elif esc == "\\":
            if ch == "u":
                self.esc = "u"
            elif ch in _ESCAPES:
                self.esc = ""
                if self.inner is not None:
                    self.inner.feed(_ESCAPES[ch], self.esc_at)
            else:
                self._refuse(ch)
        elif ch not in _HEX:
            self._refuse(ch)
        elif len(esc) < 4:
            self.esc = esc + ch
        else:
            self.esc = ""
            if self.inner is not None:
                self.inner.feed(chr(int(esc[1:] + ch, 16)), self.esc_at)

    def _token(self, ch: str, at: int) -> None:
        if self.lit:
            if ch != self.lit[0]:
                self._refuse(ch)
            else:
                self.lit = self.lit[1:]
                if not self.lit:
                    self._done()
            return
        if self.num == "-" and ch == "I":
            self.num, self.lit = "", _LITERALS[ch]
            return
        if self.num:
            num = _number(self.num, ch)
            if num is None:
                self._refuse(ch)
                return
            self.num = num
            if num:
                return
            self._done()
        if ch in " \t\r\n":
            return
        assert self.stack is not None
        expect, close = self.expect, "}" if self.stack[0] == "{" else "]"
        if ch == close and expect in (_NEXT, _NAME_OR_CLOSE, _VALUE_OR_CLOSE):
            self.stack, self.depth = self.stack[1], self.depth - 1
            self._done()
        elif expect == _NEXT:
            if ch != ",":
                self._refuse(ch)
            else:
                self.expect = _NAME if close == "}" else _VALUE
        elif expect == _COLON:
            if ch != ":":
                self._refuse(ch)
            else:
                self.expect = _VALUE
        elif ch == '"':
            self.esc, self.name = "", expect in (_NAME_OR_CLOSE, _NAME)
            if self.opens is not None and self.closes is not None:
                self.opens.append(at)
                self.closes.append(None)
            if self.inner is not None:
                self.inner.restart()
        elif expect in (_NAME_OR_CLOSE, _NAME):
            self._refuse(ch)
        elif ch in "{[" and self.depth < _DEPTH_MAX:
            self.stack, self.depth = (ch, self.stack), self.depth + 1
            self.expect = _NAME_OR_CLOSE if ch == "{" else _VALUE_OR_CLOSE
        elif ch == "-" or "0" <= ch <= "9":
            self.num = "i" if "1" <= ch <= "9" else ch
        elif ch in _LITERALS:
            self.lit = _LITERALS[ch]
        else:
            self._refuse(ch)


class JsonRead:
    """The read of *text*'s first *n* characters from *start*, where the text before it left
    *state* (:func:`json_after`; None: a line's start); *final* when no text follows."""

    def __init__(self, text: str, n: int, final: bool, start: int, state: JsonState | None) -> None:
        self.text, self.n, self.final, self.start, self.pos = text, n, final, start, start
        self.top = JsonState(JsonState()) if state is None else state.copy()
        for level in (self.top, self.top.inner):
            assert level is not None
            # A string the text before *start* opened, and an escape it began there, are read on
            # from there: the state keeps no position, and its *esc_at* counted in the text the
            # state was read from.
            level.opens = [start - 1] if level.esc is not None else []
            level.closes = [None] if level.esc is not None else []
            level.esc_at = start - 1
        self._breaks = [-1, -1]

    def end_at(self, cs: int) -> int | None:
        """The closing quote of the innermost verified string the text from *cs* on sits in (one
        open before *cs* and not closed before it), as the text writes it (``"``; one level down
        where its escape starts, the ``\\`` of ``\\"``); :data:`OPEN` while a piece more text
        follows ends before that string is verified or taken back; None where *cs* sits in no
        verified string or comes before *start*."""
        if cs < self.start:
            return None
        self._read(cs)
        for level in (self.top.inner, self.top):
            assert level is not None and level.opens is not None and level.closes is not None
            i = bisect_left(level.opens, cs) - 1
            if i < 0 or ((end := level.closes[i]) is not None and end < cs):
                continue
            opened = level.opens[i]
            while (
                self._holds(level, i, opened) and not self._verified(level, i) and self.pos < self.n
            ):
                self._read(self.pos + 4096)
            if not self._holds(level, i, opened):
                continue
            if not self._verified(level, i):
                if not self.final:
                    return OPEN
                continue
            return level.closes[i]
        return None

    def close_of(self, cs: int) -> int | None:
        """The closing quote of the innermost string the text from *cs* on sits in, verified or
        not yet, as :meth:`end_at` gives it; None where the text read holds no such close."""
        if cs < self.start:
            return None
        self._read(cs)
        for level in (self.top.inner, self.top):
            assert level is not None and level.opens is not None and level.closes is not None
            i = bisect_left(level.opens, cs) - 1
            if i < 0:
                continue
            opened = level.opens[i]
            while self._holds(level, i, opened) and level.closes[i] is None and self.pos < self.n:
                self._read(self.pos + 4096)
            if self._holds(level, i, opened) and (end := level.closes[i]) is not None and end >= cs:
                return end
        return None

    def _verified(self, level: JsonState, i: int) -> bool:
        """Whether *level*'s string *i* is verified: the value it sits in read whole, and one
        level down the string around it verified too."""
        if i >= level.pending:
            return False
        if level is self.top:
            return True
        assert level.opens is not None and self.top.opens is not None
        k = bisect_right(self.top.opens, level.opens[i]) - 1
        return 0 <= k < self.top.pending

    @staticmethod
    def _holds(level: JsonState, i: int, opened: int) -> bool:
        """Whether *level*'s string *i*, opened at *opened*, is still one the read holds."""
        assert level.opens is not None
        return i < len(level.opens) and level.opens[i] == opened

    def _break(self, pos: int) -> int:
        """Where the next line break at or after *pos* is, or *n*."""
        for k, ch in enumerate(_BREAKS):
            if self._breaks[k] < pos:
                found = self.text.find(ch, pos, self.n)
                self._breaks[k] = self.n if found < 0 else found
        return min(self._breaks)

    def _read(self, upto: int) -> None:
        text, top, pos, upto = self.text, self.top, self.pos, min(upto, self.n)
        inner = top.inner
        assert inner is not None
        while pos < upto:
            if top.esc is None and top.mode == _WAIT:
                pos = self._break(pos)
                if pos >= upto:
                    break
            if top.esc == "" and (inner.esc == "" or (inner.esc is None and inner.mode == _WAIT)):
                # A string's plain characters, which change no state on either level.
                while pos < upto and (ch := text[pos]) != '"' and ch != "\\" and ch >= " ":
                    pos += 1
                if pos >= upto:
                    break
            top.feed(text[pos], pos)
            pos += 1
        if self.final and pos >= self.n > self.pos:
            top.end_text()
        self.pos = max(pos, self.pos)


def json_after(state: JsonState | None, raw: str) -> JsonState:
    """The read's state once *raw* is read after *state* (None: a line's start)."""
    read = JsonRead(raw, len(raw), False, 0, state)
    read._read(len(raw))
    top = read.top
    for level in (top, top.inner):
        assert level is not None
        level.opens = level.closes = None
    return top


def mid_line() -> JsonState:
    """The state of a read that starts in a line whose start it has not read: prose up to the
    line's end, where nothing before it can have opened a string."""
    state = JsonState(JsonState())
    state.mode = _WAIT
    return state
