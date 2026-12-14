"""Lexer: source text to tokens. Statements end at a newline or ";"; inside (), [] newlines are skipped by the
parser. Comments start with "#"."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .source import SyntaxErr

TOKEN = re.compile(
    r"""
    (?P<ws>[ \t\r]+) | (?P<comment>\#[^\n]*) | (?P<nl>\n) |
    (?P<radix>0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+) |
    (?P<float>\d[\d_]*\.\d[\d_]*(?:[eE][-+]?\d+)?|\d[\d_]*[eE][-+]?\d+) | (?P<int>\d[\d_]*) |
    (?P<bytes>b"(?:[^"\\\n]|\\.)*") |
    (?P<str>"(?:[^"\\\n]|\\.)*") |
    (?P<name>[A-Za-z_][A-Za-z_0-9]*) |
    (?P<op>>>>=|<<=|>>=|>>>|->|=>|\.\.|==|!=|<=|>=|&&|\|\||<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|[-+*/%<>=!(){}\[\],.:;@?&|^~])
""",
    re.VERBOSE,
)
KEYWORDS = {
    "fn",
    "struct",
    "enum",
    "impl",
    "trait",
    "match",
    "import",
    "pub",
    "as",
    "extern",
    "let",
    "var",
    "if",
    "else",
    "while",
    "for",
    "in",
    "return",
    "break",
    "continue",
    "true",
    "false",
}
ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", '"': '"', "\\": "\\"}
HEX = "0123456789abcdefABCDEF"


def unicode_escape(body: str, i: int, line: int, col: int) -> tuple:
    """Read the escape \\u{...} at body[i]: one to six hex digits naming a Unicode scalar value. Returns the character
    and the index after the closing brace."""
    end = body.find("}", i)
    digits = body[i + 3 : end] if body.startswith("\\u{", i) and end > 0 else ""
    if not digits or len(digits) > 6 or any(c not in "0123456789abcdefABCDEF" for c in digits):
        raise SyntaxErr("\\u needs one to six hex digits in braces, as in \\u{e9}", line, col + i)
    n = int(digits, 16)
    if n > 0x10FFFF or 0xD800 <= n <= 0xDFFF:
        raise SyntaxErr(f"\\u{{{digits}}} is not a Unicode character", line, col + i)
    return chr(n), end + 1


def bytes_literal(body: str, line: int, col: int) -> bytes:
    """The value of b"...": ASCII as written, other characters as UTF-8, the escapes of strings, and \\xNN for any
    byte. \\u{...} is not allowed: a byte string has no characters, so \\xNN is the one way to write a byte."""
    out, i = bytearray(), 0
    while i < len(body):
        c = body[i]
        if c != "\\":
            out += c.encode("utf-8")
            i += 1
            continue
        e = body[i + 1]
        if e == "x":
            digits = body[i + 2 : i + 4]
            if len(digits) != 2 or any(d not in HEX for d in digits):
                raise SyntaxErr("\\x needs two hex digits, as in \\x0a", line, col + i)
            out.append(int(digits, 16))
            i += 4
        elif e in ESCAPES:
            out += ESCAPES[e].encode()
            i += 2
        else:
            raise SyntaxErr(f"unknown escape \\{e} in a byte string", line, col + i)
    return bytes(out)


def int_literal(text: str, line: int, col: int) -> int:
    """The value of 123, 1_000, 0xff, 0b1010 or 0o17. `_` may stand between digits. A decimal literal is a value; a
    hex, binary or octal literal is a bit pattern, so it may use all 64 bits: 0xffff_ffff_ffff_ffff is -1, the int
    whose 64 bits are all set (as in Java and Kotlin)."""
    digits = text[2:] if text[:2].lower() in ("0x", "0b", "0o") else text
    if not digits.strip("_") or digits.startswith("_") or digits.endswith("_") or "__" in digits:
        raise SyntaxErr(f"misplaced _ in {text}: put it only between digits", line, col)
    if digits is text:
        return int(text.replace("_", ""))
    n = int(digits.replace("_", ""), {"x": 16, "b": 2, "o": 8}[text[1].lower()])
    if n >= 1 << 64:
        raise SyntaxErr(f"{text} does not fit in 64 bits", line, col)
    return n - (1 << 64) if n >= 1 << 63 else n


@dataclass
class Tok:
    kind: str
    text: str
    line: int
    col: int
    value: object = None


def string_value(text: str, line: int, col: int) -> str:
    """The value of a string literal token, quotes included in `text`."""
    body, s, i = text[1:-1], [], 0
    while i < len(body):
        if body[i] == "\\" and body[i + 1] == "u":
            ch, i = unicode_escape(body, i, line, col)
            s.append(ch)
        elif body[i] == "\\":
            if body[i + 1] not in ESCAPES:
                raise SyntaxErr(f"unknown escape \\{body[i + 1]}", line, col + i)
            s.append(ESCAPES[body[i + 1]])
            i += 2
        else:
            s.append(body[i])
            i += 1
    return "".join(s)


TAG = re.compile(r"[A-Za-z][A-Za-z0-9_.\-]*")
ATTR = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*(?::[A-Za-z_][A-Za-z0-9_\-]*)?")
CONTROL = re.compile(r"(if|for)(?![A-Za-z0-9_])")


def lex(src: str, base: int = 0) -> list[Tok]:
    """Tokens of `src`. The body of `view { ... }` is markup and gives the tokens tag_open, tag_close, attr, text and
    mk ('>' and '/>'), with ordinary tokens for the code inside {...} and for the heads of `if` and `for`."""
    return Lexer(src, base).run()


class Lexer:
    def __init__(self, src: str, base: int):
        self.src, self.pos, self.line, self.start, self.out = src, 0, base + 1, 0, []

    def col(self, pos: int | None = None) -> int:
        return (self.pos if pos is None else pos) - self.start + 1

    def error(self, msg: str, pos: int | None = None):
        raise SyntaxErr(msg, self.line, self.col(pos))

    def emit(self, kind: str, text: str, value=None, width: int | None = None) -> Tok:
        t = Tok(kind, text, self.line, self.col(), value)
        self.out.append(t)
        self.pos += len(text) if width is None else width
        return t

    def run(self) -> list[Tok]:
        self.code(stop=False)
        self.out.append(Tok("eof", "", self.line, self.col()))
        return self.out

    def token(self, newlines: bool = True) -> Tok | None:
        """Lex one code token at pos and append it; None for spaces, comments and (without `newlines`) newlines."""
        src, pos = self.src, self.pos
        m = TOKEN.match(src, pos)
        if not m:
            self.error(f"unexpected character {src[pos]!r}")
        kind, text, col = m.lastgroup, m.group(), self.col()
        self.pos = m.end()
        if kind in ("ws", "comment"):
            return None
        if kind == "nl":
            t = Tok("nl", "\n", self.line, col)
            self.line, self.start = self.line + 1, self.pos
            if not newlines:
                return None
            self.out.append(t)
            return t
        value = None
        if kind == "name" and text in KEYWORDS:
            kind = "kw"
        elif kind in ("int", "radix"):
            value = int_literal(text, self.line, col)
            kind = "int"
        elif kind == "float":
            if "__" in text or "_." in text or "._" in text or text.endswith("_"):
                raise SyntaxErr(f"misplaced _ in {text}: put it only between digits", self.line, col)
            value = float(text.replace("_", ""))
        elif kind == "str":
            value = string_value(text, self.line, col)
        elif kind == "bytes":
            value = bytes_literal(text[2:-1], self.line, col + 2)
        t = Tok(kind, text, self.line, col, value)
        self.out.append(t)
        return t

    def code(self, stop: bool, newlines: bool = True):
        """Code tokens to the end of the source or, with `stop`, through the '}' that closes a brace opened before
        the call. `view {` at the start of a statement opens markup."""
        depth, opened = 0, self.line
        while self.pos < len(self.src):
            t = self.token(newlines)
            if t is None or t.kind != "op":
                continue
            if t.text == "{":
                o = self.out
                if len(o) >= 2 and o[-2].kind == "name" and o[-2].text == "view":
                    if len(o) == 2 or o[-3].kind == "nl" or (o[-3].kind == "op" and o[-3].text in "{;}"):
                        self.markup()
                        continue
                depth += 1
            elif t.text == "}":
                if depth == 0 and stop:
                    return
                depth -= 1
        if stop:
            raise SyntaxErr("missing '}'", opened, 0)

    def space(self):
        """Skip spaces and newlines, counting lines."""
        src = self.src
        while self.pos < len(src) and src[self.pos] in " \t\r\n":
            if src[self.pos] == "\n":
                self.line, self.start = self.line + 1, self.pos + 1
            self.pos += 1

    def markup(self):
        """Markup children up to and through the '}' that closes the block; the '{' is already lexed."""
        src, block = self.src, self.pos
        opened = self.line
        while True:
            j = self.pos
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
            if j >= len(src):
                raise SyntaxErr("missing '}' at the end of this markup", opened, 0)
            line_start = src[max(src.rfind("\n", 0, j) + 1, block) : j].strip() == ""
            if src[j] in "<{}" or (line_start and CONTROL.match(src, j)):
                text = src[self.pos : j]
                if text and "\n" not in text and self.pos != block and src[j] != "}":
                    self.emit("text", text, text)  # one space between two parts on a line, as in {a} {b}
                self.space()
            c = src[self.pos]
            if c == "}":
                self.emit("op", "}")
                return
            if c == "<":
                self.element()
            elif c == "{":
                self.emit("op", "{")
                self.code(stop=True)
            elif line_start and CONTROL.match(src, self.pos):
                self.control()
            else:
                self.text()

    def text(self):
        """Text up to the next '<', '{' or '}'. As in JSX: lines are trimmed, lines left empty are dropped and the rest
        are joined with one space; spaces inside a line stay."""
        src, i = self.src, self.pos
        while i < len(src) and src[i] not in "<{}":
            i += 1
        raw = src[self.pos : i]
        lines = raw.split("\n")
        if len(lines) > 1:
            lines = [lines[0].rstrip()] + [ln.strip() for ln in lines[1:-1]] + [lines[-1].lstrip()]
            lines = [ln for ln in lines if ln]
        value = " ".join(lines)
        if value:
            self.out.append(Tok("text", raw, self.line, self.col(), value))
        for k in range(self.pos, i):
            if src[k] == "\n":
                self.line, self.start = self.line + 1, k + 1
        self.pos = i

    def element(self):
        src = self.src
        if src.startswith("</", self.pos):
            m = TAG.match(src, self.pos + 2)
            if not m:
                self.error("expected a tag name after '</'")
            t = self.emit("tag_close", m.group(), m.group(), width=m.end() - self.pos)
            self.space()
            if not src.startswith(">", self.pos):
                raise SyntaxErr(f"expected '>' to close </{t.value}", t.line, t.col)
            self.pos += 1
            return
        m = TAG.match(src, self.pos + 1)
        if not m:
            self.error("expected a tag name after '<' (write {\"<\"} for the character)")
        self.emit("tag_open", m.group(), m.group(), width=m.end() - self.pos)
        while True:
            self.space()
            if src.startswith("/>", self.pos):
                self.emit("mk", "/>")
                return
            if src.startswith(">", self.pos):
                self.emit("mk", ">")
                return
            m = ATTR.match(src, self.pos)
            if not m:
                end = src[self.pos] if self.pos < len(src) else "the end of the file"
                self.error(f"expected an attribute, '>' or '/>', found {end!r}")
            self.emit("attr", m.group(), m.group())
            self.space()
            if not src.startswith("=", self.pos):
                continue
            self.emit("op", "=")
            self.space()
            if src.startswith("{", self.pos):
                self.emit("op", "{")
                self.code(stop=True)
            elif src.startswith('"', self.pos):
                t = self.token()
                if t is None or t.kind != "str":
                    self.error("expected a string or {expression} after '='")
            else:
                self.error("expected a string or {expression} after '='")

    def control(self):
        """`if cond {`, `for x in xs {` or `else` in markup: the head is code, the block is markup."""
        while True:
            kw = self.token()  # if or for
            while True:
                t = self.token(newlines=False)
                if t is not None and t.kind == "op" and t.text == "{":
                    break
                if self.pos >= len(self.src):
                    self.error("expected '{' after the condition")
            self.markup()
            if kw.text == "for":
                return
            j, src = self.pos, self.src
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
            if not (src.startswith("else", j) and (j + 4 == len(src) or not src[j + 4].isalnum())):
                return
            self.space()
            self.emit("kw", "else")
            self.space()
            if CONTROL.match(src, self.pos) and src.startswith("if", self.pos):
                continue
            if not src.startswith("{", self.pos):
                self.error("expected '{' or 'if' after else")
            self.emit("op", "{")
            self.markup()
            return
