"""The part of TOML that neuralese.toml and neuralese.lock use: comments, [tables], [[arrays of tables]], and keys
whose values are strings, integers, booleans, arrays of those, or inline tables of them. Python 3.10 has no tomllib,
so the compiler reads this itself; anything outside the subset is an error naming the line."""

from __future__ import annotations

import re

from .errors import PackageError

_KEY = re.compile(r"[A-Za-z0-9_-]+")


class _Reader:
    def __init__(self, text: str, name: str):
        self.s, self.i, self.name, self.line = text, 0, name, 1

    def fail(self, msg: str):
        raise PackageError(f"{self.name}, line {self.line}: {msg}")

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def blank(self, newlines: bool = False):
        while self.i < len(self.s):
            c = self.s[self.i]
            if c in " \t" or (newlines and c in "\r\n"):
                if c == "\n":
                    self.line += 1
                self.i += 1
            elif c == "#":
                while self.i < len(self.s) and self.s[self.i] != "\n":
                    self.i += 1
            else:
                return

    def key(self) -> str:
        if self.peek() == '"':
            return self.string()
        m = _KEY.match(self.s, self.i)
        if not m:
            self.fail("expected a key")
        self.i = m.end()
        return m.group()

    def dotted(self) -> list:
        parts = [self.key()]
        self.blank()
        while self.peek() == ".":
            self.i += 1
            self.blank()
            parts.append(self.key())
            self.blank()
        return parts

    def string(self) -> str:
        self.i += 1
        out = []
        while True:
            c = self.peek()
            if c in ("", "\n"):
                self.fail("a string is not closed on its line")
            self.i += 1
            if c == '"':
                return "".join(out)
            if c == "\\":
                e = self.peek()
                self.i += 1
                simple = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}
                if e in simple:
                    out.append(simple[e])
                elif e == "u":
                    h = self.s[self.i : self.i + 4]
                    if not re.fullmatch(r"[0-9A-Fa-f]{4}", h):
                        self.fail("expected four hex digits after \\u")
                    out.append(chr(int(h, 16)))
                    self.i += 4
                else:
                    self.fail(f"unknown escape \\{e}")
            else:
                out.append(c)

    def value(self):
        c = self.peek()
        if c == '"':
            return self.string()
        if c == "[":
            self.i += 1
            items = []
            while True:
                self.blank(True)
                if self.peek() == "]":
                    self.i += 1
                    return items
                items.append(self.value())
                self.blank(True)
                if self.peek() == ",":
                    self.i += 1
                elif self.peek() != "]":
                    self.fail("expected , or ] in an array")
        if c == "{":
            self.i += 1
            table: dict = {}
            self.blank()
            if self.peek() == "}":
                self.i += 1
                return table
            while True:
                self.blank()
                path = self.dotted()
                if self.peek() != "=":
                    self.fail("expected = after a key")
                self.i += 1
                self.blank()
                self.put(table, path, self.value())
                self.blank()
                if self.peek() == ",":
                    self.i += 1
                elif self.peek() == "}":
                    self.i += 1
                    return table
                else:
                    self.fail("expected , or } in an inline table")
        m = re.compile(r"true|false|[+-]?[0-9][0-9_]*").match(self.s, self.i)
        if m:
            self.i = m.end()
            t = m.group()
            return t == "true" if t in ("true", "false") else int(t.replace("_", ""))
        self.fail("expected a string, number, true, false, array or inline table")

    def put(self, table: dict, path: list, v):
        for k in path[:-1]:
            table = table.setdefault(k, {})
            if not isinstance(table, dict):
                self.fail(f"{k} is already a value, not a table")
        if path[-1] in table:
            self.fail(f"{'.'.join(path)} is set twice")
        table[path[-1]] = v


def loads(text: str, name: str = "<toml>") -> dict:
    r = _Reader(text, name)
    root: dict = {}
    cur = root
    headers: set = set()
    while True:
        r.blank(True)
        if r.i >= len(r.s):
            return root
        if r.s.startswith("[[", r.i):
            r.i += 2
            r.blank()
            path = r.dotted()
            if not r.s.startswith("]]", r.i):
                r.fail("expected ]] after the table name")
            r.i += 2
            parent = root
            for k in path[:-1]:
                parent = parent.setdefault(k, {})
            arr = parent.setdefault(path[-1], [])
            if not isinstance(arr, list):
                r.fail(f"{'.'.join(path)} is already a table")
            cur = {}
            arr.append(cur)
        elif r.peek() == "[":
            r.i += 1
            r.blank()
            path = r.dotted()
            if r.peek() != "]":
                r.fail("expected ] after the table name")
            r.i += 1
            if tuple(path) in headers:
                r.fail(f"[{'.'.join(path)}] appears twice")
            headers.add(tuple(path))
            cur = root
            for k in path:
                cur = cur.setdefault(k, {})
                if not isinstance(cur, dict):
                    r.fail(f"{k} is already a value, not a table")
        else:
            path = r.dotted()
            if r.peek() != "=":
                r.fail("expected = after a key")
            r.i += 1
            r.blank()
            r.put(cur, path, r.value())
        r.blank()
        if r.peek() not in ("", "\n", "\r"):
            r.fail("expected the end of the line")


def quote(s: str) -> str:
    out = ['"']
    for c in s:
        if c in '"\\':
            out.append("\\" + c)
        elif c == "\n":
            out.append("\\n")
        elif ord(c) < 32:
            out.append(f"\\u{ord(c):04x}")
        else:
            out.append(c)
    out.append('"')
    return "".join(out)


def value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return quote(v)
    if isinstance(v, list):
        return "[" + ", ".join(value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {value(x)}" for k, x in v.items()) + " }"
    raise TypeError(v)
