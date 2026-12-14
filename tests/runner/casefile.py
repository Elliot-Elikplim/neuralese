"""Writing case files (tests/cases/**/*.nlt) from Python: the escapes the format needs (tests/runner/README.md).
Used by the move from pytest (convert.py) and by tests/selfhost/test_cases_samec.py --refresh."""


def escape(text: str) -> list[str]:
    """The lines of a section for text, and whether the last newline must be dropped."""
    lines = text.split("\n")
    nonl = lines[-1] != ""
    if not nonl:
        lines.pop()
    out = []
    for ln in lines:
        if ln.startswith(("\\", "=== ", "--- ")) or ln in ("===", "---"):
            ln = "\\" + ln
        out.append(ln)
    return out, nonl


def hidden(text: str) -> bool:
    """Characters git (eol=lf) or an editor would change or hide: carriage returns and other control characters."""
    return any((ord(ch) < 32 and ch not in "\n\t") or ord(ch) == 127 for ch in text)


def escape_chars(text: str) -> str:
    out = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\0":
            out.append("\\0")
        elif (ord(ch) < 32 and ch not in "\n\t") or ord(ch) == 127:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def section(name: str, text: str) -> list[str]:
    flag = ""
    if hidden(text):
        text, flag = escape_chars(text), " escaped"
    lines, nonl = escape(text)
    return [f"--- {name}{' nonl' if nonl else ''}{flag}", *lines]
