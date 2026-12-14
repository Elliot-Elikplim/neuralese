"""Web code generator: a program with components, written as JavaScript that renders with React
(docs/decisions/0006-front-end-programs.md, stage 2).

Everything that is not a component is written exactly as codegen_js.py writes it. Each component becomes a React
function component:

  - its state lives in one object per mounted component (`$s`), kept by a hook, so a function or closure that
    changes state changes it in place, as the language says, and lists and structs keep their value semantics;
  - every function, handler and closure made inside a component is wrapped (`$c.w`) so that, when it returns, the
    component renders again; React batches the renders that one event causes;
  - props are read from React's props, with their defaults; `children` is React's children;
  - a `let` is a function worked out each time it is read, so a handler sees the value for the state it has just
    changed;
  - `on mount` and `on unmount` are an effect with no dependencies, and `on change(name)` compares the value's text
    after each render with the text after the one before.

Text in a Neuralese str is UTF-8 bytes (see runtime/nls_core.js); it is turned into a JavaScript string where it
reaches the page (`nls_text`), and the value of a field comes back as UTF-8 bytes (`nls_utf8`).
"""

from __future__ import annotations

import os

from .codegen import cid
from .codegen_js import JsGen, Unsupported, js_str
from .syntax import Component, Element, Embed, Func, Lambda, Lit, MFor, MIf, Name, Text
from .typecheck import Checker, is_struct

WEB_JS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime", "nls_web.js")

# attribute names as React wants them; others keep their HTML name, and a-b becomes aB outside data- and aria-
REACT_ATTRS = {
    "class": "className",
    "for": "htmlFor",
    "tabindex": "tabIndex",
    "readonly": "readOnly",
    "maxlength": "maxLength",
    "minlength": "minLength",
    "colspan": "colSpan",
    "rowspan": "rowSpan",
    "autocomplete": "autoComplete",
    "autofocus": "autoFocus",
    "contenteditable": "contentEditable",
    "crossorigin": "crossOrigin",
    "enterkeyhint": "enterKeyHint",
    "inputmode": "inputMode",
    "srcset": "srcSet",
    "datetime": "dateTime",
    "novalidate": "noValidate",
    "spellcheck": "spellCheck",
    "accesskey": "accessKey",
    "viewbox": "viewBox",
    "formaction": "formAction",
    "allowfullscreen": "allowFullScreen",
    "referrerpolicy": "referrerPolicy",
    "playsinline": "playsInline",
    "usemap": "useMap",
    "enctype": "encType",
    "hreflang": "hrefLang",
    "fetchpriority": "fetchPriority",
    "popovertarget": "popoverTarget",
}
# on:name -> React's event prop; on:input is React's onChange (it fires on every change, like the DOM's input event)
REACT_EVENTS = {"input": "onChange", "dblclick": "onDoubleClick", "contextmenu": "onContextMenu"}


def react_attr(name: str) -> str:
    if name in REACT_ATTRS:
        return REACT_ATTRS[name]
    if name.startswith(("data-", "aria-")) or "-" not in name:
        return name
    head, *rest = name.split("-")
    return head + "".join(p[:1].upper() + p[1:] for p in rest)


def react_event(name: str) -> str:
    if name in REACT_EVENTS:
        return REACT_EVENTS[name]
    for part in ("enter", "leave", "down", "up", "move", "start", "end", "over", "menu", "click"):
        if name.endswith(part) and name != part:
            name = name[: -len(part)] + part.capitalize()
            break
    return "on" + name[:1].upper() + name[1:]


def comp_id(name: str) -> str:
    return f"C_{cid(name)}"


class WebGen(JsGen):
    def __init__(self, ck: Checker):
        super().__init__(ck)
        self.comp: Component | None = None

    # names that belong to a component ---------------------------------------------------------------------------
    def expr(self, e) -> tuple:
        if isinstance(e, Name) and getattr(e, "comp", None):
            kind = e.comp
            if kind == "state":
                return f"$s.u_{e.id}", False
            if kind == "let":
                return f"u_{e.id}()", True
            if e.id == "children" and kind == "prop":
                return "u_children", False
            return f"u_{e.id}", False
        if isinstance(e, Lambda) and self.comp is not None:
            return f"$c.w({self.lambda_(e)})", True
        return super().expr(e)

    def place(self, t) -> str:
        if isinstance(t, Name) and getattr(t, "comp", None) == "state":
            return f"$s.u_{t.id}"
        return super().place(t)

    # components -----------------------------------------------------------------------------------------------------
    def component(self, c: Component) -> str:
        self.comp = c
        self.fn = Func(c.name, [], None, [], line=c.line)
        self.fn.param_types, self.fn.ret_type, self.fn.self_mode = [], "void", None
        self.ind = 1
        self.lines = []
        w = self.w
        w("const $c = nls_use_component();")
        if c.states:
            w("const $s = $c.s;")
        w("$c.r = true;")
        for name, _, _, _ in c.params:
            if name == "children":
                w("const u_children = props.children === undefined ? null : props.children;")
            elif name in c.defaults:
                d = self.move(c.prop_types[name], self.expr(c.defaults[name]))
                w(f"const u_{name} = props.u_{name} === undefined ? {d} : props.u_{name};")
            else:
                w(f"const u_{name} = props.u_{name};")
        if c.states:
            w("if (!$c.init) {")
            self.ind += 1
            w("$c.init = true;")
            for st in c.states:
                w(f"$s.u_{st.name} = {self.move(st.ty, self.expr(st.value))};")
            self.ind -= 1
            w("}")
        for st in c.lets:
            w(f"const u_{st.name} = () => {self.move(st.ty, self.expr(st.value))};")
        for f in c.funcs:
            params = [f"u_{pn}" for pn, _ in f.params]
            body = self.function_body(f, params)
            w(f"const u_{f.name} = $c.w(function ({', '.join(params)}) {{")
            self.lines += body
            w("});")
        mount = [h for h in c.handlers if h.event == "mount"]
        unmount = [h for h in c.handlers if h.event == "unmount"]
        if mount or unmount:
            w("React.useEffect(() => {")
            self.ind += 1
            if mount:
                w(f"({self.handler_fn(mount[0].body)})();")
            if unmount:
                w(f"return {self.handler_fn(unmount[0].body)};")
            self.ind -= 1
            w("}, []);")
        for h in c.handlers:
            if h.event != "change":
                continue
            ty = c.prop_types.get(h.target) or next(s.ty for s in c.states if s.name == h.target)
            ref = f"$s.u_{h.target}" if h.target not in c.prop_types else f"u_{h.target}"
            key = js_str("change:" + h.target)
            w("React.useEffect(() => {")
            self.ind += 1
            w(f"const $now = {self.repr(ty, ref)}, $was = $c.seen[{key}];")
            w(f"$c.seen[{key}] = $now;")
            w(f"if ($was !== undefined && $was !== $now) ({self.handler_fn(h.body)})();")
            self.ind -= 1
            w("});")
        view = self.children(c.view)
        w(f"const $v = {self.group(view)};")
        w("$c.r = false;")
        w("return $v;")
        lines = self.lines
        self.comp = self.fn = None
        return f"function {comp_id(c.name)}(props) {{\n" + "\n".join(lines) + "\n}"

    def handler_fn(self, body) -> str:
        """A handler's body as a wrapped function of no arguments."""
        f = Func("<handler>", [], None, body, line=self.comp.line)
        f.param_types, f.ret_type, f.self_mode = [], "void", None
        lines = self.function_body(f, [])
        return "$c.w(function () {\n" + "\n".join(lines) + "\n" + "  " * self.ind + "})"

    # markup ---------------------------------------------------------------------------------------------------------
    @staticmethod
    def group(parts: list) -> str:
        if not parts:
            return "null"
        if len(parts) == 1:
            return parts[0]
        return f"h(F, null, {', '.join(parts)})"

    def children(self, nodes) -> list:
        return [self.node(n) for n in nodes]

    def node(self, n) -> str:
        if isinstance(n, Text):
            return js_str_text(n.value)
        if isinstance(n, Embed):
            code, _ = self.expr(n.expr)
            t = n.expr.ty
            if t == "str":
                return f"nls_text({code})"
            if t == "View":
                return code
            return self.repr(t, code)
        if isinstance(n, MIf):
            cond, _ = self.expr(n.cond)
            other = self.group(self.children(n.other))
            return f"({cond} ? {self.group(self.children(n.then))} : {other})"
        if isinstance(n, MFor):
            body = self.children(n.body)
            keyed = (
                len(n.body) == 1 and isinstance(n.body[0], Element) and any(a == "key" for a, _, _ in n.body[0].attrs)
            )
            inner = body[0] if keyed else f"h(F, {{ key: $i }}, {', '.join(body) or 'null'})"
            if n.hi is not None:
                lo, _ = self.expr(n.seq)
                hi, _ = self.expr(n.hi)
                return f"nls_range_map({lo}, {hi}, (u_{n.var}, $i) => {inner})"
            seq, _ = self.expr(n.seq)
            elem = n.seq.ty[1]
            bind = self.copy(elem, "$e") if is_struct(elem) else "$e"
            return f"{seq}.map(($e, $i) => {{ const u_{n.var} = {bind}; return {inner}; }})"
        if isinstance(n, Element):
            if n.tag in self.ck.components:
                return self.component_use(n)
            return self.element(n)
        raise AssertionError(type(n).__name__)

    def element(self, n: Element) -> str:
        props = []
        for name, v, _ in n.attrs:
            if name.startswith("on:"):
                props.append(f"{react_event(name[3:])}: {self.event(name[3:], v.ty, self.expr(v)[0])}")
                continue
            key = react_attr(name)
            if isinstance(v, Lit) and v.kind == "str":
                val = js_str_text(v.value)
            else:
                code, _ = self.expr(v)
                val = f"nls_text({code})" if v.ty == "str" else self.attr_value(v.ty, code)
            if name in ("href", "src", "action", "formaction"):
                val = f"nls_safe_url({val})"
            props.append(f"{js_key(key)}: {val}")
        args = [js_str(n.tag), "{ " + ", ".join(props) + " }" if props else "null", *self.children(n.children)]
        return f"h({', '.join(args)})"

    @staticmethod
    def attr_value(t, code: str) -> str:
        return f"String({code})" if t == "int" else code

    @staticmethod
    def event(event: str, ty, code: str) -> str:
        """React's handler for on:event, given the Neuralese function's type and code."""
        if ty[1] == ():
            return f"nls_on_submit({code})" if event == "submit" else f"nls_on({code})"
        if event in ("keydown", "keyup"):
            return f"nls_on_key({code})"
        if ty[1][0] == "bool":
            return f"nls_on_checked({code})"
        return f"nls_on_value({code})"

    def component_use(self, n: Element) -> str:
        c = self.ck.components[n.tag]
        props = []
        for name, v, _ in n.attrs:
            code, own = self.expr(v)
            if name == "key":
                props.append(f"key: {code if v.ty != 'str' else f'nls_text({code})'}")
            else:
                props.append(f"u_{name}: {self.move(c.prop_types[name], (code, own))}")
        args = [comp_id(c.name), "{ " + ", ".join(props) + " }" if props else "null", *self.children(n.children)]
        return f"h({', '.join(args)})"

    # the program ----------------------------------------------------------------------------------------------------
    def program(self, root: str = "App") -> str:
        ck = self.ck
        roots = [c for c in ck.prog.components if c.name == root]
        if not roots:
            line = ck.prog.components[0].line if ck.prog.components else 0
            raise Unsupported(f"a web program needs a component named {root}: it is the page", line)
        if any(d is None and n != "children" for n, _, d, _ in roots[0].params):
            raise Unsupported(f"{root} is the page, so each of its props needs a default", roots[0].line)
        if "main" in ck.funcs:
            raise Unsupported(
                f"a web program starts at its {root} component, so it has no fn main", ck.funcs["main"].line
            )
        head = self.prelude()
        bodies = [self.func(f) for f in ck.all_funcs]
        comps = [self.component(c) for c in ck.prog.components]
        with open(WEB_JS, encoding="utf-8") as f:
            web = f.read()
        out = ['import React from "react";', 'import { createRoot } from "react-dom/client";', *head, web]
        out += self.repr_bodies + bodies + comps
        out.append(f"export const App = {comp_id(root)};")
        out.append("nls_mount(App);")
        return "\n".join(out) + "\n"


def js_str_text(s: str) -> str:
    """A string literal from the source (real text, not UTF-8 bytes), for the page."""
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif 32 <= o < 127:
            out.append(ch)
        elif o < 0x10000:
            out.append(f"\\u{o:04x}")
        else:
            o -= 0x10000
            out.append(f"\\u{0xD800 + (o >> 10):04x}\\u{0xDC00 + (o & 0x3FF):04x}")
    return '"' + "".join(out) + '"'


def js_key(k: str) -> str:
    return k if k.replace("_", "a").isalnum() and not k[0].isdigit() else js_str(k)


def generate_web(ck: Checker, root: str = "App") -> str:
    return WebGen(ck).program(root)


def to_web(src: str, path: str | None = None, packages=None, root: str = "App") -> str:
    """Neuralese source with components -> one JavaScript module for the browser that imports React."""
    from .resolve import load
    from .typecheck import check

    return generate_web(check(load(src, path, packages)), root)


__all__ = ["WEB_JS", "generate_web", "to_web"]
