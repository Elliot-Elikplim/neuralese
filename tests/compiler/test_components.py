"""Components and markup (stage 2 of docs/decisions/0006-front-end-programs.md): syntax, resolution across modules
and type checking. Compiling components to JavaScript is tested with the web target."""

import re

import pytest

from neuralese.compiler import SyntaxErr, check_source
from neuralese.compiler.syntax import Element, Embed, MFor, MIf, Text, parse

TODO = """struct Todo { id: int, text: str, done: bool }

component TodoPage(title: str = "To do") {
    state todos: [Todo] = []
    state draft = ""
    let left = count_left(todos)

    on mount { draft = "" }
    on change(todos) { print("changed") }

    fn add() {
        if draft == "" { return }
        todos.push(Todo { id: todos.len(), text: draft, done: false })
        draft = ""
    }

    fn toggle(id: int) {
        for i in 0..todos.len() {
            if todos[i].id == id { todos[i].done = !todos[i].done }
        }
    }

    view {
        <main class="todos">
            <h1>{title} ({left} left)</h1>
            <input value={draft} placeholder="What next?" on:input={fn(v) => draft = v} />
            <button disabled={draft == ""} on:click={add}>Add</button>
            if left == 0 {
                <p class="empty">All done</p>
            } else if left == 1 {
                <p>One left</p>
            } else {
                <p>{left} left</p>
            }
            for t in todos {
                <TodoRow todo={t} on_toggle={fn() => toggle(t.id)} />
            }
        </main>
    }
}

component TodoRow(todo: Todo, on_toggle: fn()) {
    view {
        <label>
            <input type="checkbox" checked={todo.done} on:change={on_toggle} />
            {todo.text}
        </label>
    }
}

fn count_left(ts: [Todo]) -> int {
    var n = 0
    for t in ts {
        if !t.done { n += 1 }
    }
    return n
}
"""


def test_todo_page_checks():
    prog = check_source(TODO).prog
    page, row = prog.components
    assert (page.name, row.name) == ("TodoPage", "TodoRow")
    assert [s.name for s in page.states] == ["todos", "draft"]
    assert page.prop_types == {"title": "str"}
    assert row.prop_types == {"todo": ("struct", "Todo"), "on_toggle": ("fn", (), "void")}


def test_markup_tree_and_whitespace():
    prog = parse("""component A(name: str) {
    view {
        <div class="x" hidden>
            Hello, {name}!
            <b>bold</b> <i>and</i>
            for i in 0..3 { <span>{i}</span> }
            if name == "" { <p>none</p> }
        </div>
    }
}
""")
    (div,) = prog.components[0].view
    assert isinstance(div, Element) and div.tag == "div"
    assert [a for a, _, _ in div.attrs] == ["class", "hidden"]
    kinds = [type(n).__name__ for n in div.children]
    assert kinds == ["Text", "Embed", "Text", "Element", "Text", "Element", "MFor", "MIf"]
    assert div.children[0].value == "Hello, " and div.children[2].value == "!"
    assert div.children[4].value == " "  # the space between </b> and <i> on one line is kept
    loop = div.children[6]
    assert isinstance(loop, MFor) and loop.var == "i" and loop.hi is not None
    assert isinstance(loop.body[0], Element) and isinstance(loop.body[0].children[0], Embed)
    assert isinstance(div.children[7], MIf)
    assert all(not isinstance(n, Text) or n.value for n in div.children)


def test_view_closures_change_state():
    check_source("""component Counter(start: int = 0) {
    state n = start
    state log: [str] = []
    view {
        <button on:click={fn() => n += 1} on:dblclick={fn() {
            n = 0
            log.push("reset")
        }}>{n}</button>
        <input on:keydown={fn(key) => if_enter(key)} />
    }
}
fn if_enter(k: str) { }
""")


def test_children_prop_and_components_across_modules(tmp_path):
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui" / "cards.nls").write_text("""pub component Card(title: str, children: View) {
    view {
        <section class="card">
            <h2>{title}</h2>
            {children}
        </section>
    }
}
component Hidden() {
    view { <p>secret</p> }
}
""")
    src = """import ui.cards
component Page() {
    view {
        <cards.Card title="Hi">
            <p>inside</p>
        </cards.Card>
    }
}
"""
    prog = check_source(src, path=str(tmp_path / "main.nls")).prog
    assert sorted(c.name for c in prog.components) == ["Page", "ui.cards.Card", "ui.cards.Hidden"]
    page = next(c for c in prog.components if c.name == "Page")
    assert page.view[0].tag == "ui.cards.Card"
    with pytest.raises(SyntaxErr, match=re.escape("cards.Hidden is private to cards; mark it pub to use it here")):
        check_source(src.replace("cards.Card", "cards.Hidden"), path=str(tmp_path / "main.nls"))
    with pytest.raises(SyntaxErr, match=re.escape("module cards has no component 'Nope'")):
        check_source(src.replace("cards.Card", "cards.Nope"), path=str(tmp_path / "main.nls"))
