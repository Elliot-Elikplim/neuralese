# Components and markup

Components are the user interface part of a front-end program
([decision 0006](../decisions/0006-front-end-programs.md)). This page describes what the compiler accepts and checks
today: the syntax, name resolution across modules and type checking. `neuralese build --web` compiles a program whose
page is a component named `App` to React and bundles it into a folder to serve; see [web.md](web.md). A native build
of a program with components stops with a message saying it runs in the browser.

## A component

```
struct Todo { id: int, text: str, done: bool }

component TodoPage(title: str = "To do") {
    state todos: [Todo] = []
    state draft = ""
    let left = count_left(todos)

    on mount { draft = "" }

    fn add() {
        if draft == "" { return }
        todos.push(Todo { id: todos.len(), text: draft, done: false })
        draft = ""
    }

    view {
        <main class="todos">
            <h1>{title} ({left} left)</h1>
            <input value={draft} on:input={fn(v) => draft = v} />
            <button disabled={draft == ""} on:click={add}>Add</button>
            for t in todos {
                <TodoRow todo={t} />
            }
        </main>
    }
}
```

`component Name(props) { members }` is declared at the top level of a module, and `pub component` makes it usable
from other modules. The name starts with a capital letter. The members, in any order:

| Member | Meaning |
|---|---|
| `state name = value` or `state name: T = value` | a value the component owns. Its functions, handlers and the closures in its view can change it. |
| `let name = expression` | a value worked out from props and state. It cannot be assigned. |
| `fn name(params) -> T { }` | a helper or event handler. It can read props and lets and change state. |
| `on mount { }`, `on unmount { }`, `on change(name) { }` | code run when the component appears, when it goes, and when a state or prop changes. |
| `view { markup }` | what the component shows. Every component has exactly one. |

`var` is not allowed in a component: a value that changes is `state`.

Props are typed parameters. A prop with a default (`size: int = 16`) is optional. Props cannot be assigned inside
the component. A prop named `children` has the type `View` and receives the markup written between the component's
tags.

Closures elsewhere in the language hold copies of what they capture and cannot assign it. State is the exception:
it belongs to the component, so `fn(v) => draft = v` in the view changes the component's `draft`.

## Markup

- Elements are written as in HTML: `<p>text</p>`, `<input value={draft} />`. Lower-case tags are HTML and SVG
  elements, and an unknown tag is an error. Elements that cannot have children (`input`, `img`, `br`, `hr` and the
  others HTML lists) must not have any.
- `{expression}` among the children shows a `str`, `int`, `float` or `View`. A `bool` is not shown; use `if`.
- An attribute value is a string literal or `{expression}` of type `str`, `int`, `float` or `bool`. `class`, `id`,
  `href` and `src` take a `str`. An attribute with no value (`<input disabled />`) is `true`. Attributes keep their
  HTML names: `class`, not `className`, and `for`, not `htmlFor`.
- Events are `on:name={function}`. The function returns nothing and takes no value, or the value the event carries:

  | Event | Value |
  |---|---|
  | `on:input`, `on:change` | `str` (the field's value) or `bool` (a checkbox's checked state) |
  | `on:keydown`, `on:keyup` | `str` (the key's name, as in `KeyboardEvent.key`) |
  | `on:click`, `on:submit`, `on:focus`, `on:blur` and other events | none |

- `if` and `for` work as in the rest of the language when they start a line (or follow the `{` of a markup block):

  ```
  if left == 0 {
      <p>All done</p>
  } else {
      <p>{left} left</p>
  }
  for t in todos {
      <TodoRow todo={t} />
  }
  for i in 0..3 { <span>{i}</span> }
  ```

  Markup cannot go inside `{ }` as an expression; use `if` or `for` for that.
- Text follows the JSX rules: each line is trimmed, empty lines are dropped and the remaining lines are joined with
  one space. A space between two parts on the same line (`<b>a</b> <i>b</i>`, `{first} {last}`) is kept.
- A tag with a capital letter is a component, and `<module.Name>` is a component from an imported module. Each prop
  is checked against the component's declaration: a prop it does not have, a value of the wrong type, a missing
  required prop and children given to a component with no `children` prop are compile errors with the line.
  `key={...}` can be given to any element or component, for lists.

## Errors

Some of the messages the checker gives, each with the line:

```
A has no prop 'N' (did you mean n?)
<A> needs the prop 'n'
'n' is a prop and cannot be changed; keep a value that changes in state
'left' is worked out from other values; change the state it reads instead
markup can show str, int, float or View values, not a bool (use if to choose what to show)
unknown element <dvi>
unknown event on:clik
events are written on:click, not onClick
expected </b> to close <b> on line 4, found </p>
```
