# 0006. Front-end programs: components, a JavaScript back end, and one project for server and client

Date: 2026-12-13. Status: accepted. The owner reviewed the proposal and asked for the best choice on the open
questions; the choices and reasons are under "The owner's answers" below.

## Context

The roadmap's next stage after the package manager is the front end: programs with a user interface that run in a
browser, and the systems behind them. The owner's direction for it: web applications and progressive web apps
(PWAs) first; the load handling of React and Next.js (server rendering, fast first pages); the compactness of PHP
with Laravel (a page, its data and its server code written together, with little ceremony); and scheduled work
built in: syncing and daily or hourly jobs that run cheaply because they run as native code. Later, the PWA grows
into something that works like a real mobile and desktop app, with post-quantum encryption, built from what the web
work teaches. Native desktop programs can come later; the web comes first.

Neuralese today compiles through C to native executables. A browser runs JavaScript and WebAssembly, and a phone app
built with React Native runs JavaScript. So the front end needs a second back end, a way to write user interfaces,
and a way for client code and server code to share types and call each other.

This record proposes the design. Each part below lists the main alternative, so any part can be changed before work
starts.

## What a front-end program looks like

A to-do page, written with the proposal below. Everything outside `component` and `server fn` is the language as it
is today.

```
import std.lists
import db                     # the app's own module: native code on the server

struct Todo { id: int, text: str, done: bool }

server fn load_todos() -> [Todo] { return db.todos() }
server fn add_todo(text: str) -> Result<Todo, str> {
    if text.len() == 0 { return Err("write something first") }
    return Ok(db.insert(text))
}

component TodoPage() {
    state todos: [Todo] = []
    state draft = ""
    state error = ""
    let left = lists.count(todos, fn(t) => !t.done)

    on mount { todos = load_todos().await }

    fn add() {
        match add_todo(draft).await {
            Ok(t) => {
                todos.push(t)
                draft = ""
                error = ""
            }
            Err(e) => error = e
        }
    }

    fn toggle(id: int) {
        for i in 0..todos.len() {
            if todos[i].id == id { todos[i].done = !todos[i].done }
        }
    }

    view {
        <main class="todos">
            <h1>To do ({left} left)</h1>
            <input value={draft} on:input={fn(v) => draft = v} />
            <button on:click={add}>Add</button>
            if error != "" { <p class="error">{error}</p> }
            for t in todos {
                <TodoRow todo={t} on_toggle={fn() => toggle(t.id)} />
            }
        </main>
    }
}

component TodoRow(todo: Todo, on_toggle: fn()) {
    view {
        <label class={if todo.done { "done" } else { "" }}>
            <input type="checkbox" checked={todo.done} on:change={on_toggle} />
            {todo.text}
        </label>
    }
}

page "/" => TodoPage
```

`neuralese dev` serves it with reload on save; `neuralese build --target web` writes a server executable and a
`dist/` folder with the client's JavaScript.

## Decisions

### 1. Components are part of the language

`component Name(props) { ... }` declares a component. Inside it:

- `state name = value` is a value the component owns. Assigning to it, or changing it with a `var self` method or
  `push`, shows the change on screen. This is the whole update model: there is no `setState` and no hooks to call
  in order.
- `let name = expression` in the body is worked out again whenever the state it reads changes.
- `on mount { }`, `on unmount { }` and `on change(name) { }` run code at those moments.
- `fn` inside a component is an event handler or a helper, and can change the state. A closure in the view can
  assign state too (`fn(v) => draft = v`): state belongs to the component, so this is not the captured-variable
  change that closures elsewhere are not allowed to make.
- `view { }` is the markup, checked by the type checker like the rest of the program: a misspelled prop, a wrong
  type or a missing required prop is a compile error with the line.

Props are typed parameters. Optional props have defaults (`size: int = 16`). A component can take children
(`children: View`).

Alternative: components as ordinary functions returning a view, with state through library calls, as React does
with hooks. It needs no new keywords, but the order of hook calls becomes a rule the compiler cannot check, and
state changes need setter calls. Declared state lets the compiler see exactly which values each part of the view
reads.

### 2. Markup with `{expression}`, and `if` and `for` written as in the rest of the language

Markup looks like HTML, with `{...}` for any expression. Inside markup, `if` and `for` are the language's own
statements, as Laravel's Blade has `@if` and `@foreach`, instead of `&&` and `.map()`. Events are `on:name`.
Components start with a capital letter, elements with a lower-case one.

Alternative: views built from function calls (`column { text("Count: {n}") button("Add", on_click: add) }`), as
in SwiftUI and Flutter. It needs no markup parser and is shorter for some layouts, but it is less familiar to web
developers and harder to compare with an HTML design. This one is easy to switch before work starts: the rest of
the design does not depend on it.

### 3. A JavaScript back end; components compile to React components first

The compiler gets a second back end that writes JavaScript modules (ES2020). It reuses the parser, the module
resolver, the package manager and the type checker; only the last stage differs.

Components compile to React function components, so one output runs in React on the web and inside existing React
and Next.js apps, and could later run in React Native. The component rules in decision 1 do not mention React, so a later back
end can render to the page directly without React, for smaller downloads, with no change to programs.

Alternative: a runtime of our own that updates the page directly (as Svelte and Solid do). It is smaller and faster
on the web, but Next.js and the React ecosystem would need separate work before the first program runs there.

### 4. The same language on both sides, with a few differences stated

Structs and enums keep value behaviour (an assignment is a copy) and lists and maps stay shared. Memory is
JavaScript's garbage collector; reference counting is a native-target detail.

`int` is a 64-bit integer on both targets. In JavaScript it is a number while it fits in 2^53 and a BigInt beyond
that, so results match the native build to the last bit and overflow past 64 bits stops the program with the same
line and message. Code that stays under 2^53 pays only a range check per operation. `str` is UTF-8 natively and JavaScript strings are UTF-16, so `len`, indexing and slicing
are defined on UTF-8 bytes on both targets and the JavaScript back end converts where needed.

A panic throws an error that stops the component tree around it and shows an error view in development.

Standard library modules written in Neuralese (`std.strings`, `std.lists`, `std.json`, `std.time`, `std.path`)
work on both targets. Modules that need the operating system (`std.fs`, `std.os`, the `std.http` server) are a
compile error in client code, naming the module. A new `std.web` covers the browser: `fetch`, storage, the address
bar, timers. `await` on a call that returns later (`load_todos().await`) is the one new expression.

### 5. `server fn`: server code in the same file, called with types

A `server fn` runs on the server. Client code calls it like any function; the compiler writes the request, the
JSON encoding of the arguments and result (with `std.json`) and the route. The types are checked across the call,
so the client and the server cannot disagree about a field. The server side is a native executable built on
`std.http`, so `db.insert` above is ordinary native code.

`page "/path" => Component` declares a page. The server renders the page's first view as HTML (fast first load,
and search engines see the content), and the client takes over from there.

This is the Laravel part of the proposal: routes, page, data loading and validation in one place, with no separate
API layer to keep in step.

Alternative: client-only programs that call any HTTP API. That is still possible (a component without `server fn`
and `std.web.fetch`), but every full-stack app would need its own API, types and client by hand.

### 6. Progressive web apps

A project can declare itself installable:

```
[app]
name = "Todos"
short_name = "Todos"
icon = "assets/icon.png"
theme_color = "#1d4ed8"
offline = ["/", "/about"]
```

`neuralese build --target web` then also writes the web app manifest, the icon sizes browsers ask for, and a
service worker. The service worker caches the client's JavaScript, styles and the pages listed in `offline`, so the
app opens with no network and installs to the home screen or desktop from the browser. A `server fn` called while
offline returns `Err` with a clear message instead of hanging; `std.web` reports whether the app is online and
when that changes.

Later steps, each its own design: background sync (calls made offline are sent when the network returns), push
notifications, and local storage of a project's data for offline use.

Alternative: leave the manifest and service worker to the developer. Every app would then write the same caching
code by hand, and a service worker written by hand is an easy place to serve stale code forever. Generating it from
the build, which knows every file's hash, avoids both.

### 7. WebAssembly for code that needs it

A module can be compiled to WebAssembly through the existing C back end (`clang --target=wasm32`), for parsing,
compression, cryptography or numeric work where JavaScript numbers or speed fall short. The compiler writes the
JavaScript that loads it and converts arguments. User interface code stays in JavaScript, since every call from
WebAssembly into the page costs a crossing.

### 8. Interop both ways

- Using React components from Neuralese: `extern component Chart(data: [float], height: int) from "react-chartjs-2"`
  declares one with typed props; the package comes from npm through the project's `package.json`.
- Using Neuralese components from React and Next.js: `neuralese build --target react` writes a module of React
  components and TypeScript declarations for their props.
- npm packages are not fetched by `neuralese fetch`; npm or another JavaScript package manager keeps doing that,
  and `neuralese.toml` records nothing about them.

## Stages

1. **JavaScript back end for the language as it is.** Every program test in the suite is also run on Node and must
   print the same output as the native build. This proves the back end before any user interface work.
2. **Components and markup**, compiled to React, `std.web`, `neuralese dev` and `neuralese build --target web`, with
   escaping and the security policy of decision 15.
3. **Styling and design tokens** (decision 11), with dark mode, contrast checks and the page weight report of
   decision 16.
4. **The built-in component set, images, icons, fonts and embeds** (decisions 12 and 13), tested in a browser.
5. **Text in human languages** (decision 14).
6. **The showcase app** (decision 16), with its Lighthouse scores and page weight. It is kept up to date in every
   later stage.
7. **`server fn` and `page`**, with server rendering and the server parts of decision 15.
8. **PWA output**: manifest, icons, service worker, offline pages.
9. **Scheduled jobs** (decision 9), once the threads work has landed.
10. **Interop**: `extern component`, `--target react`, TypeScript declarations.
11. **WebAssembly modules.**
12. **App-like mobile and desktop, and native desktop programs** (decision 10), designed when the stages before it
   are done.

Each stage ships with tests, documentation and a changelog entry, as the rest of the language does.

Stage 3 notes (2026-12-13). Styling is built in the self-hosted compiler (`compiler/css.nls`), not in the Python
compiler. As built: the theme is a block in the program, not a `theme.nls` file of the project; a build writes one
stylesheet for its one page, with every token of the theme and only the scale steps that are used; class names are
`n` and six hex digits of a hash of module, component and class; a `class={...}` that is not a literal is mapped in
the browser from the component's own classes, since the language has no `if` expression to check literal branches.
The contrast check covers rules that set both `color` and `background` from tokens. Not built yet:
`import "./x.css"`, a shared stylesheet across pages, and a theme file shared by a project. Reference:
docs/reference/web.md, Styling.

### 9. Scheduled jobs and automation

A `job` is a function the server runs on a schedule:

```
job refresh_prices every hour {
    let prices = market.fetch_prices()?
    db.save_prices(prices)
}

job daily_report every day at "07:00" {
    mail.send(report.build(time.today()))
}

job sync_orders cron "*/15 * * * *" timeout 5m {
    shop.sync_orders(since: db.last_sync())
}
```

- A schedule is `every N unit` (seconds to days), `every day at "HH:MM"`, `every monday at "HH:MM"`, or a
  five-field `cron` string. Times are UTC unless the project sets `timezone` in `neuralese.toml`.
- Jobs run inside the server executable: native code, already loaded, with no process start per run. That is what
  keeps an hourly job cheap. A program with jobs and no pages is a plain worker executable.
- A run that is still going when the next one is due is not started twice; the next run is skipped and logged.
  `timeout` stops a run that takes too long. A job body can use `?`: an `Err` or a panic is logged with the job
  name, line and time, and the next run happens as scheduled. `retry 3` reruns a failed run with a growing delay.
- The server keeps each job's last run time in a small state file. After a restart, a job that missed its time
  runs once, not once per missed slot.
- `neuralese jobs` lists the jobs and their next run times; `neuralese job run NAME` runs one now, for testing.
  A `server fn` can start a job too (`refresh_prices.start()`), for "sync now" buttons.
- Jobs reach other systems through `std.http`'s client and through packages, the same as a `server fn`, so calling
  a model API or another service needs nothing job-specific.

Running jobs concurrently with requests needs the threads work that is under way separately; until it lands, jobs
run one at a time on their own thread of control between requests.

Alternative: leave scheduling to cron or a hosted scheduler that calls an HTTP endpoint. That works with no
language change, but every run then pays for a request or a process start, the schedule lives outside the code,
and missed runs, overlaps and failures are each app's problem.

### 10. Beyond the PWA: app-like mobile and desktop, later

The longer path is for the PWA to grow into something that works like a real mobile and desktop app. Native
desktop programs are a later stage too, one option being a single native executable that shows the client in the
system's web view with the server half running inside it as native code (the model Tauri uses). What these become is
decided after the web stages, from what they teach. Two parts are fixed now:

- Connections use the post-quantum TLS the language is getting (hybrid X25519 and ML-KEM-768 from the first
  version), so an app built this way talks to its server with post-quantum key exchange where the platform allows
  the program to choose its own TLS.
- React Native stays an option for phones, because components compile to React (decision 3), but no work goes into
  it while the web stages are under way.

### 11. Styling: `style` blocks, design tokens, plain CSS files at build time

A component can have a `style` block next to its `view`. Its rules apply to that component's markup only, and the
compiler checks them:

```
component Card(title: str, children: View) {
    view {
        <section class="card">
            <h2 class="title">{title}</h2>
            {children}
        </section>
    }

    style {
        .card {
            padding: space.4
            border-radius: radius.md
            background: color.surface
            box-shadow: shadow.sm
            at wide { padding: space.6 }
        }
        .title { font: type.heading.md; color: color.text }
    }
}
```

- **Scoped by the compiler.** Class names in `style` are renamed to short unique names at build time, and the
  markup is rewritten to match, so a `.title` in one component never touches another. A class used in the view with
  no rule, or a rule no markup uses, is a compile error with the line. `class={if done { "done" } else { "" }}` is
  checked against the rules too when the strings are literals.
- **Checked like the rest of the program.** Property names come from a table of CSS properties; a misspelled
  property, a length where a color belongs, or a token that does not exist is an error. Anything the table does not
  know can still be written with `raw "..."`, which is reported in the build summary.
- **Design tokens.** A project has one `theme` (in `theme.nls`, or the default theme from `std.ui`):

  ```
  theme {
      color.primary = #2563eb
      color.surface = #ffffff, dark #111318
      color.text    = #111318, dark #f2f3f5
      space         = scale 4px             # space.1 = 4px, space.2 = 8px ...
      radius.md     = 10px
      type.body     = 16px / 1.5 "Inter", system-ui, sans-serif
      type.heading.md = 600 24px / 1.25 "Inter", system-ui, sans-serif
      wide          = width >= 768px
      motion.quick  = 120ms ease-out
  }
  ```

  Tokens compile to CSS custom properties on the page root. A token with a `dark` value gives dark mode with no code:
  the build writes it under `prefers-color-scheme: dark` and under a `data-theme="dark"` attribute, so a page can
  follow the system or offer a switch. Breakpoints are tokens (`at wide { }`), and container queries are written
  the same way (`at container(width >= 30rem) { }`).
- **No styling code at run time.** Every `style` block becomes static CSS in the build: one small file per page,
  with shared rules in a common file, declarations de-duplicated and minified, and only the rules of components a
  page uses. Values that change at run time are written as `style:name={expression}` on an element, which sets a CSS
  custom property; no stylesheet is generated or edited in the browser. With React, this keeps the cost of styling at
  zero JavaScript.
- **Motion and contrast handled once.** Transitions and animations take their timing from `motion` tokens, and the
  build turns them off under `prefers-reduced-motion`. The build checks text and background token pairs used
  together for WCAG AA contrast (4.5:1 for body text, 3:1 for large text) and reports any pair below it.
- Existing CSS still works: `import "./styles/legacy.css"` adds a plain stylesheet unchanged, for teams moving an
  existing site over.

Alternative: utility classes in the markup, as Tailwind does. It needs no new syntax and is fast to write, but long
class strings are hard to read in review, and the compiler cannot check that `p-4 md:p-6` matches the design system
without parsing class strings. Scoped blocks keep the markup short and let the type checker see every rule.

### 12. A built-in component set, accessible by default

`std.ui` is a set of components written in Neuralese, styled with the theme tokens and replaceable one by one:

- Layout: `Page`, `Section`, `Stack`, `Row`, `Grid`, `Spacer`, `Divider`.
- Text: `Heading`, `Text`, `Link`, `Code`, `List`.
- Actions and input: `Button` (primary, secondary, quiet and danger, with loading and disabled states), `IconButton`,
  `TextField`, `TextArea`, `Select`, `Checkbox`, `Radio`, `Switch`, `Slider`, `Form` with field errors.
- Surfaces and feedback: `Card`, `Dialog`, `Sheet`, `Menu`, `Tabs`, `Tooltip`, `Toast`, `Badge`, `Avatar`,
  `Spinner`, `Skeleton`, `Table`.
- Media: `Image`, `Icon`, `Video`, `Embed` (decision 13).

Accessibility is part of the types where it can be:

- A form field needs a label: `TextField` has `label: str` as a required prop, so a field with no label does not
  compile. A visually hidden label is `label_hidden: true`, which keeps it for screen readers.
- An `IconButton` needs a `label`, and `Image` needs `alt`, unless it is marked `decorative`.
- Headings take their level from nesting: `Heading` inside a `Section` is one level below the section's heading, so
  levels do not skip. A page with no `h1`, or two, is reported.
- `Dialog`, `Menu`, `Tabs` and `Select` follow the WAI-ARIA Authoring Practices: focus moves in and is trapped where
  the pattern says, Escape closes, arrow keys move, and focus returns where it was. Every interactive component has a
  visible focus ring from the theme.
- Hit targets are at least 24 by 24 CSS pixels (WCAG 2.2, 2.5.8).

The component set is tested in a browser (Playwright with axe-core) as part of the suite, so a change that breaks
keyboard use or labelling fails CI.

Alternative: no built-in set, leaving teams to bring a React library. That works through interop (decision 8), but
libraries written for JavaScript cannot use the type checker for labels, alt text and heading levels, and each one
brings its own styling system next to decision 11.

### 13. Images, icons, fonts and embeds

- **Images.** `<Image src="./hero.jpg" alt="..." />` with a literal path is handled by the build: it reads the file
  (a missing file is a compile error), writes AVIF and WebP versions with a JPEG or PNG fallback at several widths,
  and writes `srcset`, `sizes`, `width` and `height` so the page does not shift as images load. Images load lazily
  and decode asynchronously, except one marked `priority` (the main image of a page), which is preloaded. A small
  blurred placeholder is inlined while the image loads. Images from elsewhere at run time (`src={user.photo}`) keep
  lazy loading and need `width` and `height`. Image processing uses `sharp` from npm, since web builds already need
  Node.js.
- **Icons.** `<Icon name="search" />` uses a built-in open-licensed icon set (Lucide, ISC license) vendored into
  the standard library. Names are checked at compile time, and only the icons a page uses are written into it, as
  inline SVG with no icon font and no extra request. A project's own SVGs in `icons/` are used the same way.
- **Fonts.** Fonts named in the theme are served from the app itself, not a third-party host: subset to the
  characters of the app's languages, preloaded, with `font-display: swap` and fallback metrics adjusted so text does
  not jump when the font arrives.
- **Embeds.** `<Embed src="https://www.youtube-nocookie.com/embed/..." title="..." />` renders a lightweight
  placeholder and loads the frame only when it is clicked or scrolled near. The frame is sandboxed, and its origin is
  added to the page's security policy (decision 15) only because it appears in the code.

### 14. Text in human languages

- Messages live in one file per language (`locales/en.toml`, `locales/ar.toml`), with ICU-style plurals and
  placeholders:

  ```
  [cart]
  items = "{count, plural, one {# item} other {# items}}"
  ```

  In markup, `{t.cart.items(count: n)}` is a typed call: a missing key, a wrong placeholder or a key missing from
  one language is a compile error that names the language and the line.
- Numbers, money, dates and relative times are formatted with the browser's `Intl` support through `std.i18n`
  (`money(1999, "GHS")`, `date(d, style: long)`), so they follow the reader's language without shipping locale data.
- Right-to-left languages work without extra code: the page's `dir` comes from its language, and the style checker
  turns physical properties (`margin-left`, `left`) into logical ones (`margin-inline-start`, `inset-inline-start`),
  writing a warning where a physical one is meant to stay.
- A page is reached as `/fr/...` or by the reader's `Accept-Language`, with links between versions written for
  search engines (`hreflang`). Text is UTF-8 throughout, as strings already are.

### 15. Secure by default

- **Escaping.** Text and attribute values in markup are always escaped. Raw HTML needs `unsafe_html(value)`, which
  is listed in the build summary. `href` and `src` refuse `javascript:` and `data:` URLs other than images, at
  compile time for literals and at run time otherwise.
- **Content Security Policy.** The build writes a strict policy for each page: `default-src 'self'`, scripts by
  hash with no inline script and no `eval`, styles from files only (decision 11 makes this possible), frames only
  from origins written in `Embed`. Trusted Types are turned on where the browser supports them.
- **Headers.** The server sends HSTS, `X-Content-Type-Options: nosniff`, `Referrer-Policy`,
  `Permissions-Policy` and cross-origin isolation headers by default, and build assets carry subresource integrity
  hashes.
- **Server calls** (decision 5): arguments are checked against their types on the server before any code runs,
  calls are checked for same-origin and carry a CSRF token, and session cookies are `HttpOnly`, `Secure` and
  `SameSite=Lax`.
- **Transport.** The server's own TLS is post-quantum from the first version (decision 10).

### 16. Speed is measured, and a showcase app is built end to end

- `neuralese build --target web` prints, for every page, the size of its JavaScript, CSS, fonts and images after
  compression. A project can set budgets in `neuralese.toml` (`[web.budget] js = "90KB"`), and the build fails when
  a page goes over.
- Pages are split by route, so a page loads only its own code. React and react-dom are the largest fixed part of the
  download; their size is reported on its own line, and decision 3's own runtime remains the way to remove it.
- A showcase app in `examples/web/showcase` uses every part above: a landing page (hero, sections, features,
  pricing, footer) and a working app behind it (lists, forms, a dialog, toasts), with dark mode, English and Arabic
  to prove right-to-left, images and icons. It is built in CI, and its Lighthouse scores (performance,
  accessibility, best practices, SEO, on mobile settings) and page weight are reported as plain numbers in the
  documentation at every stage, together with Core Web Vitals from the lab run (Largest Contentful Paint,
  Cumulative Layout Shift, Total Blocking Time).

## The owner's answers

The owner was asked three questions and answered on 2026-12-13: React, React Native and Next.js for how they handle
load, PHP and Laravel for compactness, web applications and PWAs first, scheduled automation built in, and "look at
them and choose the best" for the rest. "Desktop" in the answer meant web applications; native desktop programs come
later, after the web stages. The choices made:

1. **Markup, not function-call views (decision 2).** The owner's reference points are React, React Native and
   Next.js, which all write views as markup, so markup keeps code and designs readable for the same people, and
   existing HTML can be pasted in. Function-call views mostly pay off in Flutter and SwiftUI, which the owner places
   behind the web.
2. **React first, our own runtime later (decision 3).** React gives a place inside Next.js apps and the React
   ecosystem from the first stage, which is the load handling the owner named, and keeps React Native open for
   later. A runtime of our own
   would win on download size for the web, and decision 1 keeps it possible later without changes to programs.
3. **Laravel compactness means decision 5**: the page, its data loading, its validation and its server code in one
   file with types across the call. Laravel's generators (`make:model` and the rest) are not planned; `neuralese
   new` covers starting a project.
4. **PWAs are decision 6 and scheduled jobs decision 9**, since the owner named them as main uses. The path from
   PWA to app-like mobile and desktop is decision 10, kept open and decided later.

Later the same day the owner asked to see a full web app built with the language, with the best design that can be
made and pages that are smooth, secure and fast, and asked how styling, layout, type, text in human languages,
buttons, icons, images, headings, sections and embeds are handled, leaving the choices open. Decisions 11 to 16 are
the answer, and stages 3 to 6 build them before server code, so the showcase app can be seen early.

## Consequences

- The compiler keeps one front half and gains a second back end; the type checker learns `component`, `state`,
  `view`, `style`, `theme`, `server fn`, `page`, `job` and `await`.
- Building for the web needs Node.js (for tests, image processing and the development server) and, for React
  targets, React from npm. Browser tests of `std.ui` and the showcase's Lighthouse run need Chromium in CI.
  Native builds need nothing new.
- Stage 1 doubles the test runs for programs (native and Node). The cost is a few seconds of CI.
- The JavaScript runtime is a new file in `src/neuralese/runtime/`, held to the same rule as the C runtime: small,
  and covered by the program tests.
