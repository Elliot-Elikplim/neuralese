# The web target

A program whose page is a component named `App` compiles to a web app
([decision 0006](../decisions/0006-front-end-programs.md), stage 2). Components compile to React function components;
the rest of the program compiles as for the [JavaScript target](js.md), with the same values, panics and line
numbers.

```
neuralese web app.nls [-o app.mjs]       # the JavaScript module; it imports react and react-dom/client
neuralese build --web app.nls [-o dist]  # a folder to serve: index.html and one script
```

`build --web` prints the folder's page and the script's size:

```
dist/index.html
app.36ecaae50291.js: 221.6 KB, 69.0 KB gzipped
```

An `App` that shows one paragraph builds to 218.9 KB (67.8 KB gzipped): React and react-dom's production builds and
the Neuralese runtime. A to-do app with two components, a list of structs and four handlers adds 2.8 KB to that
(numbers from React 19.3.1 and esbuild 0.28.2).

## What it needs

React, react-dom and esbuild come from npm, at versions you choose. The compiler looks for a `node_modules` folder
with all three next to the program or in a folder above it, or uses the folder `NEURALESE_WEB_MODULES` names:

```
npm install react react-dom esbuild
```

The compiler downloads nothing. A later stage puts these in `neuralese.toml` with the package manager.

The web commands need no C compiler: `npx neuralese` runs them with the compiler compiled to JavaScript, on Node.js,
on Windows, macOS and Linux alike ([decision 0045](../decisions/0045-compiler-on-node.md)). `neuralese dev` is the
exception for now: its server needs the native compiler.

## While you work on it

```
neuralese dev app.nls [--port 3000]
```

`dev` builds the site as `build --web` does and serves it on `http://localhost:3000`. It checks the files next to the
program (`.nls`, `.css`, `.tsx` and the rest, `public/` included) three times a second, and after a change builds
again and has every open page load again. While the program does not build, every page shows the compiler's error,
and the page comes back by itself once the file is fixed. Addresses with no page get `404.html` when the program has
a `page "*"`. The dev pages load one small extra script for this, `/_nls_dev.js`, which `build --web` never adds.

`dev` runs in the self-hosted compiler only, as `neuralese` does by default.

## The page

`index.html` holds one `<div id="app">`, where `App` is mounted, and one script, named by the first 12 hex digits of
its SHA-256 so that a new build never meets an old file in a cache. The script tag carries a sha384 `integrity`
hash. The page's Content-Security-Policy allows only scripts, styles, fonts and requests from the page's own origin,
images from the origin or `data:`, no plugins (`object-src 'none'`), no `<base>` and forms that post only to the
origin:

```
default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self';
connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'
```

Nothing in the page or the script is inline, and the generated code has no `eval`, no `new Function` and no
`innerHTML`, so the policy needs no `'unsafe-inline'` or `'unsafe-eval'`. Headers that a `<meta>` tag cannot set
(`frame-ancestors`, HSTS) come with the server in stage 7.

### Pages

A site with several pages declares them; then it needs no `App`:

```
page "/" => Home
page "/about" => About "About · Neuralese"      # a title of its own; the site block's title otherwise
page "/docs/start" => Start
page "*" => NotFound                            # shown for any other path, and written as 404.html
```

`build --web` writes an `index.html` for each path (`dist/about/index.html`, `dist/docs/start/index.html`), so every
address works when loaded on its own from any static host, Vercel included, with no rewrite rules. They all load the
one script and stylesheet (from the site's root, `/app.HASH.js`), which shows the component for the address. A
plain `<a href="/about">` to another page is followed without reloading: the address bar, the title, back and
forward all work, and the new page starts at the top. Links to other sites, to paths that are not pages, with a
`target`, or clicked with a modifier key load as usual. Each page's component takes no props without a default.
With a site block's `url`, each page gets its own canonical address.

### Title, metadata and public/

A `site` block sets the page's title and what search engines and link previews show:

```
site {
    title = "Neuralese"
    description = "A compute stack for every GPU"
    url = "https://neuralese.dev/"      # the canonical address; a path below becomes a full URL for previews
    image = "/og.png"                   # the link-preview picture, from public/
    icon = "/favicon.svg"               # found in public/ by itself when left out
    theme_color = "#111318"
    lang = "en"
    connect = "https://api.example.com"   # other origins the page may send requests to (std.web)
    preload = "/fonts/serif.woff2"        # the site's own fonts and images to fetch before the script asks for them
}
```

Every setting is optional, and each value is a string in double quotes. The build writes `<meta name="description">`,
the Open Graph and Twitter card tags, `<link rel="canonical">`, the icon and `theme-color` into the head, and the
title defaults to the program's name. A program has one site block; when a build has several pages, it holds their defaults.
`preload` names files from `public/`, separated by spaces, that the first screen needs: each becomes
`<link rel="preload">` (`as="font"` for `.woff2` and `.woff`, `as="image"` for pictures), so the browser fetches them
alongside the script instead of after it.

A `public/` folder next to the program is copied into the output as it is: images, fonts, `favicon.svg`,
`robots.txt`. Refer to its files from the root (`<img src="/og.png">`, `url(/fonts/inter.woff2)` in `app.css`).
`build --web` prints how many files it copied; a file named like one the build writes (`index.html`, `app.*.js`,
`app.*.css`) is an error.

With a `url`, the build also writes `sitemap.xml`, listing every page (not the 404 page) at its full address, and a
`robots.txt` that allows every crawler and points to the sitemap. A `sitemap.xml` or `robots.txt` in `public/` is
used instead of the one the build would write.

## How a component runs

| Neuralese | In the browser |
|---|---|
| `component Name(...)` | a React function component |
| a prop | read from React's props; a missing one takes its default |
| `children: View` | React's children |
| `state x = v` | a field of one object the component keeps for as long as it is mounted; `v` is worked out once |
| `let x = e` | worked out each time it is read, so a handler sees the value for the state it just changed |
| a function or closure in a component | after it returns, the component renders again (React batches the renders of one event) |
| `on mount`, `on unmount` | an effect that runs once, and its clean-up |
| `on change(x)` | after a render, runs if the text of `x` differs from the text after the render before |

State keeps the language's value semantics: a struct passed as a prop is a copy, so a child that changes its own
state built from that prop does not change the parent's.

## Text

A Neuralese `str` is UTF-8 bytes. Text is decoded where it reaches the page (element text and attribute values), and
what a person types comes back as UTF-8, so `len()` counts bytes and `chars()` counts characters, as in the native
build. React escapes all text and attribute values: a state holding `<script>` shows those characters.

## Events

| Markup | React | The handler gets |
|---|---|---|
| `on:click`, `on:focus`, ... | `onClick`, `onFocus`, ... | nothing |
| `on:input` | `onChange` (every change, like the DOM's `input`) | the field's text, if it takes a `str` |
| `on:change` on a checkbox | `onChange` | `checked`, if it takes a `bool` |
| `on:keydown`, `on:keyup` | `onKeyDown`, `onKeyUp` | the key's name (`"Enter"`, `"Escape"`, `"a"`), if it takes a `str` |
| `on:submit` | `onSubmit` | nothing; the browser's own submit (a page load) is prevented |

## Attributes

`class`, `for`, `tabindex`, `readonly` and the other HTML names are written as in HTML and renamed for React
(`className`, `htmlFor`, ...). `aria-*` and `data-*` are kept. `href`, `src`, `action` and `formaction` that start
with a scheme other than `http`, `https`, `mailto` or `tel`, or a `data:` URL that is not a PNG, GIF, JPEG, WebP or
AVIF image, become `about:blank`, so a value a person typed cannot become a `javascript:` link.

## Styling

A program can have one `theme` block, and each component one `style` block next to its `view`
([decision 0006](../decisions/0006-front-end-programs.md), section 11). `build --web` checks them and writes one static
stylesheet next to the script; no styling code runs in the browser.

```
theme {
    color.surface = #ffffff, dark #111318
    color.text    = #111318, dark #f2f3f5
    space         = scale 4px              # space.1 = 4px, space.2 = 8px ...
    radius.md     = 10px
    type.body     = 16px / 1.5 system-ui, sans-serif
    wide          = width >= 768px
    motion.quick  = 120ms ease-out
}

component Card(title: str) {
    view {
        <section class="card">
            <h2 class="title">{title}</h2>
        </section>
    }
    style {
        .card {
            background: color.surface; color: color.text
            padding: space.4
            border-radius: radius.md
            transition: background motion.quick
            at wide { padding: space.6 }
        }
        .title { font: type.body; font-weight: 600 }
    }
}
```

- **Tokens.** Each line of the theme is `name = value`, with `, dark VALUE` for a different value in dark mode. The
  value gives the token's kind: a color, a length, a time with an easing (`motion.quick`), a font for the `font`
  shorthand (names under `type.` and `font.`), `scale 4px`, which makes `space.N` equal to N times 4px, or a
  `width >= X` condition for a breakpoint. Tokens become CSS custom properties on the page root (`color.surface` is
  `var(--color-surface)`), and only the scale steps the styles use are written. A program with no theme block uses
  the default theme: `color.primary`, `color.on-primary`, `color.surface`, `color.text`, `color.muted`,
  `color.border`, the 4px scale, `radius.sm|md|lg`, `shadow.sm|md`, `type.body`, `type.small`,
  `type.heading.md|lg`, `wide` and `motion.quick|slow`.
- **Dark mode.** Tokens with a dark value are written again under `prefers-color-scheme: dark`, and under
  `<html data-theme="dark">`, so a page follows the system and can offer a switch; `data-theme="light"` keeps it light.
- **Rules.** A rule is a selector that names at least one of the component's classes, then `property: value` lines,
  separated by newlines or `;`. `at TOKEN { }` applies its lines at a breakpoint, and `at container(width >= 30rem) { }`
  is a container query. `#` starts a comment.
- **Scoped.** Class names are renamed to short names made from the module, the component and the class, and the
  markup is rewritten to match, so `.title` in one component never touches another. A class in the view with no
  rule is left as it is, for a Tailwind utility or a class from the page's stylesheet; a rule whose classes the view
  never uses is an error. A `class={...}` that is not a string literal is
  renamed in the browser from the component's own classes, and then rules it might use are not reported as unused.
- **Checked.** Properties come from a table of CSS properties, and a misspelled one is an error that suggests the
  nearest name. A token that does not exist, a color where a length belongs and the reverse are errors too.
  `--custom` properties take any value. For anything the table does not know, `raw "..."` writes the text as it is
  and `build --web` prints a note with the line.
- **Values that change.** `style:progress={done / total}` on an element sets the custom property `--progress` from a
  `str`, `int` or `float`, for the rules to read with `var(--progress)`. A plain `style="..."` attribute is an error.
- **Motion and contrast.** When a style uses a `motion` token, the stylesheet turns transitions and animations off
  under `prefers-reduced-motion`. For each rule that sets both `color` and `background` from tokens, the build checks
  the pair in light and dark mode against WCAG AA (4.5:1, or 3:1 for text of 24px, or bold 18.66px and up) and prints
  a note for each pair below it.

The stylesheet is `app.HASH.css`, linked from index.html before the script with a `sha384` integrity value. `build
--web` prints its size; for the example above with an `App` that shows one `Card`:

```
dist/index.html
app.9cb6e37568f8.js: 219.0 KB, 67.9 KB gzipped
app.b217001369a5.css: 0.9 KB
```

### Tailwind CSS and a page stylesheet

A file named like the program with `.css`, next to it (`app.css` for `app.nls`), is the page's stylesheet
([decision 0020](../decisions/0020-tailwind.md)). When it imports Tailwind, `build --web` runs Tailwind on it and
ships only the utilities the page uses; otherwise it is copied as it is. Either way it goes into the one
`app.HASH.css`, before the theme and the components' styles.

```
npm install tailwindcss @tailwindcss/cli
```

```
/* app.css */
@import "tailwindcss";
```

```
component App() {
    view {
        <main class="flex gap-4 p-4 bg-surface dark:bg-zinc-900">
            <h1 class="title text-2xl font-bold">Hello</h1>
        </main>
    }
    style {
        .title { letter-spacing: -0.02em }
    }
}
```

- **Classes.** Tailwind finds class names in the generated module (and in the program's folder), so a utility in a
  `class` attribute, or in a string a `class={...}` builds, is in the sheet. A class with a rule in the component's
  style block is scoped as before; the others are left for Tailwind.
- **The theme.** The program's theme block is Tailwind's theme too: `color.*`, `radius.*` and `shadow.*` tokens
  become `--color-*`, `--radius-*` and `--shadow-*`, so `bg-surface`, `text-brand`, `rounded-md` and `shadow-sm`
  use them, and `space = scale 4px` sets `--spacing`. The theme's own sheet comes after Tailwind's layers, so its dark
  values hold. Without a theme block Tailwind keeps its own theme.
- **Dark mode.** `dark:` follows the system unless the page root has `data-theme="light"`, and `data-theme="dark"`
  turns it on, as the theme's dark values do. A stylesheet that defines its own `@custom-variant dark` keeps it.
- **What it needs.** `tailwindcss` and `@tailwindcss/cli` from npm, in the same `node_modules` as React (or a
  `tailwindcss` command on the PATH). The output is a static file, so the page's Content-Security-Policy stays as it
  is.

## React components and shadcn/ui

`extern component` uses a React component from npm or from the project's own `.tsx` and `.jsx` files, such as the
ones `npx shadcn add button` writes ([decision 0020](../decisions/0020-tailwind.md)):

```
extern component Button(variant: str, size: str, disabled: bool, as_child: bool, children: View) from "@/components/ui/button"
extern component Toggle(label: str, on_pressed_change: fn(bool)) from "./components/toggle"

component App() {
    state n = 0
    view {
        <Button variant="outline" on:click={fn() { n += 1 }}>Clicked {n}</Button>
        <Button class="w-40" disabled={n > 1} aria-label="second">Second</Button>
    }
}
```

- **Declaring.** The component is the module's export of the same name. Its props are typed: `str`, `int`,
  `float`, `bool`, lists, maps with `str` keys and structs of these, `View` for children, or a function that takes
  nothing or one `str`, `int`, `float` or `bool` and returns nothing. They have no defaults here, since the component
  has its own, and each one may be left out.
- **Using.** Props keep their React names, with snake_case written as camelCase (`as_child` is `asChild`,
  `on_pressed_change` is `onPressedChange`). `on:click` and the other events work as on an element, `class` becomes
  `className` (scoped by the style block when it names a class with a rule), and `aria-*` and `data-*` attributes
  pass through. `href` and `src` go through the same URL check as on an element.
- **Where it is found.** `build --web` bundles from the program's folder, so `./components/toggle` is found next to
  the program, packages come from the same `node_modules` as React, and the `paths` of the nearest `tsconfig.json`
  (shadcn/ui's `"@/*": ["./*"]`) map `@/components/ui/button`. esbuild compiles the `.tsx` files; nothing checks
  their TypeScript types.
- **shadcn/ui.** `npx shadcn init` and `npx shadcn add NAME` work as in any React project: keep `components.json`,
  `tsconfig.json`, `lib/utils.ts` and `components/ui/` next to the program, put the stylesheet `shadcn init` writes
  in `app.css`, and install the packages it names (`class-variance-authority`, `clsx`, `tailwind-merge`, the
  `@radix-ui` packages, `lucide-react`). Tailwind finds the classes in the components' files by scanning the
  program's folder.

### 3D, motion and other React libraries

Two more forms of `extern component` reach libraries whose components are not plain exports:

```
import std.web

struct Spring { stiffness: float, damping: float }

extern component MotionDiv(initial: {str: float}, animate: {str: float}, transition: Spring, children: View) from "motion/react" as "motion.div"
extern component Canvas(children: View) from "@react-three/fiber"
extern component Mesh(position: [float], rotation: [float], children: View) tag "mesh"
extern component BoxGeometry(args: [float]) tag "boxGeometry"
extern component MeshStandardMaterial(color: str) tag "meshStandardMaterial"
extern component ModelViewer(src: str, camera_orbit: str, auto_rotate: bool) tag "model-viewer"

component App() {
    state angle = 0.0
    state running = true
    on mount { web.frame(fn(dt: float) -> bool { angle = angle + dt; return running }) }
    on unmount { running = false }
    view {
        <MotionDiv initial={{"opacity": 0.0, "y": 24.0}} animate={{"opacity": 1.0, "y": 0.0}} transition={Spring { stiffness: 120.0, damping: 14.0 }}>
            <h1>Hello</h1>
        </MotionDiv>
        <Canvas>
            <Mesh position={[0.0, 0.0, 0.0]} rotation={[0.0, angle, 0.0]}>
                <BoxGeometry args={[1.0, 1.0, 1.0]} />
                <MeshStandardMaterial color="hotpink" />
            </Mesh>
        </Canvas>
    }
}
```

- `from "module" as "motion.div"` takes a member of an export: motion's `motion.div`, or `default`.
- `tag "mesh"` is an element the renderer knows by name instead of an import: react-three-fiber's three.js objects
  inside its `Canvas`, or a custom element such as `<model-viewer>`. Props are camelCase as for any extern
  component, except on a custom element (a name with a dash), whose attributes are kebab-case (`camera-orbit`).
- A list prop is passed as an array, a map with `str` keys as an object, and a struct as an object with camelCase
  keys (`rest_delta` is `restDelta`), so motion's `animate` and `transition` and three.js positions are typed.
- `web.frame(step)` calls `step` before each frame the browser draws, with the seconds since the frame before, for
  as long as it returns true. Each call renders the component again, so state it changes moves on screen; this
  suits a scene of a few dozen objects. For thousands of moving objects, write that part in a `.tsx` file with
  react-three-fiber's `useFrame` and use it as an extern component.

The packages (`motion`, `three`, `@react-three/fiber`) are installed with npm next to React, as for shadcn/ui.

### Calling JavaScript

`extern fn ... from "module"` declares a function of an npm package or of the project's own `.js` and `.ts` files,
for the parts of a site that libraries do best: analytics, GSAP timelines, smooth scrolling.

```
struct Tween { x: float, duration: float, ease: str }

extern fn track(event: str, props: {str: str}) from "./lib/analytics"
extern fn tween(target: str, vars: Tween) -> bool from "gsap" as "gsap.to"
extern fn after(ms: int, done: fn()) from "./lib/timers"

component Hero() {
    on mount {
        track("view", {"page": "home"})
        let _ = tween(".hero h1", Tween { x: 0.0, duration: 0.8, ease: "power3.out" })
    }
    view { <section class="hero"><h1>Neuralese</h1></section> }
}
```

- The function is the module's export of the same name, or the member that `as` names (`gsap.to` is called as a
  method of `gsap`).
- Arguments convert as an extern component's props do: text for `str`, numbers for `int` and `float`, arrays for
  lists, objects for maps with `str` keys and structs (camelCase keys). A function argument takes nothing or one
  `str`, `int`, `float` or `bool`; when JavaScript calls it from a component, the component renders again.
- The result is nothing, `str`, `int` (a number is cut to an integer), `float` or `bool`.
- Only a web program imports JavaScript, so a native program with such a function is an error.

### Drawing with WebGL

`std.webgl` draws on a `<canvas>` with WebGL 2, from Neuralese, for scenes that need no library:

```
import std.web
import std.webgl

fn vertex() -> str {
    return "#version 300 es\nin vec3 pos;\nuniform mat4 mvp;\nvoid main() { gl_Position = mvp * vec4(pos, 1.0); }\n"
}

fn fragment() -> str {
    return "#version 300 es\nprecision mediump float;\nout vec4 color;\nvoid main() { color = vec4(0.4, 0.7, 1.0, 1.0); }\n"
}

fn draw(gl: webgl.Gl, p: webgl.Program, tri: webgl.Buffer, angle: float) {
    let size = gl.resize()
    let aspect = float(size[0]) / float(size[1])
    let model = webgl.multiply(webgl.translate(0.0, 0.0, -3.0), webgl.rotate_y(angle))
    gl.clear(0.02, 0.02, 0.05, 1.0)
    gl.use(p)
    gl.attribute(p, "pos", tri, 3)
    gl.uniform(p, "mvp", webgl.multiply(webgl.perspective(0.9, aspect, 0.1, 100.0), model))
    gl.draw("triangles", 3)
}

component Spin() {
    state angle = 0.0
    on mount {
        let gl = webgl.open("scene").unwrap()
        let p = gl.program(vertex(), fragment()).unwrap()
        let tri = gl.buffer([0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0, -1.0, 0.0])
        web.frame(fn(dt: float) -> bool {
            angle = angle + dt
            draw(gl, p, tri, angle)
            return true
        })
    }
    view { <canvas id="scene" class="w-full h-96"></canvas> }
}
```

- `webgl.open(id)` finds the canvas by its id, so call it in `on mount`, once the canvas is on the page. It returns
  an error when there is no such canvas or the browser has no WebGL 2.
- `gl.program(vertex, fragment)` compiles GLSL ES 3.00 shaders and returns the compiler's or linker's message as
  the error. `gl.buffer` holds vertex data as 32-bit floats and `gl.indices` holds 16-bit indices for
  `draw_indexed`.
- `gl.resize()` sizes the drawing to the canvas's size on screen times the display's pixel ratio, sets the viewport
  and returns `[width, height]`; call it each frame so the canvas follows the layout.
- `gl.uniform` takes 1 to 4 floats or 16 for a `mat4`. Matrices are 16 floats in column-major order, as GLSL takes
  them: `identity`, `perspective`, `translate`, `scale`, `rotate_x`, `rotate_y`, `rotate_z` and `multiply(a, b)`
  (b first, then a).
- Each frame renders the component again, as any `web.frame` step does, so keep the canvas in a small component of
  its own and the rest of the page in others.
- `gl.blend(mode)` sets how drawing mixes with what is already there: `"off"`, `"alpha"` (over, by the fragment's
  alpha) or `"add"` (light adds up, for glows).

### Motion, media queries and visibility

```
component Field() {
    state on_screen = true
    on mount {
        web.on_visible("field", fn(v: bool) { on_screen = v })
        if web.reduced_motion() { draw_once() } else { web.frame(fn(dt: float) -> bool { return step(dt) }) }
    }
    view { <canvas id="field" aria-hidden="true"></canvas> }
}
```

- `web.matches(query)` says whether a CSS media query matches now, such as `"(prefers-color-scheme: dark)"` or
  `"(min-width: 900px)"`; it is false where the browser cannot tell.
- `web.reduced_motion()` is `web.matches("(prefers-reduced-motion: reduce)")`: the person asked their system for less
  motion, so an animation should stop or hold one still frame.
- `web.on_visible(id, seen)` calls `seen(true)` when the element with that id comes on screen and `seen(false)` when
  it leaves, through the browser's IntersectionObserver, so drawing nobody can see can pause. Call it in
  `on mount`. Where the browser cannot tell, `seen(true)` is called once.

### Focus and dialogs

- `web.focus(id)` moves keyboard focus to the element with that id once the page has drawn the change under way, so a
  handler can open a menu and focus its first control in one step.
- `web.lock_scroll(on)` stops the page behind a dialog or drawer from scrolling while it is open, and lets it scroll
  again with `false`.

### Drawing with WebGPU

`std.webgpu` draws on a `<canvas>` with WebGPU and WGSL shaders. Opening the GPU takes a moment, so `open` calls a
function with the result:

```
import std.web
import std.webgpu

fn shader() -> str {
    return "struct U { t: f32 }\n@group(0) @binding(0) var<uniform> u: U;\nstruct V { @builtin(position) p: vec4f, @location(0) c: vec3f }\n@vertex fn vs(@location(0) pos: vec3f, @location(1) color: vec3f) -> V {\n  let s = sin(u.t); let c = cos(u.t);\n  return V(vec4f(pos.x * c - pos.y * s, pos.x * s + pos.y * c, pos.z, 1.0), color);\n}\n@fragment fn fs(v: V) -> @location(0) vec4f { return vec4f(v.c, 1.0); }\n"
}

component Triangle() {
    state t = 0.0
    state problem = ""
    on mount {
        webgpu.open("scene", fn(r: Result<webgpu.Gpu, str>) {
            match r {
                Ok(gpu) => {
                    let p = gpu.pipeline(shader(), "vs", "fs", [3, 3])
                    let verts = gpu.vertices([0.0, 0.7, 0.0, 1.0, 0.3, 0.3, -0.6, -0.5, 0.0, 0.3, 1.0, 0.3, 0.6, -0.5, 0.0, 0.3, 0.3, 1.0])
                    let u = gpu.uniforms([0.0])
                    web.frame(fn(dt: float) -> bool {
                        t = t + dt
                        let _ = gpu.resize()
                        gpu.write(u, [t])
                        gpu.draw_with(p, verts, u, 3, [0.02, 0.02, 0.05, 1.0])
                        return true
                    })
                }
                Err(e) => { problem = e }
            }
        })
    }
    view { <canvas id="scene" class="w-full h-96"></canvas><p>{problem}</p> }
}
```

- `webgpu.open(id, done)` gives an error when there is no such canvas, the browser has no WebGPU, or the machine
  has no adapter, so a page can show a message or fall back to `std.webgl`.
- `gpu.pipeline(wgsl, vertex, fragment, sizes)` reads one vertex buffer of floats whose attributes sit side by side
  at locations 0, 1, ... with the given sizes (`[3, 3]` for a position and a color), and draws triangle lists.
- `gpu.vertices(data)` and `gpu.uniforms(data)` make buffers of 32-bit floats; `gpu.write` changes one. A uniform
  buffer is bound at `@group(0) @binding(0)` by `draw_with`; `draw` has none.
- `gpu.resize()` sizes the drawing to the canvas on screen times the pixel ratio. WebGPU reports a shader that does
  not compile, or another mistake, later and on its own, so `gpu.error()` returns the last one.

Styling and `extern component` are in the self-hosted compiler only (`compiler/css.nls`); with
`NEURALESE_COMPILER=python` a `style` or `theme` block or an `extern component` is a syntax error.

## Requests to a server

`std.web` sends requests from the page and calls a function with the answer. Called from a component, that function
renders the component again when it returns, like an event handler:

```
import std.web
import std.json

component Posts() {
    state posts: [str] = []
    state problem = ""
    on mount {
        web.get("/api/posts", fn(r: web.Response) {
            if r.ok() { posts = titles(r.body) } else { problem = r.problem() }
        })
    }
    view { ... }
}
```

| Function | Sends |
|---|---|
| `web.get(url, done)` | GET |
| `web.post_json(url, body, done)` | POST with `content-type: application/json` |
| `web.request(method, url, headers, body, done)` | any method, with headers written `"name: value"` |

A `Response` has `status`, `body` (UTF-8 text, as every `str`) and `error`, the reason when no answer came (the
network, a refused origin), with status 0. `r.ok()` is true for 200 to 299, and `r.problem()` says what went wrong in
words. The page's Content-Security-Policy lets it send requests only to its own origin; a site block's `connect`
setting adds others (`connect = "https://api.example.com"`, several separated by spaces), and that server must send
CORS headers as for any page. `std.web` is for web programs; a native program uses `std.http`.

## Output and panics

`print` writes to the browser console. A panic writes its message with the file and line to the console as an error
and stops the event that caused it; the page stays as it was.

## What it does not do yet

- `fn main`: a web program starts at `App` or its pages, so a file with both is an error. A file can still import
  modules with ordinary functions.
- From stage 3: a theme in its own `theme.nls` file shared by a project, and a separate stylesheet per page with
  shared rules in a common file (the pages of a build share one stylesheet).
- The built-in components and images (stage 4) and languages (stage 5).
- Server functions and pages rendered on the server (stage 7), the PWA (stage 8).
- Threads and the modules that need the operating system, as on the [JavaScript target](js.md).

## Tests

The web target's tests are nltest cases in `tests/cases/web` (`build/nltest web`). A `web` step builds the program
with `neuralese build --web` as a development build (`NEURALESE_WEB_DEV=1`: React's development build, not minified,
so React's own warnings fail the case) and drives the page in jsdom with `tests/web/dom.mjs`: typing into fields,
clicking, pressing keys, submitting forms, moving between pages, answering requests, and fake WebGL and WebGPU
contexts that log every call. The npm packages for the tests are pinned in `tests/web/package-lock.json`;
`npm ci --prefix tests/web` installs them.
