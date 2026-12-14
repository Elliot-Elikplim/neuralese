# 0020. Tailwind CSS and React components (shadcn/ui) in web programs

Date: 2026-12-13. Status: accepted.

## Context

Stage 3 of decision 0006 gave web programs their own styling: a `theme` block of tokens and a `style` block in each
component, scoped and checked by the compiler (compiler/css.nls). On 13 December 2026 the owner asked for Tailwind
CSS as the styling layer instead of building all of CSS ourselves, the way React and Next.js programs use it, and for
shadcn/ui components to be usable, since they are built on Tailwind.

Components compile to React (jsgen.nls) and `build --web` bundles them with esbuild, so a Neuralese page is already
the kind of page Tailwind is made for. What was missing: a place for Tailwind's entry stylesheet, a build step that
runs Tailwind on the classes the page uses, and a way for the theme's tokens and dark mode to mean the same thing in
both.

## Decision

1. **The page stylesheet.** `app.css` next to `app.nls` (the program's name with `.css`) is the page's stylesheet,
   as `globals.css` is in a Next.js app. It goes first in the one `app.HASH.css` the build writes, before the theme
   and the components' styles. This is also the plain stylesheet stage 3 left for later (`import "./legacy.css"`).
2. **Tailwind when it is imported.** A stylesheet that imports `tailwindcss` is run through Tailwind's own command
   (`@tailwindcss/cli`, found in the same `node_modules` as React), with the generated module added as a source, so
   the sheet holds only the utilities the page uses. Tailwind stays an npm package the program's folder chooses the
   version of; the compiler downloads nothing.
3. **Unscoped classes.** A class in a component's markup with no rule in its style block is left as it is, for a
   Tailwind utility or a class from the page stylesheet. Before, it was an error. A rule whose classes no markup uses
   is still an error, and a class with a rule is still scoped.
4. **One theme.** The theme block is written as Tailwind's `@theme` too: `color.*`, `radius.*` and `shadow.*`
   tokens keep their names (`--color-surface` is both our variable and Tailwind's `bg-surface`), and the spacing
   scale sets `--spacing`. The theme's own sheet comes after Tailwind's layers, unlayered, so its dark values win in
   dark mode.
5. **One dark mode.** Tailwind's `dark:` variant is set to what the theme does: the system setting unless the root
   says `data-theme="light"`, or `data-theme="dark"`. A stylesheet that sets its own `@custom-variant dark` keeps it.

6. **extern component.** `extern component Button(variant: str, ..., children: View) from "@/components/ui/button"`
   declares a React component from npm or the project's own `.tsx` files, as decision 0006 section 8 planned. Its
   props are typed and limited to what crosses into JavaScript plainly: `str` (decoded to a JavaScript string),
   `int` (a number), `float`, `bool`, `View`, and functions of nothing, a `bool` or a `str`. Props are optional at
   the use, since the component has its own defaults; snake_case names become camelCase, events are written
   `on:click` as on elements, and `class`, `aria-*` and `data-*` pass through.

   Later, for 3D and motion: `from "module" as "motion.div"` takes a member of an export, `tag "mesh"` names an
   element the renderer knows (react-three-fiber's three.js objects, custom elements, whose attributes are
   kebab-case), props may also be lists, maps with `str` keys and structs of these (arrays and objects with camelCase
   keys in JavaScript), and callbacks may take an `int` or `float`. `extern fn name(...) from "module"` calls a
   JavaScript function the same way, returning nothing, `str`, `int`, `float` or `bool`.
7. **Bundling from the program's folder.** `build --web` runs esbuild in the program's folder, with the nearest
   `tsconfig.json` for path aliases such as shadcn/ui's `@/*`, so the project's components and `lib/utils.ts` are
   found as shadcn/ui lays them out. React and the other packages still come from the one `node_modules`.

## Options considered

- **Replace theme and style blocks with Tailwind.** They are merged and checked (tokens, property names, contrast);
  keeping them costs nothing, and a component can use either or both.
- **Import JavaScript functions as well.** Not needed for components; `extern fn` with JavaScript modules can come
  with the rest of interop (stage 10).
- **Turn style blocks into Tailwind classes.** More work and less readable output, for no gain over unlayered rules.
- **Run Tailwind in the browser (the Play CDN).** Needs an inline script and `'unsafe-eval'`, which the page's
  Content-Security-Policy forbids, and ships the whole engine.

## Consequences

- A misspelled class is no longer an error in a component with a style block; Tailwind does not check classes
  either. The checks on rules, tokens and properties stay.
- A prop of an extern component that does not exist on the React side is not caught: the declaration is the only
  check. TypeScript declarations for Neuralese components, and reading `.d.ts` files, are stage 10.
- Tests: tests/cases/web/web_tailwind.nlt and tests/cases/web/web_extern.nlt (first written as pytest files) (a shadcn/ui button and a
  project component in jsdom), with Tailwind 4.3.5 and shadcn/ui's packages pinned in tests/web/package.json.
