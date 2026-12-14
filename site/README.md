# The Neuralese site

The public site, written in Neuralese. Design and reasons: [BRIEF.md](BRIEF.md), [docs/DESIGN.md](../docs/DESIGN.md)
and decision [0029](../docs/decisions/0029-showcase-site.md).

| File | What it holds |
|---|---|
| `site.nls` | The routes, the menu and every section of the home page |
| `pages.nls` | The five inner pages and the layout they share |
| `field.nls` | The hero's field of tiles, drawn with `std.webgl` |
| `code.nls` | The highlighter for code samples |
| `site.css` | Tailwind, the fonts and the site's own classes |
| `tools/poster.nls` | Draws `public/field-poster-*.svg`, the field as a picture |
| `public/` | Fonts, posters, the link preview, the favicon and `vercel.json` |

## Build

```sh
cd site
neuralese build --web site.nls -o dist
```

The build needs the web packages (esbuild, React, Tailwind); point `NEURALESE_WEB_MODULES` at a `node_modules` that
has them, such as `tests/web/node_modules`. After changing the field's maths, draw the posters again:

```sh
neuralese run tools/poster.nls public
```

## Test

```sh
python3 -m pytest tests/site
```

## Deploy

Vercel serves `dist/` from the `site-dist` branch, which holds only built files. Build, copy `dist/` over that branch's
files, commit and push, then deploy that commit to production. The Vercel project skips every other branch.
