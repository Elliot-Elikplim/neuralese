# 0029. The showcase site

Date: 2026-12-14. Status: accepted.

## Context

The project wanted a public site, written in Neuralese, that shows what the language does today and is honest about
what has not run yet. The owner asked for something with motion and depth rather than a template, and the standards
set a budget for a content site: at most 100 KB of compressed script on first load and a largest paint within 2.5
seconds. The design was drawn in Stewdio and approved by the owner before it was built (docs/DESIGN.md). The brief
behind it, with the research, is site/BRIEF.md.

## Decision

- The site lives in `site/` and is one Neuralese web program (`site/site.nls`) with two modules: `field.nls`, the
  hero's moving picture, and `code.nls`, a small highlighter for code samples.
- The hero is a field of tiles computing a matrix product in 64 by 64 blocks, drawn with `std.webgl` and two shaders
  written in the program. No 3D library: three.js with a React renderer would add about 150 KB compressed and break the
  budget on its own. The field draws only while it is on screen, holds still when the visitor asks for reduced motion
  or reduced data, and stays a picture when WebGL 2 is missing. A caption under it says which of the three it is.
- The pictures shown before the script runs, and in place of WebGL, are SVGs drawn by a Neuralese program
  (`site/tools/poster.nls`) with the same maths as the shaders, at a fixed moment.
- Every claim carries where it was checked: "Ran on a GPU", "Tested on CPU" or "Not run on a GPU yet", from
  docs/STATUS.md, docs/performance.md and the decisions. No number appears that the repository does not record.
- The first version is dark only. A light palette is designed (site/BRIEF.md) but `std.web` has no way yet to set an
  attribute on the root element, which a theme switch needs.
- Fonts (Instrument Serif, IBM Plex Sans and Mono, all under the OFL) are served from the site itself, latin subsets
  only, so no request leaves the site's own address. Its content security policy allows only the site's own files.
- The site is served by Vercel as static files on the free plan. The built output is pushed to the `site-dist` branch
  and deployed from there; the Vercel project skips every other branch, so pushes to `main` and work branches never
  deploy. `site/public/vercel.json` sets the security headers and long caching for the hashed script and the fonts.

## Consequences

- Five inner pages (language, GPU, training, web, status) share one layout in `site/pages.nls`: a head, a strip of
  what ran where, a list of the page's sections that follows the one on screen, and links to the pages before and
  after. Each page's facts are written beside the decision or document they come from.
- The page has no server-rendered HTML: the copy appears when the script runs. Rendering pages at build time is a
  compiler feature for later and would help the first paint and search engines.
- `tests/site/test_site.py` builds the site and checks the script budget, the menu drawer, the field's three states and every inner page
  in jsdom. The shaders themselves have not been checked by a GPU in a test; jsdom only records the calls.
