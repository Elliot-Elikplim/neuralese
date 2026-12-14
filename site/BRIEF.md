# The Neuralese site: design brief

Written 14 December 2026, before any interface code, as `DESIGN_STANDARD.md` section 2 asks. The design itself is in
Stewdio (see [docs/DESIGN.md](../docs/DESIGN.md)); the code follows it once the owner approves it.

## What the site is for

The site presents Neuralese: a compiled language that writes GPU kernels, trains a model without PyTorch, and builds
its own web pages and server. It is also the proof of the last claim, since every page is written in Neuralese,
compiled by `nlsc` and served by `std.http`.

## Who reads it, where, on what

- **ML systems and GPU engineers** on a laptop or desktop, deciding whether this is serious. They read code, check
  numbers and leave at the first claim they cannot verify.
- **Language and compiler people** curious about a self-hosting compiler that also targets PTX and the browser.
- **People who see a link on LinkedIn or X**, on a phone, for 20 seconds. The first screen has to say what this is
  and show it moving, with no loader.

## Personality

Exact, unhurried, candid. Every number has a date and a place it was measured; anything not yet run on a GPU says so.

## What the research showed

| Site | What makes it work | What we take | What we leave |
|---|---|---|---|
| edwinprovencal.com (the owner's reference) | Editorial serif display on deep navy, thin line field over the hero, a three-part tagline, numbered story steps, proof as citations with dates and sources, one warm accent for the main action | Editorial type scale, numbered sequences, proof written as citations, one warm accent | Photography (we have no product photos; the product is code and computation) |
| oryzo.ai (Lusion) | One hard 3D idea (a single object) pushed all the way, camera moved through depth on scroll, playful copy | Commit to one visual idea and reuse it; motion with weight | A full-screen preloader: the page is a blank colour until the WebGL loads, which fails our first-load budget |
| zed.dev | The product's own UI is the hero; engineering-grid hairlines; serif italic headline over mono labels; claims answered with benchmark numbers in place | Real code on the first screen, hairline grid, mono for labels and numbers | Logo walls (we have no users to show, and fake logos are banned) |
| mojolang.org | Each capability shown as a short heading, one sentence and a real code sample; an honest phased roadmap | Capability, sentence, code; roadmap with real states | Claims with no numbers behind them |
| Shopify Editions, Cartier (Immersive Garden) | Each section is a staged beat that advances one story | Sections as beats: kernel, cluster, model, page | Long scroll-jacked sequences that block reading |

Award-level 3D sites reach their effect with pre-computed work, budgets per scene and a fallback for weak devices
(Lusion bakes simulations offline; IVRESS ships WebGPU with a WebGL fallback). The same discipline applies here.

## Direction: 3D or not

**A real-time WebGL scene, drawn by Neuralese itself, and no 3D library.**

The signature is **the tile field**: a plane of 64 by 64 tiles, seen in perspective, that computes a tiled matrix
product the way `lib/std/gpu.nls` does it (decision 0016). Strips of A and B slide along rows and columns, each tile
of C brightens as its sum builds up, and finished tiles cool. It is the actual algorithm, not decoration, and a
caption says so. The same field comes back later as four ranks exchanging tiles, the all-to-all of decision 0013.

Why this and not three.js with react-three-fiber:

1. **Weight.** A Neuralese page already ships React and the runtime, about 68 KB gzipped (docs/reference/web.md).
   three.js and react-three-fiber add roughly 150 KB more, so the first load would break the 100 KB budget for
   content sites (`EXPERIENCE_STANDARD.md` section 1.2). A shader on one plane costs a few KB.
2. **The point of the site.** The owner wants Neuralese to stand on its own. A scene whose shaders are compiled and
   driven by `std.webgl` from Neuralese shows the language drawing on the GPU in the browser, as it does on CUDA.
3. **One idea, done fully.** The research says the strongest 3D sites commit to one object or world. Ours is the
   computation the language exists for.

It is genuinely three-dimensional: a perspective camera over a tilted plane, raised tiles, depth falloff, and a
camera that settles as the page scrolls. It degrades in steps: no WebGL, reduced motion or Save-Data show the same
field as a still SVG drawn at build time, so the first screen never waits on the GPU.

## Sitemap

| Address | Page | Holds |
|---|---|---|
| `/` | Home | The tile field and the claim; what runs today; one beat each for kernels, many GPUs, training, the web; status; next steps |
| `/language` | Language | The language tour: types, generics, traits, memory, modules, threads and tasks, packages, the self-hosting compiler |
| `/gpu` | GPU | `@kernel` to PTX, the driver with no toolkit, the own matrix product, streams and graphs, vendor-neutral rule |
| `/training` | Training | Autograd in the kernel language, collectives and transports, a sharded transformer trained step for step |
| `/web` | Web and server | Components, styling, WebGL, the HTTP server and its measured numbers, how this site is built |
| `/status` | Status | What has run where (CPU, owner's GPU, not yet), the ordered next steps, the roadmap |
| any other | Not found | A short page with the five links |

Navigation: top bar on desktop and tablet with the five pages; a hamburger that opens a full-height drawer on phones.
No sign-in, forms or destructive actions exist, so the confirmation rules have nothing to apply to.

## Tokens

- **Type.** Instrument Serif for display (editorial, as in the owner's reference, and narrow enough for long words on
  a 320 px phone); IBM Plex Sans for text; IBM Plex Mono for code, labels and every number (tabular figures). Plex
  was drawn for engineering documentation, which is what most of this site is. All three are open-licensed (OFL)
  and self-hosted, since the page's Content-Security-Policy allows fonts from its own origin only.
- **Scale.** 1.25 ratio from 16 px text: 13, 16, 20, 25, 31, 39, 49, 61, 76, 95. Display sizes are fluid with
  `clamp()` between the phone and desktop values.
- **Colour, dark (default).** Oxide `#0F1514` background, surface `#151D1B`, hairline `#26302E`, text `#E9E6DF`,
  muted `#9AA39F`, ember `#E2683C` (the one accent: heat, where work happens), verified `#7FB77E`, pending
  `#D9A441`. On the background: text 14.8:1, muted 7.1:1, ember 5.5:1, verified 7.9:1, pending 8.2:1 (WCAG 2.2).
- **Colour, light.** Paper `#F4F1EA`, surface `#ECE7DC`, hairline `#D5CEBF`, text `#141A19`, muted `#4F5856`,
  ember `#A8411A`, verified `#376D36`, pending `#7E5910`, each at least 4.5:1 on both paper and surface. Designed on its own, not inverted.
- **Space.** 4 px base: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128. Page margin 20 px on phones, 40 on tablets, 64 on
  desktop; content up to 1312 px; text up to 68 characters.
- **Radius.** 2 px for tags and code, 0 elsewhere. Lines carry the structure, not cards.
- **Motion.** 160 ms ease-out for state changes, 600 ms for the headline's first reveal; the field runs at the
  display's frame rate, pauses off screen and in hidden tabs, and stops under `prefers-reduced-motion`.
- **Breakpoints.** 640 (wide phone), 900 (tablet layout), 1200 (desktop layout).

## Evidence tags

Every claim carries one of three tags, so a reader knows what kind of fact it is:

- **Ran on a GPU**: run on the owner's RTX 5060 Laptop GPU (today only `examples/gpu/saxpy.nls`).
- **Checked on CPU**: tested in the cloud, on the CPU path or against the stand-in driver.
- **Not run yet**: built and tested, waiting for real hardware.

## Performance and access targets

LCP 2.5 s or less on a mid-range phone, CLS under 0.1, first-load JavaScript within the content-site budget with the
WebGL module loaded after the first paint, fonts subset to Latin, contrast AA or better in both themes, full keyboard
use with visible focus, the field hidden from screen readers with its caption as text, no horizontal scroll from
320 px.

## What the language needs for this

Found while planning; each is a small change in Neuralese, made in its own pull request:

1. `std.web` media queries, for `prefers-reduced-motion`, `prefers-color-scheme` and Save-Data.
2. Knowing when an element is on screen (IntersectionObserver), to pause the field off screen.
3. Pointer position in events, so the field can answer the pointer.
4. Scroll position, for the camera.
5. Pages rendered to HTML at build time, so the first paint does not wait for the script. This is a larger change
   to `nlsc build-web`, which the porting agent owns.
