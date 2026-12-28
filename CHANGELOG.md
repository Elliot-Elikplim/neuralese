# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/).

## Unreleased

### Added

- The compiler runs on Node.js (decision 0045): `nlsc node` compiles a program to JavaScript for Node.js with std.fs,
  std.os, std.io and std.bits (`runtime/nls_node.js`), and the compiler compiled this way runs `check`, `c`, `js`,
  `web`, `build --web`, `run --js`, `new` and `lint` with no C compiler. The npm package carries it, so
  `npx neuralese web` and `npx neuralese build --web` work on Windows and macOS without WSL, and the web commands
  need no download on Linux either. CI runs the package on Windows and macOS.
- std.os: `exec(argv, env, dir, input)` and `exec_call(argv, env, dir)` run a program without a shell, and
  `platform()` names the system. The web build runs esbuild and Tailwind with them and no longer needs a POSIX shell,
  `gzip` or `find`.

### Fixed

- The compiler ran out of stack and crashed on very deeply nested code and very long chains of operators. Past about
  500 brackets inside each other, or 1,000 operators in one chain, it now stops with an error and the line.

## [0.1.0] - 2026-12-14

The first release. Downloads for Linux on x86_64 come with each release, and the package is on PyPI
(`pip install neuralese`, or `neuralese[cuda]` with NVIDIA's cuBLAS and NCCL).

### Added

- The first public snapshot. Work on one training architecture moved to its own repository, with the selective scan
  that std.nn had for it; a gated linear recurrence (`examples/kernels/gated_rnn.nls`) takes its place in the tests
  and benchmarks.
- std.kplan runs products rounded to bf16 on tensor cores (`gpu.matmul_bf16`) on GPUs of compute capability 8.0 or
  later, for bf16 training programs; `NLS_KPLAN_BF16=0` turns that off and `p.summary()` counts them. Not run on a GPU
  yet.
- `nlsc lint` and `neuralese lint` (decision 0040): checks `.nls` sources for tabs in indentation, trailing
  whitespace, missing or extra line breaks at the end, unused and repeated imports, and em dashes, with ruff's codes
  where they mean the same. `make lint` runs it on the repository before ruff.
- The NLZ reference interpreter in Neuralese (decision 0039): `neuralese run kernel.nls --interp` runs the program
  one instruction at a time on the tensor runtime, with any shapes and without Python or NumPy. It agrees with the
  native backend on the example kernels (`tests/cases/kernels/interp.nlt`).
- The `neuralese` command without Python (decision 0038): `bin/neuralese` is a shell launcher that runs from a
  checkout or an installation, and `make install PREFIX=...` installs the command, the compiler, the standard library
  and the runtime with only a C compiler and `sh`. nltest replaces `$NLSC` in a step's arguments and environment.
- The compiler is built without Python (decision 0034): `bootstrap/nlsc.c` is `nlsc` as C, made by `nlsc`, and
  `bootstrap/build.sh` turns it and today's `compiler/*.nls` into the compiler with only a C compiler. `make nlsc`
  builds `build/nlsc`, `make seed` refreshes the seed (only with C that rebuilds itself the same), and the
  `neuralese` command and the tests build theirs the same way (`NEURALESE_NLSC` names one already built).
- std.pg: channel binding (SCRAM-SHA-256-PLUS) over TLS when the server offers it, and the URL setting
  `channel_binding`, which Neon's connection strings carry.
- std.kplan launches fewer kernels (decision 0036): elementwise operations over the same shape run as one launch of an
  interpreter kernel, reshapes are views, fills of a number are made at load, and on a GPU a loop's passes are
  replayed as CUDA graphs on the plan's own stream, in pieces between the collectives. A transformer's training step went from
  2474 launches to 813, with the same losses bit for bit. `NLS_KPLAN_FUSE=0` and `NLS_KPLAN_GRAPHS=0` turn the parts
  off, `kplan.load_with` and `kplan.Opts` choose directly and `p.summary()` counts. Not run on a real GPU yet.
- The showcase site's five inner pages, language, GPU, training, web and status (`site/pages.nls`), in one layout
  with a contents list that follows the section on screen. The menu now opens them.
- nltest runs a server for a case: the `serve:` header starts a command such as `$NLSC neuralese dev app.nls --port
  $PORT` before the steps and stops it after them, and the steps reach it on `NLTEST_PORT`. The `neuralese dev`
  tests moved from pytest to `tests/cases/selfhost/dev.nlt`.
- Conversions between `f32`, `f64`, `i32`, `i64`, `f16`, `bf16`, `f8e4m3` and `f8e5m2` on GPU tensors (decision
  0041): `.bf16()`, `.f32()` and the rest run as one kernel on the device with the CPU's results bit for bit,
  rounding once, and the CPU's checks and messages for values that do not fit an integer type. A conversion to a
  tensor's own type returns the tensor on any device. Not run on a GPU yet.
- Fused products for transformer layers in std.nn (decision 0032): `norm_matmul`, `norm_swiglu`, `swiglu_matmul`,
  `matmul_bias` and `matmul_add`, each one tensor-core kernel (plus a small one for the norm's row scales) with the
  same bits as the unfused steps, and `silu_mul_bf16`. std.gpu gains `empty_f32`, `empty_bf16` and `empty_f8e4m3`.
  Not run on a GPU yet; checked on the CPU path.
- An FP8 vocabulary head in std.nn (decision 0033): `quantize_e4m3` with a tensorwise scale, worked out on the
  device, and `fp8_matmul_t`, the scaled product of `f8e4m3` tensors to bf16, as
  `torch._scaled_mm` gives it. Not run on a GPU yet.
- `a.matmul(b)` on GPU tensors of `f16`, `bf16`, `f8e4m3` and `f8e5m2` (decision 0031), with std.gpu's new
  tensor-core kernels `matmul_f16`, `matmul_bf16`, `matmul_f8e4m3` and `matmul_f8e5m2`: f32 sums, rounded once to the
  type. A program's kernels now get one PTX module per target, so tensor-core kernels, std.gpu's included, need
  compute capability 8.0 (8.9 for FP8) only when they are launched, and the rest still runs on older GPUs. Not run on
  a GPU yet; the kernels are checked on the CPU path.
- Tensor cores in kernels (decision 0030): `frag_a`, `frag_b` and `frag_bt` load pieces of shared `f16`, `bf16`,
  `f8e4m3` and `f8e5m2` arrays, `mma` multiplies them into `f32` accumulators from `frag_zero`, and `frag_store`
  stores those, rounded to the target's type. The checker refuses them where the threads of a warp could disagree on
  reaching them, a launch needs whole warps per block, and loads are checked for range and 16-byte rows. The PTX uses
  `ldmatrix` and `mma.sync` (sm_80, and sm_89 for FP8), and only such kernels ask for those GPUs. On the CPU path
  the sums are exact products added in k order. Not run on a GPU yet; the PTX is checked as text.
- `f16`, `bf16`, `f8e4m3` and `f8e5m2` tensors and shared arrays in kernels (decision 0035). Reading an element
  gives an `f32` and storing one rounds to the type, to nearest with ties to even, with the same bits as the CPU's
  `.f16()`, `.bf16()` and the rest, NaN, infinity, overflow and subnormals included (checked over random bit patterns
  and each type's edge values). The conversions are `@device` functions in `std.gpu`; the GPU loads and stores two-
  and one-byte elements, and shared arrays of these types start on 16 bytes for tensor-core loads. Not run on a GPU
  yet; the PTX is checked as text.
- `sum`, `mean`, `max` and `min` on the GPU (decision 0028), over every element or along an axis with `keep`, for
  `f32`, `f64`, `i32` and `i64` tensors. Each is one kernel with the elementwise expression it is called on, so
  `(x * x).mean(-1, true)` reads `x` once. Floats add in `f64` and integers in `i64`, with the CPU's messages for
  overflow, empty tensors and bad axes; NaN wins in `max` and `min` as on the CPU. A block per output combines in
  shared memory, or a thread per output for outer axes, and few outputs over long runs are split into parts combined
  by a second launch, with no atomics, so results are the same bits on every run. Not run on a GPU yet; the PTX is
  checked as text.
- The web target's tests moved from pytest to nltest cases in `tests/cases/web` (89 cases): web steps now check the
  build's output (`build: ` lines), the files it wrote (`--- built`) and the JavaScript module (`--- js-has`), build
  as a development build (`NEURALESE_WEB_DEV=1`, so React's warnings fail a case) and start the page from the HTML the
  build wrote.
- The showcase site in `site/` (decision 0029): a Neuralese web program whose hero is a field of tiles computing a
  matrix product, drawn with `std.webgl`, with SVG posters drawn by `site/tools/poster.nls` for the first paint and
  for browsers without WebGL 2. Every claim on it says where it was checked. Tests in `tests/site`.
- The site block's `preload` setting: the site's own fonts and images that the first screen needs, written into the
  head as `<link rel="preload">` so the browser fetches them alongside the script.
- `std.webgpu` for web programs: WebGPU on a `<canvas>` with WGSL render pipelines, vertex and uniform buffers,
  drawing each frame and resizing to the screen, opened with a callback since the browser opens the GPU in the
  background. Its tests are cases in `tests/cases/web/webgpu.nlt`, with a fake WebGPU in `tests/web/dom.mjs`.
- `extern fn ... from "module"` for web programs: call functions of npm packages or the project's own JavaScript
  (analytics, GSAP, smooth scrolling), with arguments and results converted, and `as "gsap.to"` for a member.
- nltest runs web programs: a `web` step builds the program with `neuralese build --web` and drives the page in
  jsdom with the case's `--- dom` steps, so web tests are cases too. The std.webgl tests moved to
  `tests/cases/web/webgl.nlt`.
- `std.pg`, a PostgreSQL client written in Neuralese (decision 0037): queries with their values sent apart through
  the extended protocol, SCRAM-SHA-256 sign-in with the server's proof checked, TLS with libpq's `sslmode`, errors
  with their SQLSTATE code that keep the connection usable, and a pool shared by tasks that drops connections a
  server restart ended. The notes API keeps its notes in PostgreSQL when `DATABASE_URL` is set, answering 503 while
  the database is down. `std.crypto` gains `pbkdf2`, `p256_private` and constant-time `p256_ecdh`, and `std.tls`
  accepts the secp256r1 group (after a HelloRetryRequest as a client; when listed as a server), which PostgreSQL 16
  and 17 require.
- std.random: `g.standard_normal()` and `g.normal(loc, scale)`, the same draws as NumPy's, bit for bit: its
  ziggurat with its own tables, so a NumPy program and a Neuralese one seeded the same way draw the same numbers.
- `log1p(x)`, the maths builtin: log(1 + x) without the rounding of 1 + x for small x.
- `std.web.matches`, `std.web.reduced_motion` and `std.web.on_visible` (media queries such as
  `prefers-reduced-motion`, and an IntersectionObserver to pause drawing off screen), `std.web.focus` and
  `std.web.lock_scroll` for menus and dialogs, and `Gl.blend` in `std.webgl` (`"off"`, `"alpha"`, `"add"`), for the
  site's WebGL field and its phone menu.
- A deployable back end: `examples/server/api.nls` (a notes API on `serve_with` with validation, cursor pagination,
  cors from `SITE_ORIGIN`, a health route and an `--check` command), `deploy/Dockerfile` (two stages, a 220 KB
  program run as an unprivileged user) and `docs/deploy.md` for Render and Railway, with load numbers.
  `bench/http`'s load tool takes `-path`.
- A TLS 1.3 server in `std.tls` (`tls.server`, `tls.server_config_files`) with X25519MLKEM768 first, a
  HelloRetryRequest that moves clients to it, ECDSA P-256 keys from SEC 1 or PKCS #8 PEM and ALPN; and
  `http.serve_tls` to serve https with it. The `std.http` client speaks https, reads replies by their length or
  chunked coding, skips interim replies, refuses replies over 64 MiB, and waits as a task on its socket.
- Kernel programs on the GPU (decision 0025): `neuralese plan kernel.nls` writes the program after the compiler's
  passes as JSON, and `std.kplan` runs it on a GPU, or on the CPU with the GPU's rules, with one general kernel per
  kind of operation, `Tensor.matmul` for products and std.dist for collectives. Every operation is checked against
  the C back end (`tests/cases/kplan/ops.nlt`) and the collectives on two and four ranks against NumPy. Not yet run
  on a real GPU.
- nltest, the test runner written in Neuralese (decision 0026, `tests/runner`): it runs the tests in `tests/cases` as
  plain-text cases (a program, its input, what it must print, exit with, panic with or fail to compile with) on every
  core, with pytest's selection (`-k`, ids, `--lf`, `-x`), JUnit XML and exit codes, line diffs of expected and actual
  output, exit codes named (a panic, a signal), and a timeout per case. `make test` runs only nltest, which also runs
  the tests still in Python, one pytest process per file, in the same pool (2,103 tests in 150 s, from 21 min 52 s with
  a warm cache). 448 tests moved from pytest, each checked to give the same outcome under both runners and to fail when
  its expectation is broken; `tests/selfhost/test_cases_samec.py` keeps comparing both compilers on every moved program.
  385 more moved as `nlsc=` steps: the lexer, parser, checker and resolver comparisons with the Python compiler. The
  tensor tests that compare with NumPy moved too, with NumPy's results stored and checked within the test's tolerance
  (`--- out-close`). The crypto and random tests that compared with hashlib, OpenSSL and NumPy moved the same way. Tests
  that looked at the Python compiler's C output or errors now check nlsc's.
- `build --web` writes `sitemap.xml` and `robots.txt` when the site block gives the site's `url`, unless `public/`
  has its own.
- `std.http`'s server closes connections idle for over a second once 90% of `max_connections` are open, so idle
  connections cannot keep new ones out, and checks header names and values in C: serving a response with the
  `hardened` headers is about 1.8 times as fast.
- `http.router()` in `std.http`: routes by method and path pattern (`/posts/:id`, a last `*`), 405 with `allow`,
  folders of files under a prefix, and `http.port(default)` for the `PORT` variable hosts set.
- `http.serve_with(cfg, handler)` and `http.config()` for running a server in production: timeouts for heads,
  bodies, idle connections and writes; a cap on open connections; a graceful stop on SIGTERM and SIGINT that lets
  requests in progress finish; a supervisor that starts crashed workers again; a JSON access log; `x-request-id` and
  `date` on every response; the client's address behind proxies (`req.remote`). Chunked request bodies and
  `expect: 100-continue` are handled, requests are read strictly (folded headers, both lengths, bad methods and
  versions are refused), and header values with line breaks are not sent. `app.cors(origins)` on a router and
  `http.hardened(resp, https_only)` for browsers. `http.request_for(method, target)` builds a request for tests.
- std.random: `g.standard_normal()` and `g.normal(loc, scale)`, the same draws as NumPy's, bit for bit: its
  ziggurat with its own tables, so a NumPy program and a Neuralese one seeded the same way draw the same numbers.
- `log1p(x)`, the maths builtin: log(1 + x) without the rounding of 1 + x for small x.
- std.kernels: a program runs a tensor kernel program natively. `kernels.compile_c(source)` builds the C that
  `neuralese c` writes into a cached shared library and opens it, and `k.run({name: tensor})` gives the outputs by
  name, with inputs broadcast to their shapes and the program's own stops returned as errors. Collectives run in
  std.dist's group, so each rank of `neuralese launch` exchanges with the others. The generated C now also exports
  `nls_main_v` and `nls_meta` for this.
- std.npy: NumPy's `.npy` files as tensors. `npy.read_f32` reads float, int and bool arrays in C or Fortran order,
  and `npy.write_f32` writes the same bytes as `np.save`.
- Tensors to and from raw bytes: `t.to_bytes()` and `Tensor.from_bytes(b, shape)` give and take the elements
  as NumPy's `tobytes()` and `frombuffer()` do, so a program can write tensors to a file and read them back
  (checkpoints).
- `std.random`: NumPy's default generator (PCG64 seeded through SeedSequence), bit for bit: `next_u64`, `next_u32`,
  `random`, `integers`, `permutation` and `shuffle` give the same numbers as `np.random.default_rng(seed)` call for
  call, so a Neuralese program can read data in the same order as a Python run with the same seed. Checked against
  NumPy for six seeds, ranges up to 64 bits and permutations up to 300 items, on the C and JavaScript builds.
- `std.webgl` for web programs: WebGL 2 on a `<canvas>` from Neuralese, with shader programs, vertex and index
  buffers, attributes, uniforms, drawing, resizing to the screen and column-major matrix helpers.
- 3D and motion for web programs: `extern component ... from "motion/react" as "motion.div"` takes a member of an
  export, `extern component Mesh(...) tag "mesh"` an element the renderer knows by name (react-three-fiber's
  three.js objects, custom elements), extern props can be lists, maps with `str` keys and structs, callbacks can
  take an `int` or `float`, and `web.frame(step)` runs a function before each frame the browser draws.
- `neuralese dev app.nls`: serves a web program, builds it again when a file next to it changes and has open pages
  load again, and shows the compiler's error on every page while it does not build.
- `http.file(root, path)` and `http.mime(path)` in `std.http`, to serve a folder such as a built site.
- `std.web` for web programs: `web.get`, `web.post_json` and `web.request` send requests from the page and call a
  function with the response, which renders the component again; a site block's `connect` setting allows other
  origins in the page's security policy.
- Pages for web programs: `page "/about" => About "About us"` declares a page, and `build --web` writes an
  index.html for each path (and 404.html for `page "*"`), all loading one script that shows the page for the address
  and follows links between pages without reloading, with the title, back and forward.
- The site block and public/ for web programs: `site { title = "...", description = "...", url = "...", image = "..." }`
  writes the page's title, description, Open Graph and Twitter card tags, canonical link, icon and theme color, and
  `build --web` copies `public/` next to the program (images, fonts, favicon, robots.txt) into the output.
- Tailwind CSS for web programs (decision 0020): `app.css` next to `app.nls` is the page's stylesheet, and when it
  imports `tailwindcss`, `build --web` runs Tailwind on it and ships only the utilities the page uses. The theme
  block becomes Tailwind's theme (`bg-surface`, `rounded-md`), `dark:` follows the theme's dark mode, and a class
  with no rule in a component's style block is left for Tailwind instead of being an error.
- `extern component` for web programs (decision 0020): React components from npm or the project's own `.tsx` files,
  such as shadcn/ui's, used in markup with typed props, events and `class`. `build --web` bundles from the program's
  folder with the nearest `tsconfig.json`, so shadcn/ui's `@/components/ui/...` paths work.
- The `neuralese` command in Neuralese: `compiler/cli.nls` (`nlsc neuralese ARGS...`) reads the command line and
  runs every command as cli.py did, with the same output, errors and exit codes; cli.py now hands every run to it
  and keeps only running a tensor kernel on NumPy arrays. `run` passes options after the file to the program. Package
  C files (`c-sources`) are compiled in by nlsc too, and `std.os` has `set_env`.
- Integer tensors and `op=` in elementwise GPU work (decision 0024): fused expressions take `i32` and `i64` tensors
  for `+ - * /`, unary `-`, `abs`, `relu`, `maximum`, `minimum` and `clamp`, with the CPU's checks and messages for
  overflow, division by zero and numbers that do not fit in an `i32`, at the operation's line. `x += y`, `-=`, `*=`
  and `/=` on a tensor are one kernel with `y`'s operations, for any target (a name, a field, a list element).
- `tanh`, `sin`, `cos` and `pow` on the GPU (decision 0021): kernels call `tanh(x)`, `sin(x)`, `cos(x)` and
  `pow(x, y)`, and fused elementwise expressions on GPU tensors take `.tanh()`, `.sin()`, `.cos()` and `.pow(p)`.
  They are `@device` functions in `std.gpu` for `f32` and `f64`, with C's special cases, the same bits on every GPU
  and on the CPU, and within 1.31 ulps (`tanh`), 0.79 (`sin`, `cos`) and 1.17 (`pow`) of the exact result. `sin` and
  `cos` reduce huge arguments exactly (Payne and Hanek, in integers); `pow` of an integer power from 2 to 64 is exact
  when the result fits. Not run on a GPU yet; the PTX is checked as text.
- Runtime code written in Neuralese (decision 0018): modules in `src/neuralese/runtime/nls/` are compiled by
  `nlsc rt` into a generated part of the runtime header they replace, and `make regen` writes it again after a
  change; a test fails while the committed C is out of date. The first module, `str.nls`, holds `trim`, `split`,
  `chars` and `ord`, which were C. Against the C they replace: `trim` 2.2 times as fast, `split` 10% faster,
  `chars` 27% faster, `ord` the same. Then quoting a str or bytes for printing and `replace`: printing strings
  1.1 to 2.4 times as fast, bytes 1.6 to 1.8 times, `replace` 6% to 18% faster. Then std.json's scanners for
  literals and numbers, in `lib/std/json.nls`: reading a JSON tree 5% faster, typed reads the same. Then the
  hashes maps use for str and int keys, at the same speed (decision 0019), and `int(str)`, now 35% faster,
  and `chr`. Then looking keys up in maps, at the same speed. Then the tensor views that copy nothing
  (`permute`, `transpose`, `t`, `slice`, `select`, `unsqueeze`, `squeeze`, `expand`), in a second module,
  `tensor.nls`: `unsqueeze` twice as fast, the rest about the same. Then printing tensors and
  their facts (`shape`, `dtype`, `device`, ...): `dtype` and `device` three times as fast, the rest the same.
  Then `equal` and `allclose`: `equal` on integers 2.4 times as fast, the rest the same.
  Then `max`, `min`, `argmax` and `mean` over every element: 14% to 26% less time, `mean` the same.
  Then the reductions along one axis and `cumsum`, `cumprod`, `cummax` and `cummin`: the same speed.
  Then `reshape`, `view` and `flatten`: 5% to 32% less time.
  Then `zeros`, `ones`, `full`, `arange`, `linspace` and `eye`: the same speed, a long `linspace` 13% less time.
- Elementwise arithmetic on GPU tensors (decision 0017): `+ - * /`, unary `-`, `abs`, `relu`, `sqrt`, `exp`,
  `log`, `sigmoid`, `maximum`, `minimum` and `clamp` on `f32` and `f64` tensors, with numbers and broadcasting. Each
  expression of them is one generated kernel, reading every operand once and writing the result once, with four
  elements per load and store where the operands line up. Same bits as the CPU except `exp`, `log` and `sigmoid`;
  shape errors keep the CPU's message and line. `NLS_FUSE_CPU=1` runs the kernels on CPU tensors for testing, and
  `bench/elementwise/run.py` measures the bandwidth on a GPU. Not measured on a GPU yet.
- Our own matrix product on the GPU, to match and beat cuBLAS (decision 0016): `gpu.matmul_f32` and
  `gpu.matmul_f64` work in 64 x 64 tiles in shared memory, each thread 4 x 4 of them, and are what `t.matmul` runs
  when cuBLAS is not found or `NLS_CUBLAS=off`. Kernels have `fma(a, b, c)`, rounded once, the same on the GPU and the
  CPU. `bench/gemm/run.py` times them against cuBLAS. Checked bit for bit on the CPU path; not
  measured on a GPU yet. FP8 is now planned on our own tensor-core kernels, not cuBLASLt.
- The project commands in Neuralese: `compiler/project.nls` (`nlsc project`) resolves, fetches, locks, vendors and
  lists a project's packages as project.py did, with the same lock file and errors. `neuralese fetch`, `tree`,
  `vendor`, `add`, `remove`, `test` and every build inside a project use it whenever the self-hosted compiler is
  available; the Python package modules stay as the reference.
- Styling for web programs (stage 3 of decision 0006): a `theme` block of design tokens with dark values, and a
  `style` block in each component, scoped by the compiler and checked against a table of CSS properties and the
  theme. `neuralese build --web` writes one static stylesheet with dark mode (system setting or `data-theme`),
  breakpoints, container queries and reduced motion, links it with an integrity value, and notes `raw` values and
  text and background pairs below WCAG AA contrast. `style:name={value}` sets a CSS custom property as the page runs.
  Self-hosted compiler only (`compiler/css.nls`); see docs/reference/web.md.
- The web build in Neuralese: `compiler/webbuild.nls` (`nlsc build-web`) bundles a web program with esbuild and
  writes the hashed script and index.html with its Content-Security-Policy, the same files web.py wrote, byte for
  byte. `neuralese build --web` uses it for every program the self-hosted compiler takes.
- Streams, events and CUDA graphs in `std.gpu`: `gpu.stream`, `gpu.on(s, work)`, `s.record(e)` and `s.wait(e)`,
  `e.ms_since(start)`, and `gpu.capture(s, work)` with `g.replay()`. Kernels, `matmul` (cuBLAS too) and the NCCL
  collectives go on the current stream. A graph keeps the tensors it uses until it is released, and steps a graph
  cannot hold stop the program with a message. `gpu.zeros_like_f32` and `gpu.copy_f32` make and refill a graph's
  tensors; `std.nn` makes its results with `zeros_like`, on the GPU. Tested against a stand-in driver that queues
  work per stream and replays graphs; not run on a GPU yet. Design in docs/decisions/0015.
- Gradients in the tensor kernel language: `gW, gb = grad(loss, W, b)` writes the backward pass as ordinary NLZ
  operations at compile time (compiler/kgrad.nls), for every base operation including `scan`, `gather` and batched
  `matmul`, so it runs on the C backend and the interpreter alike. Checked against finite differences in float64.
  Design in docs/decisions/0014-kernel-gradients.md.
- Kernel features for real models: shared arrays (`let tile: Shared<f32> = shared(256)`) and `barrier()`,
  `@device` functions that kernels call, `exp` and `log` (within 1.1 ulps, written in Neuralese in `std.gpu`), and
  the bit casts in kernels. A launch whose tensors are on the CPU runs the kernel on the CPU with the GPU's rules.
  `std.nn` has forward layers: RMSNorm, SwiGLU, RoPE, softmax and causal attention. Design in
  docs/decisions/0014-kernel-features.md. `reshape` and `view` work on GPU tensors.
- Collectives across processes: `std.dist` (all_to_all for 10 element types, all_reduce with sum, max and min for 6,
  all_gather_str, barrier) with every call checked to be the same on every rank. CPU tensors go through shared
  memory, tested at 2, 4 and 8 ranks against NumPy; GPU tensors go through NCCL, opened at run time, as a stopgap
  until our own GPU transport. `nlsc launch N FILE` and `neuralese launch -n N FILE` start one process per rank in
  place of torchrun (`std.launch`, on the new `os.spawn`, `os.wait_any` and `os.kill`). Design and the plan for
  our own transports (PCIe, NVLink, InfiniBand, RoCE, TCP) in docs/decisions/0013.
- Collectives in the kernel language: `all_to_all(x, axis=)`, `all_reduce_sum(x)` and `sum_values(x)` run through
  `std.dist` in compiled kernels, so the gradient compiler can differentiate them. Run with
  `neuralese launch -n N python3 script.py`; a program alone is a group of one.
- Low precision in the kernel language: `bf16`, `fp8_e4m3` and `fp8_e5m2` round as PyTorch does (FP8 with one
  scale per tensor), and `grad_bf16` and `grad_fp8_e5m2` round the gradient instead of the value. With them an
  FP8 vocabulary head and its custom backward are ordinary kernel code, equal bit for bit to PyTorch's on CPU.
- `grad` goes through the kernel-language collectives: the backward of `all_to_all` is `all_to_all` along the same
  axis, of `all_reduce_sum` is `all_reduce_sum`, and of `sum_values` is the gradient as it is (docs/decisions/0014).
- Our own GPU transports for `std.dist`, in place of NCCL where it is missing: `p2p` shares GPU memory between the
  ranks of a machine and copies GPU to GPU (NVLink or PCIe), combining all_reduce in rank order with new reduce
  kernels in `std.gpu`, so results match the CPU bit for bit; `staged` goes through the CPU and works on WSL.
  `NLS_DIST_GPU` picks `auto`, `p2p`, `staged` or `nccl`.
- `std.dist` moves large messages in pieces of `NLS_DIST_CHUNK` bytes (4 MiB by default) in its own transports, with
  two pieces in flight, so shared memory and GPU buffers stay bounded however large the tensor.
- `std.dist` over TCP, for groups on several machines: `NLS_DIST_ADDR` (rank 0's host:port) makes the ranks meet over
  TCP with one connection per pair, and CPU tensors go through the new `tcp` transport (pairwise all_to_all, all_reduce
  in rank order as on one machine). `nlsc launch N --nodes M --node K --addr HOST:PORT FILE` starts one machine's
  ranks (also `neuralese launch`, and `launch.run_nodes`).
- `std.dist` transports as plugins (decision 0013): any name in `NLS_DIST_TRANSPORT` other than `shm` and `tcp` is a
  shared library built against `nls_dist_plugin.h` (`NLS_DIST_PLUGIN`, or `libnls_dist_NAME.so`), opened at the first
  collective, for networks such as InfiniBand and RoCE. std.dist keeps the group and the call check; the plugin moves
  the bytes.
- GPU kernels: a function marked `@kernel` compiles to PTX in the self-hosted compiler and runs on an NVIDIA GPU
  through the driver library, opened when the program runs (no CUDA toolkit). `kernel.launch(blocks, threads, ...)`
  starts it, `t.to("cuda")` and `t.to("cpu")` move tensors, and `std.gpu` lists the GPUs. Integer overflow, division
  by zero and index checks work in kernels with the CPU's messages. `std.bits` gains `f64_bits` and `f32_bits`.
  Design in docs/decisions/0012.
- `a.matmul(b)` on GPU tensors (`f32`, `f64`, batched) through NVIDIA's cuBLAS, opened at run time from the system,
  `NLS_CUDA_LIBS` or a Python environment that has it. Without cuBLAS (or with `NLS_CUBLAS=off`) it runs on
  kernels written in Neuralese in `std.gpu`, which the compiler adds to every program that uses the GPU.
  `gpu.matmul_library()` says which; `examples/gpu/matmul.nls` checks a product against the CPU and times it.
- The tensor kernel language is compiled by the self-hosted compiler: `nlsc nlz FILE` lowers kernel source to NLZ
  and `nlsc kc FILE` writes the C (compiler/klang.nls, compiler/kc.nls). The `neuralese` kernel commands call it.
- `@derive(Eq, Ord)` before a struct or an enum writes its `Eq` and `Ord` impls from the fields or variants,
  including generic types and fields that are lists, maps or `Option`s. Attributes (`@name(args)`) go before
  structs, enums, fields and variants; derives read the ones meant for them. Design in docs/decisions/0008.
- `@derive(json.Encode, json.Decode)` writes typed JSON impls for structs (an object per value, with
  `@json("name")`, `@json(skip)` and `@json(default)` on fields, and `missing field` errors) and enums (serde's
  externally tagged form). `Decoder` gains `fail`, `missing` and `peek`, and `json.read` reads a value of a type the
  code cannot name. The JSON benchmark's typed path now uses the derive.
- The core language: structs, enums and `match`, methods, maps, generics, `Option` and `Result` with `?`, closures,
  modules and `extern fn`, compiled through C to native executables.
- The standard library: `std.strings`, `std.lists`, `std.fs`, `std.os` and `std.http` (server and client).
- The tensor kernel language with its C and CUDA back ends.
- A `neuralese` command installed by `pip install .`, with the standard library inside the package.
- Tests for `std.fs`, `std.os`, `std.http` and `std.strings`.
- Dual MIT and Apache 2.0 license.
- Traits: `trait`, `impl Trait for Type`, default methods, static methods called through a type parameter
  (`T.empty()`), supertraits (`trait Named: Eq`), bounds on functions, structs, enums and impls
  (`fn largest<T: Ord>`, `impl Show for Box<T: Show>`), traits for `int`, `float`, `bool` and `str`, and traits
  across modules with the rule that an impl lives in the module of the trait or of the type.
- Built-in traits `Eq`, `Ord`, `Num` and `Hash`. A struct or enum with `impl Eq` or `impl Ord` can be compared with
  `==`, `!=`, `<`, `>`, `<=` and `>=`, sorted with `std.lists.sorted` and found with `std.lists.contains`.
- `.eq(x)` and `.cmp(x)` on numbers and strings.
- `std.json`: parsing with line and column errors and a nesting limit, compact and indented writing, accessors and
  paths (`v.find("users.0.name")`), and deep equality.
- `std.time`: UTC dates, ISO 8601 parsing with offsets, formatting, calendar arithmetic, weekdays and durations.
- `std.path`: joining, splitting and normalizing paths, extensions and relative paths.
- `\u{...}` escapes in string literals.
- `let _ = value` can be written any number of times to drop a value.
- Bitwise operators `& | ^ ~ << >> >>>` on `int` and their compound assignments `&= |= ^= <<= >>= >>>=`, with
  shift counts checked (0 to 63) and precedence above comparisons.
- Hex, binary and octal integer literals (`0xff`, `0b1010`, `0o17`) that may use all 64 bits, and `_` between
  digits (`1_000_000`).
- `std.bits`: rotations, bit counts, arithmetic modulo 2^64, unsigned comparison and hex text.
- `std.crypto`: SHA-256, SHA-384 and SHA-512, HMAC and HKDF (HMAC and HKDF written in Neuralese).
- `std.crypto`: authenticated encryption with `Aead` (AES-128-GCM, AES-256-GCM, ChaCha20-Poly1305), using AES-NI and PCLMULQDQ on x86-64 when present.
- `std.crypto`: signature checks for Ed25519, ECDSA on P-256 and P-384, and RSA (PKCS#1 v1.5 and PSS), checked against the Wycheproof vectors.
- `std.base64`, `std.der` (a strict ASN.1 DER reader) and `std.x509`: certificate parsing, PEM, the system root bundle, chain checks and host names for TLS.
- `std.tls`: a TLS 1.3 client with the post-quantum hybrid key exchange X25519MLKEM768 by default and X25519 as a fallback, the three TLS 1.3 cipher suites, certificate and host name checks, ALPN, HelloRetryRequest and KeyUpdate. Checked byte for byte against the RFC 8448 traces and against Go 1.24 and OpenSSL 3.0 servers.
- The `bytes` type: a growable, shared buffer of raw bytes with `b"..."` literals and `\xNN` escapes, checked
  indexing, `for` loops, comparison, conversion from `str` and `[int]`, UTF-8 checked `.to_str()`, hex, search,
  slicing and editing, big- and little-endian integer fields of 1 to 8 bytes, and a constant-time `.ct_eq()`.
- `std.io`: buffered files (`open`, `create`, `append`) and the standard streams, with reads by chunk, exact length,
  line or to the end, writes of `bytes` and text, `seek`, `copy`, and flushing at exit, on `exit()` and on a panic.
- `std.crypto`: operating-system random bytes, SHA-3 and SHAKE (FIPS 202), checked against published vectors.
- `std.crypto`: X25519 key exchange (RFC 7748), refusing small-order public keys.
- `std.crypto`: ML-KEM-768 key encapsulation (FIPS 203), checked against the NIST ACVP vectors.
- `bench/json`: `std.json` against Python's `json` and Node's `JSON` on the same documents.
- Projects and packages: `neuralese.toml`, git (https) and path dependencies, minimal version selection,
  `neuralese.lock` with commits and file hashes, declared C sources, and the commands `new`, `add`, `remove`,
  `fetch`, `tree`, `vendor` and `test`. `check`, `build`, `run` and `c` with no file build the project's
  `src/main.nls`. See docs/reference/packages.md.
- Components and markup, stage 2 of decision 0006: `component` with props, `state`, `let`, functions, `on mount`,
  `on unmount`, `on change(name)` and a `view` of HTML-like markup with `{expression}`, `on:event` handlers, and
  `if` and `for` inside markup. The type checker checks elements, attributes, events, props and children, and
  components can be imported from other modules. See docs/reference/components.md.
- The web target: `neuralese build --web app.nls` compiles components to React, bundles the program with esbuild
  and writes a folder with one hashed script and an `index.html` whose Content-Security-Policy allows nothing
  inline and nothing from another origin. Text stays UTF-8 inside the program and is decoded at the page;
  `javascript:` and other script URLs in `href` and `src` become `about:blank`. Tests drive each program in jsdom.
  See docs/reference/web.md.
- A JavaScript target: `neuralese js prog.nls` writes one JavaScript file and `neuralese run --js` runs it with
  Node.js. Output, panics and exit codes match the native build, with exact 64-bit integers; every program test
  runs on both. Modules that need the operating system stop the compile with the module's name.
- Threads: `spawn(f)` starts a thread and returns a `Thread<T>`; `.join()` returns the thread's result and
  `.is_done()` tells whether it has ended. A spawned closure is copied for its thread with everything it captured
  (shared parts stay shared in the copy, cycles stay cycles), so threads never share a list, map or string and the
  rest of the runtime keeps counting references without atomic instructions. A panic in any thread stops the
  program; each `print` line is written whole. Programs without threads compile to the same code as before.
- `Channel<T>`, `Mutex<T>` and `Atomic` for threads: `channel()` and `channel(n)` (bounded channels need no lock),
  `send`, `recv`, `try_recv`, `close` and `for v in c`; `mutex(v)` with `with`, `update`, `get` and `set`, whose
  functions may not capture lists, maps, bytes or functions (checked when compiling); `atomic(n)` with `get`, `set`,
  `add`, `swap` and `compare_and_set`. Values sent or taken out of a `Mutex` are copies. `examples/workers.nls`.
- `bench/threads`: a parallel sum, a parallel segmented sieve, a string-heavy loop, a channel and a contended counter
  with 1, 2 and 4 threads, next to the same programs in Rust with `std::thread` when rustc is installed.
- `ThreadSanitizer` builds (`build(..., sanitize="thread")`); the thread tests run under it as well as under
  AddressSanitizer.
- `std.json` typed reading and writing: the traits `Encode` and `Decode`, an `Encoder` and a `Decoder` that go
  straight between JSON text and a type's fields with no `Json` tree in between, and `json.encode`, `json.decode`,
  `json.encode_list`, `json.decode_list`, `json.write_list` and `json.read_list`. `bench/json` measures it with
  `bench N typed`, against `serde_json` with a typed struct.
- A JavaScript target: `neuralese js prog.nls` writes one JavaScript file and `neuralese run --js` runs it with
  Node.js. Output, panics and exit codes match the native build, with exact 64-bit integers; every program test
  runs on both. Modules that need the operating system stop the compile with the module's name.
- The self-hosted compiler, stage 1: `compiler/`, the compiler written in Neuralese, starts with the lexer
  (`nlsc tokens FILE`). `tests/selfhost/compare.py` checks it against the Python lexer over every program the test
  suite compiles. Plan and bootstrap check in docs/decisions/0007-self-hosted-compiler.md.
- The self-hosted compiler, stage 2: the parser (`compiler/ast.nls`, `compiler/parser.nls`, `nlsc tree FILE`), which
  gives the same syntax tree and errors as the Python parser.
- The self-hosted compiler, stage 3: module loading and name resolution (`compiler/resolve.nls`,
  `nlsc resolved FILE PATH`), which gives the same merged program, names and errors as `resolve.py` for programs
  without project packages.
- The self-hosted compiler, stage 4: the type checker (`compiler/types.nls`, `compiler/tast.nls`,
  `compiler/check.nls`, `nlsc checked FILE PATH`), which gives the same types, typed tree and errors as
  `typecheck.py`.
- The self-hosted compiler, stage 5: the C emitter (`compiler/cgen.nls`, `nlsc c FILE PATH`), which gives the same
  C as `codegen.py`, byte for byte, on all 407 corpus programs without project packages. The bootstrap passes: the
  C that the Python compiler, `nlsc` built by Python and `nlsc` built by itself give for `compiler/main.nls` is
  identical (C1 = C2 = C3), and `tests/selfhost/test_cgen.py` checks it.
- The self-hosted compiler takes tasks, `Tensor<D>` (with the low precision types), std.data and data loaders, and
  `@derive`, so it gives the same C as the Python compiler for every program the test suite compiles apart from
  programs built with packages and programs with a component. `tests/selfhost/samec.py` checks this on every test
  run.
- `nlsc build FILE [-o OUT]` and `nlsc run FILE [ARGS...]`, with the same flags and cache as `neuralese build`.
- `neuralese c`, `build` and `run` use the self-hosted compiler for every program. It is built from
  `compiler/*.nls` the first time (about half a minute, once per version) and shipped in the wheel.
  `NEURALESE_COMPILER=python` picks the Python compiler.
- The self-hosted compiler type checks components and markup (props, state, lets, functions, handlers and the
  view) with the same typed tree and the same errors as the Python compiler, and `nlsc checked` prints them. For a
  program with a component, `nlsc c` gives the Python compiler's error (a component runs in the browser), so the
  both-compilers check in `tests/selfhost/samec.py` now covers these programs too. The React output for
  `build --web` still comes from the Python compiler.
- `neuralese check` type checks with the self-hosted compiler too (`nlsc check FILE PATH`), with the same errors.
- `neuralese js` and `run --js` take their JavaScript from the self-hosted compiler (`compiler/jsgen.nls`,
  `nlsc js FILE PATH`), which writes the same file as the Python compiler, and the same error when the JavaScript
  target cannot run a program. `tests/selfhost/samec.py` now compares the JavaScript of every program the tests run
  on Node as well as the C.
- `neuralese web` and `build --web` take the page's JavaScript module from the self-hosted compiler too (`nlsc web
  FILE PATH`, also in `compiler/jsgen.nls`), the same module codegen_web.py writes. The esbuild bundling and
  index.html stay in `web.py`. `tests/selfhost/samec.py` compares the module of every web test program.
- `os.call(cmd)` runs a shell command on the program's own input and output and returns its exit code, and
  `fs.touch(path)` sets a file's times to now. `nlsc run` uses them: a program's output appears as it is written,
  not when it ends, and a cache hit is marked as `neuralese build` marks it.
- The package tools start moving to Neuralese: `compiler/toml.nls` reads and writes the TOML of `neuralese.toml` and
  `neuralese.lock`, `compiler/semver.nls` reads versions and requirements, `compiler/manifest.nls` reads a
  manifest and adds, changes or removes one dependency line in it, `compiler/lockfile.nls` reads and writes the lock
  file, and `compiler/pkgsrc.nls` lists a repository's version tags, fetches a package into the shared cache and
  hashes its files, all with the errors of `src/neuralese/pkg`. `nlsc toml`, `semver`, `manifest`, `setdep`, `lock`,
  `relock` and `pkgsrc` run them, and `tests/selfhost/test_pkg.py` compares each with the Python package code. Where
  Python reads any size of number, these stop at 64 bits.
- `os.cwd()` (the working directory) and `fs.is_file(path)` (a regular file, following links).
- Tasks (decision 0009): `task(f)` starts a task on the current thread and returns a `Task<T>`; `t.await` waits for
  it and `t.is_done()` asks. `os.sleep_ms` inside a thread with tasks puts only the calling task to sleep. Tasks share
  values like ordinary code on one thread (no copies), and each thread runs its own. Each task has a 256 KiB stack that
  uses memory only for the pages touched and none until the task first runs; switching is a few lines of assembly on
  x86-64 and arm64, and AddressSanitizer and ThreadSanitizer are told about every switch.
- Tasks wait on channels and threads: `Channel.recv` on an empty channel, `Channel.send` on a full one and the new
  `thread.await` let the other tasks of the thread run, and any thread can wake them (through an eventfd that the
  thread sleeps on with epoll when all its tasks wait). While a task holds a `Mutex`, waiting holds up the thread.
- `bench/tasks`: starting, holding, switching and sleeping tasks, channels between tasks and between a task and a
  thread, next to Go goroutines. Peak memory is measured through a small launcher, so it no longer includes the size
  of the Python process that starts the program.
- `std.net`: TCP `listen`, `listen_shared`, `connect`, `accept`, `read`, `write` and `close`, with timeouts. A call
  that would block inside a task waits in the thread's scheduler (each socket is added once to the scheduler's epoll
  set, edge-triggered) and the thread's other tasks run; outside a task it blocks as before.
- `bench/http`: the HTTP server against Go net/http and Rust tokio for keep-alive requests, requests with 10,000
  idle connections open, and new connections per second, with a load generator written in Go.
- `os.cwd()` (the working directory) and `fs.is_file(path)` (a regular file, following links).
- The self-hosted compiler, stage 2: the parser (`compiler/ast.nls`, `compiler/parser.nls`, `nlsc tree FILE`), which
  gives the same syntax tree and errors as the Python parser.
- ECDSA P-256 signing in `std.crypto` (`ecdsa_public`, `ecdsa_sign`, `ecdsa_sign_rs`,
  `ecdsa_sign_deterministic`): constant-time arithmetic and RFC 6979 nonces with random bytes mixed in.
- `Tensor<D>` in programs (`f32`, `f64`, `i32`, `i64`): making (`zeros`, `from`, `arange`, `rand`...), views that share
  memory (`reshape`, `transpose`, `slice`, `select`, `expand`...), elementwise operators and functions with NumPy
  broadcasting, in-place updates, reductions over all elements or one axis, scans (`cumsum` and the others), checked
  integer arithmetic, and printing. The design is decision 0008.
- The self-hosted compiler, stage 2: the parser (`compiler/ast.nls`, `compiler/parser.nls`, `nlsc tree FILE`), which
  gives the same syntax tree and errors as the Python parser.
- The self-hosted compiler, stage 3: module loading and name resolution (`compiler/resolve.nls`,
  `nlsc resolved FILE PATH`), which gives the same merged program, names and errors as `resolve.py` for programs
  without project packages.
- The self-hosted compiler, stage 4: the type checker (`compiler/types.nls`, `compiler/tast.nls`,
  `compiler/check.nls`, `nlsc checked FILE PATH`), which gives the same types, typed tree and errors as
  `typecheck.py`.
- `os.cwd()` (the working directory) and `fs.is_file(path)` (a regular file, following links).
- Matrix products on tensors: `a @ b` and `.matmul(b)` with NumPy's rules (batches broadcast, 1-D sides). A packed,
  cache-blocked kernel with AVX-512, AVX2 and portable versions chosen at run time, worker threads for large products
  (`NLS_TENSOR_THREADS`), views read through their strides without a copy, and checked 64-bit sums for integers.
- Low precision tensor element types: `f16`, `bf16`, `f8e4m3`, `f8e5m2`, `f4e2m1`, `i8`, `u8` and `i4`, stored in their
  own width (4-bit types two to a byte) and computed in `f32` or `i64` with one rounding per result. Conversions
  are checked value for value against ml_dtypes.

### Changed

- Kernels that call `barrier()` on CPU tensors (decision 0044): a block's threads take turns on the launching
  thread, each on its own stack, and switch at barriers the way tasks switch, instead of one system thread per GPU
  thread. std.nn's RMSNorm on 256 rows went from 9.2 s to 23 ms.
- `tests/selfhost/test_default.py` is now `tests/cases/selfhost/default.nlt`: `bin/neuralese` runs check, c, build,
  run, js and web on the same programs and gives the results and messages the Python compiler gave. The pytest checks
  that the Python command handed programs to nlsc go with it, since that command is being retired.
- CPU matrix products of f32 and f64 tensors (decision 0043): each thread computes its own block of the result, A is
  packed once per slice of K, products with one row or one column take dot product and row addition paths with
  AVX-512, and packing buffers are kept between products. Against NumPy with OpenBLAS on 4 threads, small and skinny
  shapes went from 2 to 6 times slower to as fast or faster, and large ones from 1.1 to 1.3 times slower to within
  about 10 percent. Results do not depend on how the product is split across threads.
- `make regen` runs `nlsc rt` from the Makefile, for the module and header pairs in
  `src/neuralese/runtime/nls/headers.txt`, instead of a Python script; its check is the case
  `tests/cases/selfhost/rtgen.nlt`, which replaces `tests/selfhost/test_rtgen.py`.
- `make bench` runs the program and JSON benchmarks' harnesses written in Neuralese (`bench/programs/run.nls`,
  `bench/json/run.nls`); Python, Node and Rust are still compared when they are installed.
- Decision numbers are unique again: the kernel narrow types are decision 0035, the kernel plan speedups 0036 and
  the PostgreSQL client 0037. `docs/decisions/README.md` says to take the next free number only at merge time.
- GPU kernels leave out the overflow, division, shift, cast and shared-index checks that the compiler can prove never
  fail (decision 0016, step 4): `compiler/ptx.nls` keeps the range of every integer expression it can bound, from
  literals, thread and block ids, `let` values and `for` counters. Anything it cannot bound keeps its check, and
  tensor indexes always do. std.gpu's matmul kernels mask their thread ids to the 16 x 16 block the runtime launches,
  so their inner loop has no checks left.
- std.gpu's f32 matrix product works in 128 x 128 tiles of c, 8 x 8 values a thread, when there are at least two
  such tiles for each of the GPU's multiprocessors and they waste little past the edges of c, and in 64 x 64 tiles
  otherwise (decision 0016, step 4). The big
  tiles read half as much from shared memory for each multiply-add. Both kernels give the same bits.
- `bench/gemm/run.py` measures the kinds of products general programs run by default (`--shapes general`: ragged and
  odd squares, tall, wide, small and large k, matrix-vector, batched, a linear layer, attention scores), with
  `square`, `llm` and `all` as the other sets.
- `http.serve_workers` runs its workers under a supervisor process instead of serving in the starting process too, and
  a request with `Transfer-Encoding: chunked` is read instead of refused with 501.
- `neuralese run kernel.nls x=data.npy` runs the kernel natively with std.kernels, reading `.npy` inputs with
  std.npy, with either compiler and without NumPy. `-o DIR` writes each output to `DIR/name.npy`; printed outputs
  use Neuralese's tensor format. Only `--interp` (the NLZ reference interpreter) still runs in Python.
- std.json's typed `Encoder` and `Decoder` are written in Neuralese instead of C (220 lines of C removed from
  `nls_sys.h`); only the byte scanning and number reading stay in C. With the change below, typed reading is about
  6% faster than the C version and reading through `json.parse` about 15% faster (`bench/json`, 500,000 records).
- Both compilers borrow a field read from a parameter (or from `self` in a method that only reads it) instead of
  counting it: parameters cannot change while the function runs and the caller keeps them alive. Code that reads
  fields of the structs it is given makes fewer reference count changes.
- The README describes the self-hosted compiler (`compiler/`) as the compiler: how it is bootstrapped and checked,
  how to run it on its own, what still goes through the Python compiler, and the GPU route.
- A call, list, map, struct literal, parameter list or variant list broken over lines can now end with its closing
  bracket on a line of its own (before, that was a syntax error).
- `std.http`'s server runs each connection as a task instead of a hand-written event loop, so a handler may wait
  (on another server, a sleep, a channel) without holding up other connections. The event loop stays as
  `http.serve_loop`. The client uses `std.net`, so requests from several tasks run at the same time.
- A thread waiting on a full or empty channel spins a little longer before it sleeps instead of yielding the
  processor: a value handed back and forth between a task and a thread went from 611 ms to about 120 ms for 100,000
  round trips, and 2 senders into one channel from 657 ms to 290 to 470 ms (noisy on this machine).
- `s += x` and `s = s + x` on a string append in place when nothing else holds the string, growing its block by
  half again when full, so building a string in a loop takes linear time (100,000 appends: 1443 ms before, 1.8 ms
  after). A shared string or a literal is copied as before. `bench/strings` measures it.
- `std.fs.read_lines` reads the file 64 KiB at a time and splits it in C instead of reading the whole text, splitting
  it and copying every line through `replace`: 1,000,000 lines in 47 ms instead of 227 ms. Lines are the same as
  before, every `\r` still removed. `bench/io` now also times keeping every line (`io` lines, C getline with copies).
- Small objects (strings, closures and map headers up to 256 bytes) come from per-thread free lists instead of
  malloc: 30 percent fewer instructions on the records benchmark and 19 percent fewer on the maps benchmark, with
  list loops unchanged. `-DNLS_NO_POOL` turns it off; sanitized builds always use malloc.
- The allocator is safe for threads: a block freed by a thread other than the one that made it goes back to its
  owner's heap through an atomic remote list, and a thread that ends leaves its heap to the next thread. Programs
  without threads compile to the same code as before. The error and status variables of the system runtime are per
  thread, and the compiler stores the hash of each string literal so no thread ever writes to a literal.
- The JSON benchmark also runs Rust's `serde_json`, untyped and typed, when `cargo` is installed.
- `json.stringify` is about 25 percent faster (50,000 records: 37 to 28 ms), and `str(n)` for ints no longer goes
  through `snprintf`.
- Generic bodies are checked once against their bounds. Code that compared or added values of a type parameter
  needs a bound (`T: Ord`, `T: Eq`, `T: Num`, `K: Hash`), and the std.lists functions that compare or add declare
  theirs.

- The language moved from the research repository to this one, with a src layout: the compiler in
  `src/neuralese/compiler`, the kernel compiler in `src/neuralese/kernels`, the C runtime in
  `src/neuralese/runtime` and the standard library in `lib/std`.

- Printing a float, and `str(x)` on one, is several times faster: numbers that need 15 significant digits or fewer
  are written without `snprintf` and `strtod`, and the rest search for their shortest form by halves. The text is
  unchanged (checked against the old method on 13 million values).
- `std.os.cpus()` counts the processors this process may run on (its CPU affinity), so `taskset` and container
  limits are respected; before, it counted every online processor.
- `json.parse` is about 40 percent faster (50,000 records: 29.3 to 17.1 ms): space, literals and numbers are read
  in C, and repeated object keys share one string through a small cache.
- `v?` on a value just returned by a call moves the payload out instead of copying it and releasing the original.
- A map keeps its slots, keys, values and flags in one allocation instead of four, and list headers come from the
  small-object pool.

### Removed

- `src/neuralese/kernels/native.py`, which ran kernel programs from NumPy: it is now the test suite's runner
  (`tests/kernel_native.py`), and programs and the command use std.kernels.
- The Python kernel compiler (`src/neuralese/kernels/syntax.py`, `lower.py`, the C generator) and the Python CUDA
  back end (`codegen_cuda.py`, which needed nvcc and had no users). `neuralese.kernels` keeps `compile_source`,
  `codegen_c.compile_c` and `native.build`, which now call nlsc.

### Fixed

- The showcase site's tile field stood still on real GPUs: its shaders named a variable `active`, a word GLSL ES 3.00
  keeps for later use, so drivers refused to compile them. It is now `cur`, and the fake WebGL context in
  tests/web/dom.mjs refuses the same reserved words, so a test fails where a real GPU would.
- A server's log reached a pipe (a host's log collector) only in 4 KiB blocks or at exit when the program had
  printed before serving: `nls_os_line_buffered` now gives stdout and stderr line buffers that take effect at once.
- A connect inside a task that followed a failed one could wait until its timeout: the failed socket was closed
  without telling the task scheduler, so the next socket with the same number was never watched.
- A web program with pages kept the title of the page it was opened at when a link moved it to a page without a
  title of its own; such pages now show the site's title, which the build writes in each page as
  `application-name`.
- A program that opened a file with std.io and used std.dist left the run's shared memory in `/dev/shm`: the
  file runtime replaced std.dist's exit hook instead of running it too.
- A matrix product inside `gpu.capture` crashed when it ran on std.gpu's own kernel (no cuBLAS, or
  `NLS_CUBLAS=off`): that launch and std.gpu's reduce left the count of tensors to keep with whatever was on the
  stack, so recording a graph kept storage that was never given. Every launch now starts from `nls_kstart`. A graph
  also keeps all the tensors a kernel takes (up to 80) instead of the first 32.
- std.json on the JavaScript target: the reader and writer helpers moved to C natively (`nls_json_text` and the
  rest) have JavaScript versions again, so programs that use std.json compile for Node and the browser.
- The GPU tests could pick up a real cuBLAS or NCCL on the machine (PyTorch's, for one) in place of their fakes, and
  16 streams tests failed where PyTorch was installed. `NLS_CUDA_SEARCH=off` now limits the search to
  `NLS_CUDA_LIBS`, and every test run against the fake driver sets it.
- Those tests also passed the developer's own `NLS_*` and `FAKE_*` settings to the programs they run, so
  `NLS_CUDA_LIBS` set to a real cuBLAS for real work still failed 16 of them. They now start from an environment
  without those (`support.clean_environ()`).
- The kernel path of elementwise expressions refused an operand that is a contiguous view starting past the beginning
  of its storage (`b.slice(0, 1, 2)`) with "must be contiguous"; it now copies it first.
- A generic function that called itself with a growing type (`f(x: T)` calling `f([x])`) crashed the compiler with
  a Python RecursionError. Generic instances may now nest 32 deep, and past that the compiler stops with an error at
  the call.
- A value matched with `match` leaked when an arm left early with `return`, `break` or `continue`.
- `std.http` answered 200 to a request whose head was over 64 KB when the whole head arrived at once; it now
  answers 431.
- `strings.parse_int` panicked on a 19-digit number outside the int range; it now returns `None`.
