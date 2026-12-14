# Status and next steps

Written 2026-12-13, at the end of a long run of work, so that the next session (a person, or Claude Code on any
machine) can start from the repository alone. Update it when the state below changes.

## Where things stand

### The compiler

- `nlsc`, the compiler written in Neuralese (`compiler/*.nls`), is the default compiler. It builds itself: the C
  from three generations is identical, and on every test program both compile, it gives the same C as the Python
  compiler (`tests/selfhost/samec.py` checks this on every test run). The Python compiler (`src/neuralese/compiler`)
  builds the first `nlsc` and is the reference the tests compare with (`NEURALESE_COMPILER=python` uses it).
- The tensor kernel language (`word` and `main` files, [reference](reference/kernels.md)) is compiled by `nlsc`:
  `compiler/klang.nls` reads it and lowers it to NLZ (`nlsc nlz FILE`), `compiler/kc.nls` writes the C
  (`nlsc kc FILE`). The Python versions and the Python CUDA back end are deleted. Python keeps only
  `src/neuralese/kernels/native.py`, which builds the C and calls it from NumPy, and thin wrappers that call `nlsc`.
- The self-hosted port is merged (#79; #70 closed into it): components and their type checking, `check`, the
  JavaScript back end (`nlsc js`) and the web back end (`nlsc web`) all run through `nlsc`, as does the web build
  (`nlsc build-web`, compiler/webbuild.nls). The package tools are ported too: toml, semver, manifests, the lock
  file, git sources and project resolution (`nlsc project`, compiler/project.nls, #90), and the project commands use
  them. The `neuralese` command itself runs in Neuralese (`nlsc neuralese`, compiler/cli.nls): cli.py hands every
  run to it. Still Python: running a tensor kernel on NumPy arrays (`kernels/native.py`), the entry point that starts
  `nlsc`, and the Python compiler that builds the first `nlsc`.

### The GPU

Design and plan: [decision 0012](decisions/0012-gpu.md).

- A function marked `@kernel` compiles to PTX in `nlsc` and runs through the NVIDIA driver library, opened when the
  program runs. No CUDA toolkit is needed to build or run. `t.to("cuda")`, `t.to("cpu")` and `std.gpu` move tensors
  and list devices.
- `a.matmul(b)` on GPU tensors (f32, f64, batched) runs through cuBLAS when it is found (system paths,
  `NLS_CUDA_LIBS`, or a Python environment with `nvidia-cublas`), and otherwise on matmul kernels written in
  Neuralese in `lib/std/gpu.nls`. `NLS_CUBLAS=off` forces the Neuralese kernels. `gpu.matmul_library()` says which.
  The Neuralese kernels are tiled (64 x 64 tiles in shared memory, `fma` in kernels) and are the start of our own
  matrix product, to match and beat cuBLAS ([decision 0016](decisions/0016-own-gemm.md)); `bench/gemm/run.py`
  measures them against cuBLAS on general shapes. Checked bit for bit on the CPU path; not measured on a GPU yet.
- Kernels have shared arrays, `barrier()`, `@device` functions, `exp` and `log` (within 1.1 ulps) and the bit casts
  ([decision 0014](decisions/0014-kernel-features.md)). A launch whose tensors are on the CPU runs the kernel on
  the CPU with the GPU's rules, so every kernel is tested in the cloud. `lib/std/nn.nls` has the forward layers of
  transformer models (RMSNorm, SwiGLU, RoPE, softmax, causal attention), checked on the CPU against NumPy ports of
  PyTorch's definitions in `tests/gpu/test_nn.py`. None of this has run on a GPU yet: see decision 0014, "What has not been checked".
- Streams, events and CUDA graphs ([decision 0015](decisions/0015-streams-graphs.md)): `gpu.stream`, `gpu.on`,
  events to order streams, `gpu.capture` and `g.replay()`. Kernels, matmul and the NCCL collectives go on the current
  stream; a graph keeps its tensors until released. Checked against the stand-in driver, which queues work per
  stream and replays graphs; not run on a GPU yet.
- Tests: `tests/gpu` runs everything against a stand-in driver and a stand-in cuBLAS (`tests/gpu/fake_cuda.c`,
  `tests/gpu/fake_cublas.c`) in the cloud, where there is no GPU. `tests/gpu/test_device.py` runs on a real GPU and
  skips elsewhere.
- On real hardware: `examples/gpu/saxpy.nls` ran on the owner's RTX 5060 Laptop GPU and matched the CPU on
  1,000,000 elements (first run 33.7 s, most of it building `nlsc`). `examples/gpu/matmul.nls` and `tests/gpu` have
  not been run on the laptop yet.
- Rule from the owner: NVIDIA is the first target, not the foundation. User code, the kernel IR (`compiler/kir.nls`)
  and `std.gpu` stay vendor-neutral; anything NVIDIA-specific sits behind `src/neuralese/runtime/nls_gpu.h`. NVIDIA's
  libraries are replaced by Neuralese kernels one at a time.

### Paused, not abandoned

- Front end: components (stage 2) and styling (stage 3: `theme` and `style` blocks, scoped CSS, dark mode, contrast
  notes; docs/reference/web.md) are merged. Next are the built-in components and images (stage 4), then the
  showcase site and `server fn` (decision 0006).

### Servers

- `std.http` serves in production (decision 0023): timeouts, a graceful stop on SIGTERM, a supervisor that starts
  crashed workers again, a JSON access log, request ids, cors and a strict request reader (#121).
- TLS 1.3 on both sides, post-quantum (X25519MLKEM768) first: the client, and a server with ECDSA P-256 keys that
  `http.serve_tls` uses for https (decision 0011). The `std.http` client speaks https. Signing a handshake takes about
  0.17 ms against OpenSSL's 0.034 ms; faster P-256 signing is a follow-up.
- Deploying: `examples/server/api.nls`, `deploy/Dockerfile` and [docs/deploy.md](deploy.md) (Render and Railway).
  Live on Render's free plan in Frankfurt since 14 December, with notes in memory.
- `std.pg`, a PostgreSQL client in Neuralese (decision 0037), with SCRAM, TLS and a pool; the notes API uses it when
  `DATABASE_URL` is set. Not yet connected to a database on Render.

## Next, in order

1. **Kernels that can hold real models**: shared memory, barriers, `exp` and `log` and the five forward layers are
   merged (#81). Left: run them on the owner's GPU (add them to `tests/gpu/test_device.py`);
   a tiled (flash-style) causal attention kernel, since long sequences do not fit `std.nn.causal_attention`, which
   builds the whole score matrix; f16 and bf16 kernels for bf16 autocast; then
   tensor operations on GPU tensors: elementwise with fusion is merged for `f32` and `f64` (#91, decision 0017), and
   `tanh`, `sin`, `cos` and `pow` in kernels and fused expressions (decision 0021), integer tensors and `+=`
   (decision 0024), `sum`, `mean`, `max` and `min` fused with the expression before them (decision 0028); `bf16`,
   `argmax` and scans left, and a run of `bench/elementwise/run.py` on the owner's GPU; then a GPU back end for the
   tensor kernel language.
2. **Several GPUs**: merged. `std.dist` with all-to-all and all-reduce and the launcher (#80), the kernel-language
   collectives (#82), our own transports in place of NCCL: GPU to GPU on one machine and staged through the CPU
   (#83), large messages in pieces and TCP across machines (#85), and transports from other libraries as plugins
   (decision 0013). Left: run them on real GPUs and NICs.
3. **Autograd**: merged. `grad` in the kernel language (#78, decision 0014), through the collectives too (#84).
4. **Streams and CUDA graphs**: merged (#86). Left: run `tests/gpu/test_device.py` on the owner's GPU, NCCL and
   cuBLAS inside a graph on real GPUs (cuBLAS may need `cublasSetWorkspace`), and a memory pool shared between
   graphs if many are kept.
5. **Our own matrix product** (decision 0016, in place of FP8 through cuBLASLt): the tiled f32 and f64 kernels
   and the benchmark are merged (#89). Left, in order: measure them on the owner's GPU with
   `bench/gemm/run.py`, together with the tensor-core products of f16, bf16 and FP8 tensors (decisions 0035, 0030 and 0031,
   FP8 needing sm_89 or later, which the RTX 5060 is), and the fused products for transformer layers and the FP8
   head (decisions 0032 and 0033), against the unfused path (which converts on the GPU, decision 0041) and PyTorch. The CPU product is within about 10 percent of OpenBLAS at
   every size measured, and faster on many (decision 0043); left there: very narrow products such as 1000 x 17.
6. **The rest of the move off Python**: `neuralese run kernel.nls x=data.npy` without NumPy (reading and writing
   .npy in Neuralese); `neuralese` as one native command (nlsc installed under that name); then a C copy of `nlsc`
   in the repository to build the first one from, so the Python compiler is no longer needed to start.

Later, as decided with the owner: low precision types on the GPU (f16, bf16, int8, then fp8, fp4, int4), replacing NVIDIA's libraries with Neuralese kernels and other hardware.

## C runtime into Neuralese

On 13 December 2026 main held 10,245 lines of hand-written C runtime (the `nls_*.h` headers and `nls_gemm.c` in
`src/neuralese/runtime`), 21,259 lines of Neuralese and 12,303 lines of Python, tests not counted.

Porting the runtime does not make anything faster by itself, because Neuralese compiles to C. The gain is that the
compiler can see into library code written in Neuralese: it can fuse tensor work, specialise generics and inline
across user code and the library, which C headers do not allow. It also tests the language on its hardest code.

The order, and none of it before the GPU steps above:

1. `nls_tensor.h` and `nls_data.h`, when the GPU work needs them.
2. The collections and strings in `nls_core.h`, and the logic in `nls_task.h` and `nls_thread.h`, after the
   self-hosted port is finished.
3. `nls_crypto.h` stays in C for now. It is tested and must run in constant time; port it only once the compiler can
   guarantee that.
4. The edge to the operating system and the driver (`nls_sys.h`, and the part of `nls_gpu.h` that loads libcuda)
   stays a thin C layer, shrinking to direct system calls later.

## The owner's laptop

The GPU work is run on the owner's Windows laptop (computer name `Elliot-Elikplim`): NVIDIA RTX 5060 Laptop GPU,
8 GB, compute capability 12.0.

- The repository is at `C:\Users\presc\neuralese`.
- Work happens in WSL Ubuntu: `wsl -d Ubuntu` (the default WSL distribution is `docker-desktop`, which is not the
  one to use). Ubuntu has gcc 15.2 and Python 3.14. The GPU driver comes from Windows; no CUDA toolkit is installed
  and none is needed.
- `make` and pytest are not installed in WSL yet. The owner installs them (`sudo apt install -y make python3-pytest`);
  until then, run single programs with `PYTHONPATH=src python3 -m neuralese.cli run FILE`.
- git inside WSL has no GitHub sign-in. Pull and push with Windows git in the same folder.
- cuBLAS: the laptop's Python environments (from PyTorch) carry it; `nls_gpu.h` looks in them, or set
  `NLS_CUDA_LIBS` to the folder that holds `libcublas.so`.

## Repository rules

These come from `CLAUDE.md`, `CONTRIBUTING.md` and the owner's instructions. Follow them on every change.

- Never commit to `main`. Work on a branch and open a pull request.
- Run `make test` and `make lint` before every commit. Commit and push after every step.
- GitHub Actions are off for good (billing on a free plan). Merge on a passing full local run; say in the pull
  request what was run and what it gave.
- One pull request at a time through the merge queue; no retesting after a merge unless git reports a conflict.
- Product code is written in Neuralese. Python stays only where the bootstrap needs it.
- No em dashes and no AI phrasing in documentation or any text a person reads. Report numbers plainly.
- No prototypes or shallow work: a change is finished, tested and documented.
- Do not change established design, structure or architecture unless the owner asks.
- Keep GPU code vendor-neutral as described above.
- Record decisions in `docs/decisions/` and changes in `CHANGELOG.md`.

## Where to read next

- [Architecture](ARCHITECTURE.md), then [the roadmap](ROADMAP.md).
- The self-hosted compiler: `compiler/main.nls` (commands), [decision 0007](decisions/0007-self-hosted-compiler.md)
  and `compiler/UPSTREAM.md` (what has been ported, and what is checked to stay the same).
- The GPU: [decision 0012](decisions/0012-gpu.md), `compiler/kcheck.nls`, `compiler/ptx.nls`,
  `src/neuralese/runtime/nls_gpu.h`, `lib/std/gpu.nls`.
