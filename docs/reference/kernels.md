# Kernel language reference

Last updated: 12 December 2026.

Neuralese is the text a person or a model writes. It compiles to NLZ version 0 (the instruction set in the `nlz`
repository, `docs/LANGUAGE.md`), which is the single definition of what every operation means. In version 0 every value
is a tensor of 32-bit floats and the operations are the ones a neural network is made of; general-purpose programs are
described in [the language reference](language.md).

## A program

```
# comments start with #
word softmax(x) -> y {
    e = exp(x - maxr(x, axis=-1, keep=true))
    y = e / sum(e, axis=-1, keep=true)
}

main(x: [4, 10], W: [10, 3]) -> p {
    p = softmax(x @ W)
}
```

- `word name(params) -> result { ... }` defines a reusable piece of program. Several results:
  `word split(x) -> (a, b) { ... }`, called as `a, b = split(x)`.
- `main(...) -> ...` is the entry point. `x: [4, 10]` gives an input's shape; shapes are only needed for the native
  backend (`[]` is a single number).
- A statement is `name = expression`, ending at a newline or `;`. Writing a name again replaces it.
- Names are local to their word. Names starting with `_` and the name `i` are reserved.

## Expressions

| Write | Means (NLZ) | Notes |
|---|---|---|
| `a + b` `a - b` `a * b` `a / b` | `add` `sub` `mul` `div` | elementwise, NumPy broadcasting |
| `a @ b` | `matmul` | binds tighter than `*` and `/`; batched over leading axes |
| `a > b`, `a < b` | `gt` | 1 where true, else 0 |
| `-a` | `neg` | |
| `f(a, b, axis=-1, keep=true)` | base operation `f` or a word | named arguments are NLZ attributes |
| `2`, `0.5`, `-1e9` | a number | |

Order, tightest first: `-a`, `@`, `*` `/`, `+` `-`, `>` `<`.

Base operations callable by name: `exp log tanh sin cos relu sqrt recip neg`, `add sub mul div max min gt`,
`where(cond, a, b)`, `const(n, shape=[..])`, `fill(n, like)`, `sum(x, axis=, keep=)`, `maxr(x, axis=, keep=)`,
`matmul`, `transpose(x, perm=[..])`, `reshape(x, shape=[..])`, `scan(a, b, axis=)` (h[t] = a[t] h[t-1] + b[t], a linear
recurrence), `gather(x, idx, axis=)`, `shape(x, axis=)`.

## Gradients

```
loss = -sum(sum(Y * log(p), axis=-1), axis=0) / 32
gW, gb = grad(loss, W, b)
```

`grad(loss, x1, x2, ...)` gives the gradient of `loss` with respect to each named value, one result per value. The
compiler writes the backward pass as ordinary operations (compiler/kgrad.nls), so it runs on every backend; `nlsc nlz`
shows it written out. `loss` must be a single number, every input of `main` needs a shape, and `grad` does not reach
back through a loop (take it inside the loop body). A value the loss does not use gets zeros. Rules and limits:
docs/decisions/0014-kernel-gradients.md.

## Collectives

A program can exchange data with the other ranks of a run (`neuralese launch`, docs/reference/stdlib.md, std.launch).
Each one keeps the shape of its input.

| Write | What each rank gets | Gradient |
|---|---|---|
| `all_to_all(x, axis=0)` | the axis is cut into one block per rank; block j goes to rank j, and block j of the result is what rank j sent | `all_to_all(g, axis=)`, the same axis |
| `all_reduce_sum(x)` | the sum of every rank's `x` | `all_reduce_sum(g)` |
| `sum_values(x)` | the same as `all_reduce_sum`, for values whose gradient each rank keeps for itself (a sum of losses or counts) | `g` |

`all_to_all` is PyTorch's `all_to_all_single` with equal splits, along any axis; the axis must divide by the number
of ranks. These are NLZ operations of this compiler only, which the separate nlz repository does not know yet.
`--interp` runs a program as a group of one rank, where each of them is a copy, as the native backend does.

The native backend runs them through std.dist (docs/decisions/0013): the generated C exports
`nls_set_collectives(n, all_to_all, all_reduce)`, and the host calls it with std.dist's functions for the group that
`NLS_RANK`, `NLS_WORLD` and `NLS_DIST_ID` name: std.kernels in a Neuralese program, or the test suite's Python
runner (`tests/kernel_native.py`, with `src/neuralese/runtime/nls_kc_dist.c`). Without them the program
is a group of one and the collectives copy. To run on 4 processes:

```
neuralese launch -n 4 train.nls
```

## From a program

std.kernels (docs/reference/stdlib.md) runs a kernel program natively from a Neuralese program: it builds the C that
`neuralese c` writes into a shared library, opens it and calls it with tensors. The library exports `nls_main_v`
(the inputs and outputs as two arrays of float pointers) and `nls_meta` (their names and shapes as JSON), beside
`nls_main`.

```
import std.kernels

fn main() {
    let k = kernels.compile_c(c_source).unwrap()   # the output of `neuralese c attention.nls`
    let out = k.run({"q": q, "k": kk, "v": v, "mask": mask}).unwrap()
    print(out["o"].shape())
}
```

## Low precision

For an FP8 vocabulary head with tensorwise scaling. Each one keeps the shape of its input and computes in float32.

| Write | Value | Gradient |
|---|---|---|
| `bf16(x)` | `x` rounded to bfloat16, to nearest even | `g` |
| `fp8_e4m3(x)` | one scale for the whole tensor, `s = max(amax(x), 1e-12) / 448`; `x / s` clamped to 448 and rounded to FP8 E4M3, times `s` | `g` |
| `fp8_e5m2(x)` | the same in E5M2, largest value 57344 | `g` |
| `grad_bf16(x)` | `x` | `bf16(g)` |
| `grad_fp8_e5m2(x)` | `x` | `fp8_e5m2(g)` |

The values stay float32: an operand is rounded and scaled back, so `fp8_e4m3(x) @ fp8_e4m3(w)` gives what an FP8
matmul with those scales gives. A head written this way:

```
y = grad_bf16(bf16(grad_fp8_e5m2(fp8_e4m3(grad_bf16(x)) @ transpose(fp8_e4m3(grad_bf16(w))))))
```

Read from the inside: the backward rounds the gradient to bf16 (the cast back to float), then to E5M2, and each
backward matmul gives bf16. The C backend runs these on the CPU; a GPU backend can run the same program on FP8 tensor
cores. Like the collectives, these are NLZ operations of this compiler only; `--interp` runs them as written above.

## Loops

```
loss = 0
loop steps carry (W, loss) {
    ...           # i is the round number: 0, 1, 2, ...
    W = W - g * lr
}
```

Names listed in `carry` keep their new value from one round to the next and after the loop; other names written in
the body stay inside it. The native backend also needs each carried name to be written before the loop and to keep
its shape.

## Errors

Every error names the line: a syntax error, an unknown function, a wrong number of arguments, a name read before it
is written, a carried name the loop never writes. The native backend adds shape errors (shapes that do not broadcast,
matrix products that do not fit) at compile time, before anything runs.

A compiled program returns a code when it stops: -1 a negative loop count, -2 a gather index out of range, -3 out of
memory, -4 a collective failed (another rank stopped, or the run timed out), -5 an `all_to_all` axis that does not
divide by the number of ranks. std.kernels and `neuralese run` give the reason as an error.

## Backends

| Backend | Command | What it is for |
|---|---|---|
| NLZ reference interpreter | `neuralese run prog.nls ... --interp` | the definition; any shapes; one instruction at a time on the tensor runtime (`compiler/nlzi.nls`), no NumPy |
| Native C | `neuralese c prog.nls`, or `run`; `nlsc kc prog.nls` | speed; static shapes; one C file, libm only |
| Plan, run by std.kplan | `neuralese plan prog.nls -o plan.json` | the GPU (or the CPU with the GPU's rules); static shapes |

The C backend inlines words, gives every write its own buffer, infers every shape, and fuses chains of elementwise
operations into one loop (`exp(x - m) / s * 2 + 1` is one pass over memory and stores nothing in between). Large
matrix products go to a packed, threaded kernel with an AVX-512 inner loop (`src/neuralese/runtime/nls_gemm.c`), pasted
into the generated file only when needed, so the output stays one C file (built with OpenMP).

The self-hosted compiler does all of this: `compiler/klang.nls` reads the source and lowers it to NLZ
(`nlsc nlz prog.nls`), and `compiler/kc.nls` writes the C (`nlsc kc prog.nls`, or `nlsc kc prog.json` for an NLZ
program; `nofuse` turns fusion off). The `neuralese` commands call it, and `neuralese run kernel.nls x=data.npy`
runs the result with std.kernels, reading inputs and writing outputs (`-o DIR`) as `.npy` files with std.npy.

A plan is the program after those passes and before fusion, as JSON: inputs and outputs, the shape of every buffer
and one entry per operation. std.kplan (docs/reference/stdlib.md) runs it on a GPU with a few general kernels, one
per kind of operation, or on the CPU with the same kernels; it gives the C back end's results to about one unit in
the last place, without fusion so far ([decision 0025](../decisions/0025-kernel-plans-on-the-gpu.md)).

## Numbers

Both backends compute in float32 but may add numbers in a different order, so results agree to rounding, not bit for
bit. In long training loops the difference can grow when a ReLU input sits exactly at zero (measured: over 200 steps,
either engine can be the one closer to a float64 run). Fixing an accumulation order in the spec is an open question.
