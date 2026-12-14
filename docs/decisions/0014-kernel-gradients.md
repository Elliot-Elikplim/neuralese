# 0014. Gradients in the kernel language, worked out by the compiler

Date: 2026-12-13. Status: proposed.

## Context

Models train on PyTorch's autograd today. To train one on Neuralese, every layer it uses needs a backward pass:
RMSNorm, SwiGLU, RoPE, causal attention, scans, collectives such as all-to-all, matrix products, embeddings and the
cross-entropy loss. Decision 0008 sketched the long-term plan as "reverse-mode automatic
differentiation recorded on tensors", for tensors inside programs. That layer is not built yet. The tensor kernel
language is: it has static shapes, a compiler that infers every shape (compiler/kc.nls), and the C back end, with GPU
back ends planned behind the same NLZ operations.

This record decides how gradients work in the kernel language. It does not replace the plan in 0008 for program
tensors; it gives the kernel language, and later anything that lowers to it, gradients first.

## Decision

### `grad` is a compiler builtin

```
main(X: [32, 10], Y: [32, 3], W: [10, 3], b: [3]) -> (loss, gW, gb) {
    p = softmax(X @ W + b)
    loss = -sum(sum(Y * log(p), axis=-1), axis=0) / 32
    gW, gb = grad(loss, W, b)
}
```

`grad(loss, x1, x2, ...)` gives the gradient of a single number `loss` with respect to each named value, from the
statements that computed `loss` before it in the same block. klang.nls lowers it to an NLZ instruction named `grad`,
which never leaves the compiler: kc.nls meets it while it inlines words and infers shapes, and compiler/kgrad.nls
walks the statements already built in reverse and appends the backward pass as ordinary NLZ base operations. Fusion,
the C back end and the GPU back ends see only base operations and need nothing new. `nlsc nlz` writes a program that
uses `grad` with its words inlined and the backward pass written out (values named `_v1`, `_v2`, ...), so the NLZ
reference interpreter runs it unchanged.

Only values computed from one of `x1, x2, ...` get a gradient, so the backward pass computes nothing for inputs and
constants that are not asked for.

### Rules

With `g` the gradient of an operation's result `y`, and broadcasting undone by summing over the axes it added:

| Operation | Gradient |
|---|---|
| `add`, `sub` | `g`, and `g` or `-g` |
| `mul a b` | `g*b`, `g*a` |
| `div a b` | `g/b`, `-g*y/b` |
| `max`, `min` | `g` to the side that gives the result; on a tie each side gets half, as in PyTorch |
| `where c a b` | `where(c, g, 0)`, `where(c, 0, g)` |
| `neg exp log tanh relu sqrt recip` | `-g`, `g*y`, `g/x`, `g*(1-y*y)`, `g*(x>0)`, `g*0.5/y`, `-g*y*y` |
| `sum` | `g` spread back over the summed axis |
| `maxr` | `g` split evenly between the elements equal to the maximum |
| `matmul a b` | `g @ b^T`, `a^T @ g`, summed over broadcast batch axes |
| `transpose`, `reshape` | the inverse permutation, the shape back |
| `scan` (`h[t] = a[t] h[t-1] + b[t]`) | the same scan run backwards: `gb[t] = g[t] + a[t+1] gb[t+1]`, `ga[t] = gb[t] h[t-1]` |
| `gather` | each row of `g` added back to the row it came from, as a one-hot matrix product |
| `fill(v, like)` | the sum of `g` |
| `gt`, `const`, `shape` | none |

NLZ version 0 has no `arange`, equality, reversal or scatter, so the rules build them from what it has: `arange(n)`
is `scan(1, 1) - 1`, `a == b` is `1 - (a > b) - (b > a)`, the backward scan runs the forward scan on time reversed
with `gather`, and the backward of `gather` multiplies by the transposed one-hot matrix. That last one costs
`K x N` for `K` indices into `N` rows. It is fine for the sizes the tests use and for routing tokens between shards, and slow
for an embedding over a large vocabulary; a `scatter_add` operation in a later NLZ version is the fix.

### Limits

- `grad` needs every input's shape (`x: [4, 10]` in `main`) and a loss of one element.
- It does not reach back through a loop: a loss computed from a value a loop changed is an error. Taking `grad`
  inside the loop body, as a training step does, works.
- Second derivatives work: a gradient is an ordinary value and can be part of a later loss.

### Collectives

A model sharded across GPUs sends each shard's slice to every other shard (all-to-all), and the backward of an all-to-all is
the same all-to-all on the gradients. The kernel language has three collectives (docs/reference/kernels.md,
Collectives), and kgrad.nls has a rule for each:

- `all_to_all(x, axis=)`: backward `all_to_all(g, axis=)` along the same axis. Block j of rank r's result came from
  block r of rank j's input, so the gradient goes back the same way. When the backward pass is written out, the
  `axis` attribute has to go with the operation; without it the expanded program exchanges along axis 0.
- `all_reduce_sum(x)`: backward `all_reduce_sum(g)`. Every rank's result depends on every rank's `x`, and each
  rank's loss counts toward one total.
- `sum_values(x)`: backward `g`. When the result is used the same way on every rank, the loss after it is the same
  everywhere and counts once.

tests/kernels/test_grad.py checks the first two against finite differences of the sum of every rank's loss, and the
third against finite differences of the shared loss, at 1, 2 and 3 ranks simulated in one process.
tests/collectives/test_kernel_dist_grad.py runs them on the native backend with one process per rank.

### Low precision

Tensorwise FP8 training runs the vocabulary head in FP8 with a backward of its own: e4m3
operands with one scale per tensor, a bf16 result, and in the backward the incoming gradient rounded to E5M2 before
both matmuls. Rounding has no useful derivative, so the forward roundings `bf16`, `fp8_e4m3` and `fp8_e5m2` pass the
gradient straight through, as FP8 training in PyTorch does. The backward roundings are their own operations, `grad_bf16` and
`grad_fp8_e5m2`: the value passes unchanged and the gradient is rounded. A program places each where PyTorch rounds,
so the custom backward becomes ordinary rules and no operation needs a backward written by hand
(docs/reference/kernels.md, Low precision).

Checked against a PyTorch FP8 head with a custom backward, the output and both gradients were equal bit for bit, on
the evaluator and the C backend. Without `grad_fp8_e5m2` the weight gradient is off by more than 1%.

## Consequences

- Gradients exist for every NLZ base operation the kernel language has, on every back end, with no runtime tape.
- A model's layers can be written as kernel words and differentiated as a whole; the tests check them against
  finite differences in float64, including collectives on 2 and 3 ranks.
- Shapes must be static. Programs that need dynamic shapes wait for the tensor layer in 0008.
- The backward pass is not hand-tuned. Fusion in kc.nls removes most of the elementwise cost; the scan and gather
  backward passes do more work than a hand-written kernel would.

## Alternatives

- A tape of operations recorded at run time, as in PyTorch. It needs a runtime in every back end and loses the
  static shapes that broadcasting in reverse needs. The compiler already knows the shapes, so it can do the same work
  once at compile time.
- Hand-written backward words for each layer. Faster to start, but every new layer needs its own, and they are
  easy to get wrong. The tests here check whole layers built from the rules.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
