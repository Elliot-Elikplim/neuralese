# 0018. Moving the C runtime into Neuralese

Date: 2026-12-13. Status: accepted.

## Context

docs/STATUS.md ("C runtime into Neuralese") says the runtime headers in `src/neuralese/runtime` move to Neuralese,
with the edge to the operating system and the driver left as a thin C layer. The owner asked for that work on
13 December 2026. The first piece, std.json's `Encoder` and `Decoder`, moved in the same week: about 220 lines of C
became Neuralese, and typed reads got faster than the C they replaced once the compiler stopped counting field reads
of a parameter.

That piece was easy because std.json reached its C through `extern fn` declarations in a library module. Most of what
is left is not reached that way, and some of it should not move at all. This record sorts the headers and settles how
the rest is reached.

## What moves and what stays

Sorted by what the code is, not by file.

Stays C, for good or until the compiler can do what it needs:

- The system edge: files, sockets, `epoll`, buffered input and output, processes, time (`nls_sys.h`), the loading of
  libcuda and the driver calls (`nls_gpu.h`), and the verbs and socket code under `std.dist` (`nls_dist.h`). These are
  calls into the operating system with C structs on both sides. They shrink to system calls later, as STATUS says.
- The memory layer: the allocator, reference counts, the layout of `str`, lists, maps, bytes and closures
  (`nls_core.h`). Compiled code is written against these layouts; they are the language's own representation.
- Context switching, atomics and the lock-free channels (`nls_task.h`, `nls_thread.h`). They need inline assembly,
  `__atomic` builtins and exact memory orders.
- `nls_crypto.h`, until the compiler can promise constant time (STATUS item 3).
- Byte-level primitives that the C compiler turns into vector code: `memchr`, `memcmp`, `memcpy` and the scans in
  `nls_json_*`. A Neuralese loop over `byte_at` is several times slower than these today.

Moves to Neuralese:

- Logic that sits on top of those primitives: parsers, encoders, formatting that is not a hot inner loop, protocol
  state machines, the tensor and data-loading logic above the kernels (STATUS item 1), and the string and collection
  methods in `nls_core.h` whose work is more than one primitive call (`split`, `replace`, `trim`, `lower`, `upper`,
  `chars`, `join` and the like).

The test for each function: if it is mostly a call to the C library or the OS, or its speed comes from one tight byte
loop, it stays; if it is control flow over those, it moves.

## How compiled code reaches runtime code written in Neuralese

There are three ways a program reaches the runtime today.

1. A library module declares `extern fn nls_x(...)` and calls it. Moving such a function is a change to the module
   alone, as std.json showed: the Neuralese replaces the declaration, both compilers compile it the same way, and
   `tests/selfhost/samec.py` stays byte-identical with no compiler change.
2. Both compilers lower a method of a built-in type to a call: `s.trim()` becomes `nls_str_trim(s)` in
   `codegen.py` and in `compiler/cgen.nls`.
3. Both compilers emit calls to the memory layer for every value (`nls_str_retain`, `nls_list_push_t`, ...).

Way 3 stays C, as above. For way 1 nothing new is needed. For way 2 there were three options:

- Lower the method to a call into a library module that every program imports implicitly. This lets the C compiler
  inline across the boundary, which is the real gain STATUS names. But neither compiler removes unused functions, so
  every program would carry and compile every runtime function, and both compilers would need the same implicit
  import to keep `samec` identical. Not now; it becomes the right choice when the compiler drops unused functions.
- Keep the C and write a Neuralese copy beside it for tests. Two copies drift. Rejected.
- Write the function in Neuralese, compile it to C once with `nlsc`, and keep the generated C in the runtime header
  it replaces. Chosen.

### The generated part

- Runtime modules live in `src/neuralese/runtime/nls/`, one per area (`str.nls` for the string methods). A function
  named `nls_x` is the C function `nls_x`, so the compilers' lowering reaches it unchanged; it keeps the C version's
  parameters, the line of the call last for a method that can fail. `nls_panic_at(line, msg)` stops the program with
  that line, as the C did.
- `nlsc rt MODULE HEADER` compiles the module to C without a `main` and without the pasted runtime, and writes it
  between two marker lines at the end of `HEADER` (`nls_core.h` for `str.nls`), replacing what was there. Every other
  name the module defines at file scope gets `nls_rt_` in front, so it cannot meet a name of the program the header
  is pasted into.
- Neither compiler's lowering changes, so `samec` is unaffected, every program and tool that pastes or includes
  `nls_core.h` gets the code with no change, and the Python bootstrap, which cannot run `nlsc`, uses the committed C.
- `tests/cases/selfhost/rtgen.nlt` fails when a header does not hold exactly what its module compiles to;
  `make regen` writes it again (with `nlsc rt`, for each module and header that `src/neuralese/runtime/nls/headers.txt`
  pairs; it was a Python script until December 14). The C in the generated part is never edited by hand. To move a
  function from C into a module: write it in the module, run `make regen` while the C version is still in the header
  (the compiler that runs it is built from that header), then delete the C version.
- Only the self-hosted compiler has `nlsc rt`; the Python compiler never builds the runtime.
- A module can call core functions through `extern fn` (`nls_find_from`, `nls_byte_at`). These primitives moved from
  `nls_sys.h` into `nls_core.h`, which every program has.

## Rules for every piece

- One area per pull request, merged on its own once `make test` and `make lint` pass.
- Same behaviour: same results, the same panic messages and line numbers, the same error positions. The existing
  tests stay as they are and pass.
- No slower: each piece is measured against the C it replaces, and the numbers go in the pull request and the
  changelog. When the Neuralese is slower, the compiler is fixed first (as with borrowed parameter fields for
  std.json) or the piece waits.
- What moved is listed in the changelog, and in `compiler/UPSTREAM.md` when it touches the compilers.

## First piece

`str.nls`: `trim`, `split`, `chars` and `ord` (with `nls_utf8_len`). Best of five runs against the C they replaced,
on the cloud machine: `trim` 11 ms to 5 ms (400,000 calls), `split` 105 ms to 95 ms (400,000 calls of 9 parts),
`chars` 56 ms to 41 ms (100,000 calls on 48 characters with accents and an emoji), `ord` 24 ms both (8 million
calls). `replace` stayed C at first: the Neuralese version was 16% slower, because each piece was sliced into a new
string before it was appended (see the second piece).

## Second piece

Quoting for printing and `replace`, in the same module. `nls_str_quote` (a str inside a list or struct) appends the
runs between escapes, so plain text is copied once instead of a byte at a time. `nls_bytes_repr` and `replace` write
into a `bytes` buffer through two small C primitives, `nls_bytes_add` (append part of a str without slicing it first)
and `nls_bytes_text` (the buffer as a str, unchecked), which is the fix the first piece was waiting for. Best of five
runs against the C, on the cloud machine while other tests ran: printing a list of four plain strings 115 ms to
47 ms and of four with escapes 81 ms to 71 ms (200,000 each), bytes of text 71 ms to 39 ms and of binary 115 ms to
74 ms, `replace` with matches 77 ms to 65 ms and without 97 ms to 91 ms (300,000 each; with no match the str itself
comes back, uncopied). `upper` and `lower` stay C: the Neuralese version was half as fast again, because every byte
goes through a checked store, where the C changes a copy in place.

## Third piece

std.json's scanners for literals and numbers (`nls_json_lit` and `nls_json_num`) move into `lib/std/json.nls`
itself, as private functions, since only std.json calls them. Best of three runs of `bench/json` at 500,000
records, while other tests ran: tree reads 218 ms to 207 ms, typed reads 145 ms both, writes unchanged. The scanner
for spaces (`nls_json_ws`) stays C: the same loop in Neuralese made typed reads 15% slower, in two different shapes,
and the cause is not found yet. The scanners that look at 8 bytes at a time and the number conversions stay C as
byte primitives.

## Fourth piece

The two hashes maps use, `nls_str_hash` for str keys and `nls_int_hash` for int keys, move into `str.nls`. They
reach the hash a str keeps through two one-line accessors, `nls_str_hash_get` and `nls_str_hash_put`, which is the
pattern decision 0019 sets for runtime memory, and wrap with std.bits' primitives and `>>>`. The C they compile to
is the same shape as the C they replace, and so is the speed: best of five runs of 400,000 str keys set and read,
81 ms to 79 ms, and of 400,000 int keys set and read four times, 51 ms both. The probing (`nls_map_slot`,
`nls_map_place`) stays C until it can be written the same way.

## Fifth piece

`int(s)` (`nls_str_to_int`) and `chr(c)` (`nls_chr`) move into `str.nls`. The parse adds the digits up below zero,
so the smallest int reads back and no check of C's `errno` is needed; it accepts and refuses exactly what `strtoll`
did, with the same message, on a table of 15 cases. `chr` writes its bytes into a new str through two accessors,
`nls_str_blank(n)` and `nls_str_put(s, i, b)`, since a `bytes` buffer cost a second allocation and was twice as
slow. Best of five runs: 1.2 million `int` calls 25 ms to 16 ms, 1.2 million `chr` calls 18 ms to 15 ms.

## Sixth piece

Map probing moves into `str.nls`: `nls_map_slot_str` and `nls_map_slot_int` find a key's slot, and
`nls_map_place_at` puts an entry in the first free slot. The C keeps the layout, growing and removing, and picks
the str or int version by the map's key type. The module reads the map through five accessors (decision 0019), which
take the map as `{str: int}`: every map is the same C struct, so that type names it for maps of any key and value,
and both checkers now let the runtime's own `nls_` externs take maps, as they already let them take tensors. Best of
seven runs of 200,000 str keys read five times with as many misses, 73 ms to 74 ms, and of int keys read ten times
with as many misses, 58 ms both.

## Seventh piece

The tensor views that copy nothing move into a second module, `tensor.nls`, compiled into `nls_tensor.h`:
`permute`, `transpose`, `t`, `slice`, `select`, `unsqueeze`, `squeeze` and `expand`. They read and write a view's
shape, strides, offset and count through one-line accessors (decision 0019), with `Tensor<f32>` naming the C type
every tensor shares; turning an axis like -1 into a position stays C's `nls_taxis`, which the reductions and the
rest of the tensor C still use. `nlsc rt` now puts the module's name in the names it gives (`nls_rt_tensor_`, and
`nls_rt_str_` for `str.nls`), so two modules can meet in one program. An error message is built in a function of its
own, which keeps each view small enough for the C compiler to inline; with the message inline, a chain of six views
was a third slower. Best of five runs of 500,000 each against the C: `permute` 7 ms both, `transpose` 5 ms both,
`slice` 5 ms to 6 ms, `select` 5 ms to 7 ms, `unsqueeze` 15 ms to 8 ms, `expand` 11 ms both; a chain of all six 35 ms
to 34 ms. Shapes, strides and all 16 errors are the same as the C's.

## Eighth piece

The facts about a tensor (`shape`, `strides`, `ndim`, `numel`, `len`, `dtype` and `device`) and the printing of a
tensor move into `tensor.nls` too. Printing keeps NumPy's summary of long axes and walks the elements by their
storage position; the text of one element stays C (`nls_tv_item_text`), since the shortest digits that read back as
the same float use `strtof`. `dtype` names come from string literals the compiler keeps static, so asking for a
`dtype` or a `device` no longer builds a string: 5 million of each take 24 ms against the C's 78 ms. Best of seven
against the C: printing a 1,000 element tensor 600 times 1,046 ms to 1,061 ms, `shape` a million times 15 ms both,
and `len`, `ndim` and `numel` the same. The output of a check printing tensors of eight element types, views,
empty tensors and summarized ones is byte for byte the C's, and so is the error of `len` on a tensor with no axes.
`is_contiguous` stays C, beside `nls_tcontig` that the copies use.

## Ninth piece

`equal` and `allclose` move into `tensor.nls`. They read elements through two accessors that give element i of a
tensor whose elements are in order (`nls_tv_flat_f`, `nls_tv_flat_i`); the copy that spreads two shapes to the shape
they broadcast to stays C (`nls_tv_spread`), beside the copies of the elementwise operations. The C chose float or
integer reading for every element; the Neuralese chooses once, so `equal` on 100,000 integers is 2.4 times as fast
(46 ms to 19 ms for 300 calls). Best of seven against the C, the rest the same: `equal` on 100,000 floats 48 ms both,
on a strided view 21 ms both, on six elements a million times 15 ms both, and `allclose` against a strided view 29 ms
both (written with the language's own `abs`, which compiles to `fabs`; with a branch for the absolute value it was 7%
slower). Results for NaN, infinities, broadcasting, empty tensors, views and low precision types, and the error for
shapes that do not broadcast, are the C's; both are now cases in `tests/cases/compiler/tensors.nlt`.

## Tenth piece

`max`, `min` and `argmax` over every element move into `tensor.nls`, and `mean` with them. They walk the tensor a
row of its last axis at a time, with one loop for each of float and integer elements and largest and smallest, so
the choice is made once a row and not once an element as in the C; a tensor whose elements are in order is one row.
The first NaN wins, and among equal elements the first in row-major order, as before. The sum stays C: its 16 lanes
added in double are what let a long `f32` sum run at memory speed, and `mean` calls it (`nls_t_sum_f`). The
reductions along one axis stay C too. Best of five against the C on 4,000,000 elements, 20 calls each: `max` and
`min` on `f32` 334 ms to 287 ms, `argmax` 160 ms to 135 ms, `max` on a transposed view 219 ms to 187 ms, `max` and
`min` on `i64` 231 ms to 173 ms, `max` on `bf16` (5 calls) 90 ms to 71 ms, `mean` 25 ms and 26 ms (the same C
sum), and a 3 by 4 tensor and its transpose a million times 141 ms to 104 ms. Results for NaN, infinities, ties,
views, low precision types and `i8` and `u8`, and the errors for empty tensors, are the C's; they are cases in
`tests/cases/compiler/tensors.nlt`.

## Eleventh piece

The reductions along one axis (`sum`, `mean`, `max`, `min` and `argmax` with an axis) and the scans (`cumsum`,
`cumprod`, `cummax`, `cummin`) move into `tensor.nls`: the choice of path, the walk over the result, the slices and
the errors. What runs per element stays C behind accessors: the loop that reduces one run of elements
(`nls_tv_reduce_into`, the one the reductions over every element in C use), one scanned row (`nls_tv_scan_row`),
and the elementwise kernels that combine whole slices (`nls_tv_combine`, `nls_tv_copy_into`). On a 2000 by 2000
`f32` tensor, best of five against the C: `sum` along each axis 20 times 66 ms and 64 ms, `max` 292 ms and 291 ms,
`argmax` 355 ms and 353 ms, `mean` 64 ms and 61 ms, `sum` and `min` on `i64` 107 ms and 109 ms, and alone, best of
seven, 10 `cumsum` along the last axis 66 ms both, along the first 43 ms both, and `cummax` 64 ms both; on a 3 by 4
tensor, four of them 300,000 times, 316 ms and 305 ms. In one program that ran every one of these in a row, the
scans measured about a fifth slower in Neuralese; they were the same with each of the other parts before them on
its own, and with all of them but the code after, which points to where the C compiler placed the code, and no memory
is kept (the sanitized build of the new cases finds no leak). Results for NaN, views, broadcast views, empty
tensors, low precision types and `i32`, and the errors for empty axes, axes out of range and integer overflow, are
the C's; they are cases in `tests/cases/compiler/tensors.nlt`.

## Twelfth piece

`reshape`, `view` and `flatten` move into `tensor.nls`: the check of the new shape, the size a `-1` stands for, the
copy of a tensor whose elements are not in order (`reshape` and `flatten`; `view` refuses it) and the strides of the
result. The accessors the other views use (`nls_tv_set_ndim`, `nls_tv_set_axis`) set the new axes; the copy is still the C's
`clone`. The count of the new shape saturates at the largest `int` where the C's multiplication wrapped, so a shape
whose product overflows is an error and never matches the tensor by chance; a size of 0 anywhere still makes the
count 0. Best of seven against the C: 2,000,000 `reshape` to three axes 91 ms and 81 ms, `view` with a `-1` 84 ms
and 66 ms, `flatten` of a contiguous tensor 34 ms and 23 ms, and 20 `reshape` of a transposed 2000 by 2000 tensor,
which copies, 206 ms and 200 ms. Results for views, broadcast views, slices, scalars, empty tensors, `bf16` and
`i64`, and every error, are the C's; they are cases in `tests/cases/compiler/tensors.nlt`.

## Thirteenth piece

`zeros`, `ones`, `full`, `arange`, `linspace` and `eye` move into `tensor.nls`: the checks, the counts, the values
and the making of the low precision types in `f64` or `i64` rounded once. The accessors make the new tensor
(`nls_tv_new_shape`, `nls_tv_new_line`, `nls_tv_new_square`), fill it (`nls_tv_fill_f`, `nls_tv_fill_i`) and store
one element (`nls_tv_store_f`, `nls_tv_store_i`, which keeps the C's check that an `i32` value fits). One part stays
C: the count of an integer `arange` (`nls_tv_arange_count_i`), whose span can need 65 bits, which `int` does not
have. The integer values are made by adding the step, so no value past the last is computed and nothing overflows.
A float `arange` whose count is not a number (infinity minus infinity) stops with the same message as the C, which
converted it to the smallest `int`. Best of nine against the C, each alone: 2,000,000 `linspace` of 8 numbers 103
ms and 98 ms, `eye(3)` 97 ms and 100 ms, `arange(8)` 98 ms and 97 ms, `zeros` of shape `[2, 3]` 117 ms and 116 ms;
20 times 10,000,000 elements, `arange` on `i64` 701 ms and 688 ms, on `f32` 406 ms and 408 ms, `linspace` 472 ms
and 411 ms, and `full` and `eye` of 3000 by 3000 576 ms and 570 ms. Results for every element type, signed zeros,
NaN, empty and scalar shapes and the ends of `int`, and every error, are the C's; they are cases in
`tests/cases/compiler/tensors.nlt`.

## Consequences

- Runtime logic is written, read and tested in Neuralese, which tests the language on its hardest code.
- The generated part is C that nobody edits by hand; a change starts in the `.nls` module.
- The gain STATUS names, inlining across user code and the runtime, waits for dead-function removal and the implicit
  import. This record does not block that; it moves the code into Neuralese first so that switching later is a
  change to how the code is reached, not a rewrite.
