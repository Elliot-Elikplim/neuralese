# 0019. Reading runtime memory from Neuralese

Date: 2026-12-13. Status: accepted.

## Context

Decision 0018 moved the runtime's string methods, std.json's scanners and the map hashes into Neuralese, each one
faster than the C it replaced or left in C. What is left in the C runtime works on memory the language cannot name:
the slots and entries of a map, a list's element buffer, a tensor's shape and strides, the scheduler's run queue and
timers, the data loader's parts and rows. It also needs arithmetic the language checks on purpose: hashing
multiplies and shifts that wrap, and the shuffle in the data loader takes the high half of a 128-bit product.

## Options

1. Leave the rest in C. The compiler never sees into maps, tensors or tasks, so it cannot inline or specialise
   across them, which is the reason decision 0018 gave for porting at all.
2. Rewrite the collections as ordinary generic Neuralese types (`Map<K, V>` with fields and methods), and change
   both compilers to lower `{k: v}`, `m[k]` and `for k in m` onto them. Each map type is then specialised for its
   key and value. It is the largest gain and the largest change: both lowerings move at once, and samec must keep
   them byte for byte the same.
3. Runtime views, a language feature for runtime modules only: `extern struct` declares the layout of a C struct,
   `Raw<T>` reads and writes an element without a bounds check, and `wrapping` blocks turn off overflow checks.
4. Accessors: each field or element a module needs is one `static inline` C function next to the struct it reads
   (`nls_str_hash_get(s)` returns `s->hash`), declared `extern` in the module. Wrapping arithmetic uses std.bits'
   primitives, which are `static inline` too, and `>>>` for logical shifts.

## Decision

Option 4, area by area. It needs no change to either compiler, the C compiler inlines every accessor, and the map
hashes (0018's fourth piece) compile to the same C, at the same speed, as the C they replaced. An accessor reads or
writes one field or one element and does nothing else; anything with logic in it belongs in the module. Every area
keeps 0018's rules: one area per pull request, the same behaviour, measured against the C.

Option 3 comes back if accessor calls show up in a measurement, and option 2 once maps and lists are Neuralese
behind accessors, since the logic would then already be written. A C struct shared by many Neuralese types is named by one
of them: every map is one `nls_map`, so the map accessors take `{str: int}` and serve maps of any key and value, and
the checkers let the runtime's own `nls_` externs take maps for this. A struct no Neuralese type compiles to (the
scheduler's tasks, the data loader's parts) is the next limit: an opaque `extern type` for runtime modules is the
likely answer, decided when the first such area comes up.
