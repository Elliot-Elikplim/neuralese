# 0008. @derive: impls written by the compiler

Date: 2026-12-13. Status: accepted. The owner asked for typed JSON to need no hand-written code; this is the general
mechanism, with `Eq` and `Ord` as its first uses and the JSON derives next.

## Context

Typed reading and writing in std.json (the `Encode` and `Decode` traits) needs an impl per type that lists every
field twice: once to write it and once to match its key while reading. The same is true of `Eq` and `Ord` for any
type with more than one field. The code follows mechanically from the declaration, so the compiler should write it.

## Decision

**Syntax.** An attribute is `@name` or `@name(args)` on its own line or before the item, where an argument is a
dotted name, a string, a number, `true` or `false`, optionally `key = value`. Attributes go before a struct, an enum,
a field or a variant. The only struct and enum attribute is `@derive(Trait, ...)`; field and variant attributes
belong to the derives that read them.

```
@derive(Eq, json.Encode, json.Decode)
struct Order {
    @json("order_id") id: int
    items: [Item]
}
```

`@` was already a token and unused, and the form reads the same as Python decorators, which the people this
language is written for know.

**Expansion.** `derive.expand` runs on each module after every module is parsed and before names are resolved. A
derive is a Python function from the declaration to Neuralese source: an `impl Trait for Type` and any helper
functions (for lists, maps and `Option`, which have no `==` or `cmp` of their own). The source is parsed with the
ordinary parser and its declarations are added to the module. Each generated line carries the source line of the
field, variant or `@derive` it came from, so a type error in derived code is reported on the declaration that caused
it, as if the user had written the impl there.

Derives are registered by the program-wide name of the trait (`Eq`, `std.json.Encode`), so `@derive(json.Encode)`
works under any import alias, and the generated code names the trait's module through the same alias.

**Checking.** A derive names the attributes it reads; an attribute that no derive on the declaration reads is an
error, as is `@derive` of a trait that has no derive, the same trait twice, or a derive for the wrong kind of
declaration.

## Alternatives

- *Expanding after type checking*, with the field types known. It would let a derive pick code per resolved type,
  but every later pass would have to accept nodes that never went through the checker, and the C and JavaScript back
  ends would each need to know about derives. Expanding into source keeps all of that unchanged; what a derive
  needs to know about types it reads from the declaration as written.
- *A derive written in Neuralese* (procedural macros). Not until the language has a stable syntax tree to hand to
  user code; the self-hosted compiler (decision 0007) is the natural point to revisit this.
- *Rust's `#[derive(...)]`*: the same idea; `@` reads better next to the rest of the syntax and does not collide
  with comments, which start with `#`.

## Consequences

- New derives are a function and one line in `DERIVES`; Hash and a debug form, if the language gets those traits,
  go the same way.
- The self-hosted compiler (decision 0007) needs the same pass to compile programs that use `@derive`.
