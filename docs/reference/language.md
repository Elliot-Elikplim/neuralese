# Language reference

Last updated: 13 December 2026.

This is the reference for Neuralese programs: files that start at `fn main()` and compile to native executables.
Tensor kernels (`main(x: [..]) -> y`) have their own [reference](kernels.md); the standard library is described in
[stdlib.md](stdlib.md).

```
struct Person { name: str, age: int, tags: [str] }

fn greet(p: Person) -> str {
    return "hello " + p.name + ", " + str(p.age)
}

fn main() {
    var people = [Person { name: "Ama", age: 30, tags: ["dev"] }]
    people.push(Person { name: "Kofi", age: 25, tags: [] })
    for p in people { print(greet(p), p.tags) }
}
```

```
neuralese run prog.nls            # build and run
neuralese build prog.nls -o prog  # native executable
neuralese c prog.nls              # the C it compiles to
```

## Types

| Type | What it is |
|---|---|
| `int` | 64-bit integer. Overflow stops the program (it never wraps silently). Literals: `42`, `1_000_000`, `0xff`, `0b1010`, `0o17` (see Integer literals below) |
| `float` | 64-bit floating point |
| `bool` | `true`, `false` |
| `str` | text in UTF-8, immutable; `+` joins. Escapes: `\n \t \r \0 \" \\` and `\u{e9}` for any Unicode character |
| `bytes` | raw bytes, growable, shared like lists; literals `b"GET \x00\xff"` take the string escapes and `\xNN` (see Bytes below) |
| `[T]` | a list of T, growable; lists are shared: two names can refer to the same list |
| `{K: V}` | a map (hash table) from K to V; K is `int`, `str` or `bool`; kept in insertion order; shared like lists |
| `Name` | a struct declared with `struct Name { field: type, ... }`; structs are values (copied on assignment) |
| `fn(A, B) -> R` | a function value: a named function, or a closure `fn(x) => ...`; `fn(A)` returns nothing |
| `Name` | an enum declared with `enum Name { Variant(types), ... }`; a value is one of its variants; enums are values |

### Integer literals

`_` may stand between digits: `1_000_000`, `0xffff_ffff`. A decimal literal is a value and must fit in an `int`. A
hex (`0x`), binary (`0b`) or octal (`0o`) literal is a bit pattern and may use all 64 bits, as in Java and Kotlin:
`0xffff_ffff_ffff_ffff` is `-1` and `0x8000_0000_0000_0000` is the smallest `int`. More than 64 bits is an error at
compile time.

Function parameters and results are written; local types are inferred (`let n = 3` is an `int`). An `int` is
accepted wherever a `float` is expected; the other way needs `int(x)`. An empty list needs its type once:
`var xs: [int] = []`, and so does an empty map: `var m: {str: int} = {}`.

## Enums and match

```
enum Shape {
    Circle(float)
    Rect(float, float)
    Empty
}

let s = Shape.Rect(2.0, 3.5)
match s {
    Circle(r) => print("circle", r)
    Rect(w, h) => print("area", w * h)
    Empty => print("nothing")
}
```

A variant holds zero or more values. An enum can refer to itself through a list (`Add([Expr])`), which is how trees
are written. `match` must cover every variant or end with `_`; a case that can never be reached is an error. Each
case is one statement or a `{ }` block, and `break`, `continue` and `return` inside it act on the enclosing loop
or function. Ints, strings and bools can be matched against literals (`200 => ...`, `"GET" => ...`); those need a
`_` unless every bool is listed. `Shape.Rect(...)` can be written `Rect(...)` in a pattern.

## Methods

```
impl Account {
    fn open(owner: str) -> Account { ... }       # no self: called as Account.open("Ama")
    fn describe(self) -> str { ... }             # reads the value: a.describe()
    fn deposit(var self, amount: int) { ... }    # changes it: a.deposit(5) needs a to be a var
}
```

`impl` works for structs and enums. A `var self` method changes the value it is called on, also when that value is
a list element (`accounts[0].deposit(7)`) or a field (`bank.main.deposit(7)`).

## Generics

```
struct Pair<A, B> { first: A, second: B }
enum Tree<T> { Node(T, [Tree<T>])  Leaf }

fn largest<T: Ord>(xs: [T]) -> T {
    var best = xs[0]
    for x in xs { if x > best { best = x } }
    return best
}

impl Stack<T> {
    fn new() -> Stack<T> { return Stack { items: [] } }
    fn push(var self, x: T) { self.items.push(x) }
}

let p = Pair { first: 1, second: "one" }      # Pair<int, str>, worked out from the fields
print(largest([3, 9, 2]), largest(["b", "z"]))
var s: Stack<str> = Stack.new()
```

Structs, enums, functions and `impl` blocks take type parameters. Type arguments are worked out from the
arguments, the fields or the type the value is going into (`let s: Stack<str> = Stack.new()`), so they are almost
never written at a use. Each generic is compiled once for every set of types it is used with, the way Rust and
C++ do it: a generic costs nothing at run time, and `largest<int>` is as fast as a hand-written `largest_int`.
`T: Ord` is a bound: it says what the body may do with a `T` (here, compare with `>`). A generic body is checked
once, against its bounds, so a missing bound is reported where the generic is written (`T is not known to implement
Ord, which > needs; add the bound T: Ord`) and a type without the trait is reported at the call (`P does not
implement Ord, which largest needs for T`). Structs and enums take bounds too: `struct Counter<K: Hash>`.

Because each set of types gets its own copy, a generic function cannot call itself with a type that grows at every
call (`f(x: T)` calling `f([x])`): that would need a new copy for `[T]`, `[[T]]` and so on without end. Copies made
from copies may nest 32 deep; past that the compiler stops with `generic instances nest more than 32 deep here`.

## Traits

```
trait Show {
    fn show(self) -> str
    fn shout(self) -> str { return self.show() + "!" }    # a default: used unless the impl writes its own
}

struct Point { x: int, y: int }
impl Show for Point {
    fn show(self) -> str { return "(" + str(self.x) + ", " + str(self.y) + ")" }
}

fn describe<T: Show>(x: T) -> str { return x.shout() }
print(describe(Point { x: 1, y: 2 }))                     # (1, 2)!
```

A trait names a set of methods. `impl Trait for Type` gives a type those methods; every method without a default
must be written, with the signature the trait declares, `Self` standing for the type. A bound such as `T: Show` or
`T: Ord + Show` lets a generic body call the trait's methods on a `T`, and every use of the generic is checked to
pass a type that implements them.

```
trait Monoid {
    fn empty() -> Self                                    # no self: a static method
    fn combine(self, other: Self) -> Self
}
impl Monoid for int {
    fn empty() -> int { return 0 }
    fn combine(self, other: int) -> int { return self + other }
}
fn concat<T: Monoid>(xs: [T]) -> T {
    var acc = T.empty()                                   # called through the type parameter
    for x in xs { acc = acc.combine(x) }
    return acc
}

struct Box<T> { v: T }
impl Show for Box<T: Show> {                              # a Box shows when what it holds shows
    fn show(self) -> str { return "Box(" + self.v.show() + ")" }
}

trait Named: Eq { fn name(self) -> str }                  # every Named type is also Eq
```

Traits can be implemented for structs, enums, generic types (with bounds on their parameters) and for `int`, `float`,
`bool`, `str` and `bytes`. A trait can require others (`trait Named: Eq`); a bound on it brings theirs. Traits are `pub` and
imported like types (`impl shapes.Area for Circle`, `T: shapes.Area`). An impl must be written in the module that
declares the trait or the one that declares the type, so two modules cannot give one type two different
implementations.

Built-in traits:

| Trait | Methods | Implemented by | Gives |
|---|---|---|---|
| `Eq` | `fn eq(self, other: Self) -> bool` | `int`, `float`, `bool`, `str`, `bytes`; any struct or enum with an impl | `==` and `!=` |
| `Ord: Eq` | `fn cmp(self, other: Self) -> int` (negative, 0 or positive) | `int`, `float`, `str`, `bytes`; any type with an impl | `<`, `>`, `<=`, `>=` |
| `Num` | | `int`, `float` | `+ - * / %` and unary `-` |
| `Hash` | | `int`, `str`, `bool` | use as a map key |

```
struct Version { major: int, minor: int }
impl Eq for Version { fn eq(self, o: Version) -> bool { return self.cmp(o) == 0 } }
impl Ord for Version {
    fn cmp(self, o: Version) -> int {
        let c = self.major.cmp(o.major)
        if c != 0 { return c }
        return self.minor.cmp(o.minor)
    }
}
print(Version { major: 1, minor: 2 } < Version { major: 1, minor: 10 })     # true
print(lists.sorted(versions))                                                  # std.lists.sorted needs Ord
```

### Deriving impls

`@derive(...)` before a struct or an enum has the compiler write the impls from its fields or variants:

```
@derive(Eq, Ord)
struct Version { major: int, minor: int }          # the same Eq and Ord as the impls written out above

@derive(Eq)
enum Shape {
    Dot
    Circle(float)
    Rect(float, float)
}
```

| Derive | What it writes |
|---|---|
| `Eq` | Equal when every field (struct) or the variant and every value it holds (enum) is equal |
| `Ord` | Fields compared in the order they are declared, the first difference decides; variants in the order they are declared, then their values |
| `json.Encode`, `json.Decode` | Typed JSON writing and reading; see [std.json](stdlib.md#typed-reading-and-writing) |

Field types can be anything with the trait, plus lists, maps (`Eq` only) and `Option` of such types, which the derive
compares element by element (`None` is below every `Some`). A generic type gets the trait when its parameters have it:
`@derive(Eq) struct Pair<T> { a: T, b: T }` is `impl Eq for Pair<T: Eq>`. A field whose type lacks the trait is an
error on that field's line. The derived code is ordinary Neuralese, added to the module that declares the type; it
runs on both back ends.

Attributes on fields and variants (`@json("id")`) are read by the derives that use them; one that no derive on the
type reads is an error.

## Closures and functions as values

```
fn make_adder(n: int) -> fn(int) -> int { return fn(x) => x + n }

let add10 = make_adder(10)
print(add10(5))                                       # 15
print(lists.map(words, fn(w) => w.upper()))           # w's type comes from words
print(lists.sorted_by_key(people, fn(p) => p.age))
let b = Button { label: "OK", on_click: fn(who: str) -> str { return who + " pressed OK" } }
print(b.on_click("Ama"))
```

`fn(x) => expression` and `fn(x: int) -> int { statements }`. Parameter and result types are taken from where the
closure goes (a parameter, a field, a typed `let`), so in calls they are rarely written; generic functions work them
out from the other arguments (`lists.map(xs, fn(x) => ...)` learns `x` from `xs` and the result from the body).
Named functions are values too (`apply(double, 5)`). Anything of a function type can be called: a variable, a
field, a list element, the result of a call (`make_adder(1)(2)`).

A closure copies the variables it uses when it is created, like Rust's `move` closures, so a closure made in a
loop keeps that round's values, and a closure cannot change a captured variable (a compile error says so). Lists,
maps and the lists inside structs are shared as everywhere else, so `fn() { log.push(x) }` adds to the caller's
list. A closure that captures nothing costs no allocation; one that does holds its captures in one counted block,
freed when the last copy of the closure goes.

## Threads

```
import std.os

fn part(lo: int, hi: int) -> int {
    var s = 0
    for i in lo..hi { s += (i * i) % 1000003 }
    return s
}

let total = 400000000
let n = os.cpus()                                     # processors this process may run on
var ts: [Thread<int>] = []
for k in 0..n {
    let lo = total / n * k
    var hi = total / n * (k + 1)
    if k == n - 1 { hi = total }
    ts.push(spawn(fn() => part(lo, hi)))              # each thread captures its own lo and hi
}
var sum = 0
for t in ts { sum += t.join() }
```

`spawn(f)` starts a thread that runs `f`, a function that takes no arguments, and returns a `Thread<T>`, where `T`
is what `f` returns (`Thread<void>` for nothing). `t.join()` waits for the thread to end and returns its result;
joining the same thread twice is an error. `t.is_done()` tells whether it has ended, without waiting.

Threads share nothing they can change. When `spawn` is called, the closure is copied for the new thread together
with everything it captured, all the way down: lists, maps, strings, bytes, structs, enums and other closures. The thread
works on its copy, so changes it makes are not seen by the caller and changes the caller makes are not seen by the
thread. The copy keeps the shape of the original: a list that appears twice is copied once and appears twice in the
copy, and a cycle stays a cycle. The result goes back to the joining thread as it is, without a copy, because the
thread that made it has ended. Copying takes time in proportion to what is captured, so a thread that needs only
part of a large list does best to capture just that part.

Because no two threads can reach the same list, map, string or bytes, a data race on them cannot be written. Strings,
lists, maps and closures keep their reference counts without atomic instructions, as in a program without threads.
The handles `Thread<T>`, `Channel<T>`, `Mutex<T>` and `Atomic` are the values two threads hold at once: they can be
stored, put in lists, sent on channels and captured by other threads, and their counts use atomic instructions.

### Channels

```
let jobs: Channel<str> = channel(16)        # holds at most 16; channel() has no limit
let t = spawn(fn() -> int {
    var n = 0
    for line in jobs { n += len(line) }     # receives until the channel is closed and empty
    return n
})
jobs.send("first")
jobs.send("second")
jobs.close()
print(t.join())                             # 11
```

`channel()` makes an unbounded channel and `channel(n)` one that holds at most `n` values (n of 1 or more); the type
it carries comes from where it goes (`let c: Channel<int> = channel()`). `c.send(v)` puts a copy of `v` in the channel,
waiting while a bounded channel is full; sending on a closed channel is an error. `c.recv()` waits for the next value
and gives `Some(v)`, or `None` once the channel is closed and empty. `c.try_recv()` does not wait (`None` when nothing
is there). `for v in c` receives until `None`. `c.close()` ends sending; values already sent are still received.
`c.len()` and `c.is_closed()` tell where it stands. Any number of threads may send and receive on one channel; each
value is received once, in the order it was sent by its sender.

### Mutex and Atomic

```
let counts = mutex([0, 0, 0])
let total = atomic(0)
var ts: [Thread<void>] = []
for k in 0..3 {
    ts.push(spawn(fn() {
        for i in 0..1000 {
            counts.with(fn(c) { c[k] += 1 })    # the list, changed in place while the lock is held
            total.add(1)
        }
    }))
}
for t in ts { t.join() }
print(counts.get(), total.get())            # [1000, 1000, 1000] 3000
```

`mutex(v)` makes a `Mutex<T>` guarding a copy of `v`. The value is reached only through a function that runs while
the lock is held: `m.with(f)` calls `f` with the value and returns a copy of what `f` returns; `m.update(f)` replaces
the value with what `f` returns (`counter.update(fn(n) => n + 1)`). `m.get()` returns a copy of the value and
`m.set(v)` stores a copy of `v`. The function must be written in the call (a closure or a named function), and it may
not use a list, map, bytes or function from outside, at any depth: with one of those it could keep part of the
guarded value after the lock is released, so the compiler stops it. Strings, numbers, structs of those, and handles
may be used; strings it uses are copied first. A `with` or `update` inside another on the same `Mutex` in the same
thread is an error, not a hang.

`atomic(n)` makes an `Atomic`, one int that any thread can change: `.get()`, `.set(v)`, `.add(d)` (returns the new
value; overflow is an error), `.swap(v)` (returns the old value), `.compare_and_set(expect, v)` (stores `v` only if the
value is `expect`; returns whether it did). Every operation is one atomic instruction, sequentially consistent.

A panic in any thread stops the whole program with exit code 101, as in a program with one thread. When `main`
ends, the program ends, including threads nobody joined. Each `print` writes its whole line at once, so lines from
different threads do not mix.

### Tasks

```
import std.os

fn fetch(name: str, ms: int) -> str {
    os.sleep_ms(ms)                                 # stands in for waiting on the network
    return name + " done"
}

var log: [str] = []
let a = task(fn() => fetch("a", 30))
let b = task(fn() => fetch("b", 10))
let ticker = task(fn() {
    for i in 0..3 {
        os.sleep_ms(8)
        log.push("tick " + str(i))                  # the same list main sees: no copy
    }
})
print(a.await, b.await)                             # a done b done, after 30 ms, not 40
ticker.await
print(log)                                          # ["tick 0", "tick 1", "tick 2"]
```

`task(f)` starts a task that runs `f`, a function that takes no arguments, and returns a `Task<T>`, where `T` is what
`f` returns. The task does not run at once: it runs the next time the current one waits. `t.await` waits for the task
to end and gives its result; awaiting the same task twice, or a task awaiting itself, is an error. `t.is_done()` tells
whether it has ended, without waiting.

A task waits in `.await`, in `os.sleep_ms`, in `Channel.recv` (and a `for` loop over a channel) on an empty channel,
in `Channel.send` on a full one, and in `thread.await`; while it waits, the other tasks of its thread run.
`os.sleep_ms(0)` lets the tasks that are ready run before the caller goes on. There are no async functions: any
function can call something that waits, and its callers are written as usual.

```
let jobs: Channel<int> = channel(16)
let worker = spawn(fn() -> int {                    # another thread sends; tasks on main receive
    for i in 0..1000 { jobs.send(i) }
    jobs.close()
    return 1000
})
var sums: [Task<int>] = []
for k in 0..4 {
    sums.push(task(fn() -> int {
        var s = 0
        for v in jobs { s += v }                    # waits as a task when the channel is empty
        return s
    }))
}
var total = 0
for t in sums { total += t.await }
print(total, worker.await)                          # 499500 1000
```

A task waiting on a channel is woken by whichever thread sends to, receives from or closes the channel.
`thread.await` waits for a `Thread<T>` like `join()` and gives its result, but lets the other tasks of the waiting
thread run meanwhile; `join()` holds up the whole thread. Either one, once, per thread: a second `await` or `join` is an
error. In a thread without tasks, these wait as before by holding up the thread.

While a task holds a `Mutex` (inside `with` or `update`), waiting holds up the whole thread instead, because another
task of the thread could need the same lock: a `Channel.recv` or `os.sleep_ms` there waits as it would without tasks,
and `.await` on a task that has not ended is an error.

Tasks run on the thread that started them, one at a time, and switch only where one waits. So tasks share lists,
maps and closures with each other and with the code that started them, exactly as functions on one thread do: `task`
copies nothing, and two tasks cannot change the same list at the same instant. What can happen is that another task
changes a shared list while this one waits, so code that reads a list, waits and then writes it back has to expect
that. A `Task` cannot reach another thread: a `Channel` or `Mutex` cannot hold one and a thread cannot return one (both
compile errors), and a `Task` inside a closure given to `spawn` or sent on a channel stops the program with the line.
To use several processors, start threads; each runs its own tasks.

When `main` returns, the program goes on running the main thread's unfinished tasks and ends when they have all
ended; a thread's function returning works the same way for that thread's tasks. A task nobody awaits still runs to
the end, and its result is dropped. If every task of a thread is waiting for another task of that thread, the program
stops with "deadlock" and the line. A task waiting on a channel or a thread could be woken by another thread, so as
long as one does, the thread sleeps instead (as a thread waiting on a channel nobody sends to does).

Each task has 256 KiB of stack. It is reserved address space: the system gives memory only for the pages a task
touches, usually one 4 KiB page, and a task that has been started but has not run yet has no stack at all. Going past
256 KiB stops the program with "stack overflow in a task"; deep recursion belongs on a thread or on the main stack.

## Errors as values: Option, Result and ?

Built in, and ordinary generic enums:

```
enum Option<T> { Some(T)  None }
enum Result<T, E> { Ok(T)  Err(E) }
```

```
fn parse_age(s: str) -> Result<int, str> {
    if s.len() == 0 { return Err("empty") }
    return Ok(int(s))
}

fn next_year(s: str) -> Result<int, str> {
    let a = parse_age(s)?          # an Err goes straight back to the caller
    return Ok(a + 1)
}
```

`Some(x)`, `None`, `Ok(x)` and `Err(e)` need no prefix. `v?` gives the value inside a `Some`/`Ok`, or returns the
`None`/`Err` from the function at once, releasing everything the function holds; the function must return an
`Option` (for an `Option`) or a `Result` with the same error type. Methods: `.is_some() .is_none() .is_ok()
.is_err() .unwrap() .expect(msg) .unwrap_or(default) .unwrap_err()`; a failed `unwrap` stops the program with
the line (`panic at line 9: unwrap on Err("empty")`). `match` takes them apart like any enum. They print as
`Some(3)`, `None`, `Ok(42)`, `Err("empty")`.

## Modules

One file is one module. `import` finds `name.nls` next to the importing file (then next to the main file, then in
the standard library for `std.` names); dots are folders.

```
# shapes/geometry.nls
pub struct Point { x: float, y: float }
impl Point {
    pub fn origin() -> Point { return Point { x: 0.0, y: 0.0 } }
    fn helper(self) -> int { ... }             # usable only inside geometry.nls
}
pub fn unit_circle() -> Shape { ... }

# app.nls
import shapes.geometry
import std.lists as L

fn main() {
    let p = geometry.Point { x: 3.0, y: 4.0 }
    print(p.dist(geometry.Point.origin()), L.sorted([3, 1, 2]))
}
```

Only `pub` functions, structs, enums and methods can be used from another module; a struct that is `pub` has all
its fields visible. Methods are added in the module that declares the type. Two modules can use the same names
(each module's names carry its path inside the compiler), imports can go in a circle, and a variable cannot take the
name of an imported module. Errors and panics in an imported file name it: `panic at util.nls line 2: ...`.
Generics work across modules: `lists.sorted` is compiled for each element type it is called with.

## Calling C: extern fn

```
extern fn nls_fs_read(path: str) -> str
extern fn nls_os_time_ms() -> int
```

An `extern fn` has no body: calls go to the C function of the same name, which must be linked into the program (the
system interface in `src/neuralese/runtime/nls_sys.h` is included automatically when a program declares any extern).
Parameter and result types are limited to `int`, `float`, `bool`, `str`, lists of those, and no result. The C side
borrows its arguments and returns an owned result; it reports failure through `nls_sys_error()`, which the
standard library turns into `Err` values. Extern names are not prefixed with their module, so two modules can
declare the same extern.

## Standard library

Written in Neuralese, in `lib/std/`. See [stdlib.md](stdlib.md).

## Maps

```
var counts: {str: int} = {}
for w in text.split(" ") { counts[w] = counts.get(w, 0) + 1 }
print(counts["the"], counts.has("dog"), len(counts))
for k in counts { print(k, counts[k]) }
```

`m[k]` reads (an error with the line if `k` is missing) and `m[k] = v` inserts or replaces; `m[k] += 1` and
`m[k].field = v` change a value in place. `for k in m` goes through the keys in insertion order, over a snapshot,
so the loop can add to or remove from `m`. Methods: `.has(k) .get(k, default) .remove(k)` (true if it was there)
`.keys() .values() .len() .clear()`.

Open addressing with linear probing; each slot keeps part of the key's hash so most probes never touch the key, and
a string computes its hash once. A lookup in a 1-million-entry map takes about 16 ns.

## Bytes

`bytes` is a growable buffer of raw bytes in one block of memory, for files, sockets, binary formats and
cryptography. Like a list it is shared: two names can refer to the same buffer, and a function that receives one can
change it; `.copy()` makes a separate one. An element reads as an `int` from 0 to 255, and storing anything outside
that range stops the program with the line.

```
let b = b"GET /\r\n"                 # a new buffer each time the literal runs
let h = bytes.from_hex("cafe").unwrap()
let z = bytes.zeros(4)                # four zero bytes
z.put_uint_be(0, 4, 3405691582)       # z is now b"\xca\xfe\xba\xbe"
b[0] = 103                            # b"gET /\r\n"
for x in b { print(x) }
print(b.find(b"\r\n"), h.hex(), bytes("é"), b"\xc3\xa9".to_str())   # Some(5) cafe b"\xc3\xa9" Some("é")
```

| | |
|---|---|
| `b"..."` | a literal: ASCII as written, other characters as UTF-8, the string escapes and `\xNN` for any byte |
| `bytes(x)` | from a `str` (its UTF-8 bytes), a `[int]` (each 0 to 255) or another `bytes` (a copy) |
| `bytes.zeros(n)`, `bytes.with_capacity(n)` | `n` zero bytes; an empty buffer with room for `n` |
| `bytes.from_hex(s)` | `Option<bytes>`: `None` unless `s` is an even number of hex digits |
| `b[i]`, `b[i] = v`, `b[i] += v`, `for x in b`, `len(b)` | elements as ints; indexes are checked |
| `==`, `!=`, `<`, `>`, `<=`, `>=` | contents compared byte by byte (`Eq` and `Ord`) |
| `.len() .push(v) .pop() .clear()` | |
| `.slice(a, b)` | a copy of bytes `a` to `b` |
| `.copy()` | a separate buffer with the same contents |
| `.extend(other)`, `.extend_str(s)` | adds to the end |
| `.find(sub)`, `.find_byte(v)` | `Option<int>`: the first position |
| `.starts_with(p)`, `.ends_with(p)` | |
| `.to_str()` | `Option<str>`: the text, if the bytes are valid UTF-8 |
| `.hex()`, `.to_list()` | lower-case hex; the bytes as a `[int]` |
| `.fill(v)`, `.resize(n)` | every byte set to `v`; the length changed to `n`, new bytes zero |
| `.copy_from(at, src)` | overwrites `src.len()` bytes from position `at`; they must fit |
| `.remove_front(n)` | drops the first `n` bytes |
| `.uint_be(at, n)`, `.uint_le(at, n)` | the unsigned integer in the `n` bytes (1 to 8) at `at`, big- or little-endian |
| `.put_uint_be(at, n, v)`, `.put_uint_le(at, n, v)` | writes `v` there; it must fit in `n` bytes |
| `.push_uint_be(n, v)`, `.push_uint_le(n, v)` | adds `v` as `n` bytes at the end |
| `.ct_eq(other)` | equality that takes the same time wherever the contents differ, for comparing secrets |

An 8-byte field holds all 64 bits, so a value with the top bit set reads back as a negative `int` with the same bits.
`bytes` cannot be a map key, because its contents can change.

## Tensors

`Tensor<D>` is an n-dimensional array of numbers in one block of memory, with the element type `D` fixed when the
program compiles and the shape a run-time value (up to 8 axes). The element types are `f32`, `f64`, `i32`, `i64` and
the low precision types below; the design is in [decision 0008](../decisions/0008-tensors.md).

```
let x = Tensor.from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])   # Tensor<f32>, shape [2, 3]
let b: Tensor<f64> = Tensor.rand([3], 42)                  # the type the value goes into picks the element type
let y = (x * 2.0 + 1).relu()                                # numbers broadcast; a new tensor each time
print(y)                                                    # Tensor<f32>[2, 3] [[3.0, 5.0, 7.0], [9.0, 11.0, 13.0]]
print(x.sum(), x.sum(0), x.mean(1, true), x.t().shape())    # 21.0 Tensor<f32>[3] [5.0, 7.0, 9.0] ... [3, 2]
let row = x.select(0, 1)                                    # a view: no copy
row.fill(0.0)                                               # x is now [[1, 2, 3], [0, 0, 0]]
```

Like lists and bytes, tensors are shared: a second name, a struct field or a function argument refers to the same
data. Views (`reshape`, `transpose`, `slice`...) share it too; `clone()` and `contiguous()` copy. `x += y` makes a
new tensor, like `x = x + y`; `x.add_(y)` changes `x` in place.

Rules. Shapes broadcast like NumPy: lined up from the right, a size of 1 stretches. Two tensors in one operation need
the same element type (convert with `.f32()` and the others). A number next to a tensor takes its element type; a
`float` with an integer tensor is a compile error. Integer tensors follow `int`'s rules: overflow and division by zero
stop the program with the line, and `/` truncates. A shape mismatch, an index out of range or a bad axis stops the
program with the line. Without a type to follow, float constructors make `f32` and constructors given only ints make
`i64`, like PyTorch. `==` and `<` do not apply to tensors; use `.equal(o)` or `.allclose(o)`.

| | |
|---|---|
| `Tensor.zeros(shape)`, `.ones(shape)`, `.full(shape, v)` | filled with 0, 1 or `v`; `shape` is a `[int]` |
| `Tensor.from(list)` | from a list of numbers, or nested lists of equal lengths |
| `Tensor.from_bytes(b, shape)` | from raw bytes as `.to_bytes()` gives them; `b` must hold exactly the elements of `shape` |
| `Tensor.arange(n)`, `.arange(start, end)`, `.arange(start, end, step)` | `start, start + step, ...` before `end` |
| `Tensor.linspace(a, b, n)`, `Tensor.eye(n)` | `n` evenly spaced floats from `a` to `b`; the identity matrix |
| `Tensor.rand(shape, seed)`, `Tensor.randn(shape, seed)` | uniform in [0, 1), normal; the same seed gives the same numbers everywhere |
| `.shape() .strides() .ndim() .numel() .dtype() .device() .is_contiguous()`, `len(t)` | `len` is the first size |
| `.at(i, j, ...)`, `.set(i, j, ..., v)`, `.item()`, `.to_list()` | one element; the only element; all of them, flat |
| `.to_bytes()` | the elements in order as `bytes`, each in its own width, little-endian: NumPy's `tobytes()` (ml_dtypes' for the low precision types); not for the packed `i4` and `f4e2m1` |
| `.reshape(shape)`, `.view(shape)` | a new shape with the same elements; one size may be `-1`; `view` never copies |
| `.transpose(a, b)`, `.permute(axes)`, `.t()` | axes swapped or reordered |
| `.slice(axis, start, end)`, `.select(axis, i)` | a range along one axis; one index, removing the axis |
| `.unsqueeze(axis)`, `.squeeze(axis)`, `.expand(shape)`, `.flatten()` | add or remove an axis of size 1; repeat axes of size 1 without copying; one axis |
| `.contiguous()`, `.clone()`, `.f32() .f64() .i32() .i64()`, `.f16() .bf16() .i8()` and the other element types | copies |
| `+ - * /`, unary `-` | elementwise, with tensors or numbers on either side |
| `.exp() .log() .sqrt() .tanh() .sigmoid() .sin() .cos() .pow(p)` | float tensors |
| `.abs() .relu() .maximum(o) .minimum(o) .clamp(lo, hi)` | `o` is a tensor or a number |
| `.fill(v) .copy_(src) .add_(o) .sub_(o) .mul_(o) .div_(o)` | in place; `src` and `o` broadcast to the tensor's shape |
| `.sum() .mean() .max() .min() .argmax()` | over all elements: a number (`mean` on float tensors) |
| `.sum(axis)`, `.sum(axis, keep)` and the same for `mean`, `max`, `min`, `argmax` | along one axis: a tensor; `keep` leaves the axis at size 1; `argmax` gives `Tensor<i64>` |
| `.cumsum(axis) .cumprod(axis) .cummax(axis) .cummin(axis)` | running totals along one axis, same shape |
| `a @ b`, `a.matmul(b)` | matrix product with NumPy's rules: the last two axes are matrices, axes before them are batches and broadcast, a 1-D left side is a row and a 1-D right side a column (that axis is left out of the result) |
| `.equal(o)`, `.allclose(o)`, `.allclose(o, rtol, atol)` | same shape and elements; `abs(a - b) <= atol + rtol * abs(b)` everywhere (defaults 1e-05, 1e-08) |

Axes can be negative (`-1` is the last). NaN propagates through `max`, `min`, `argmax`, `maximum`, `minimum` and
`relu`, as in NumPy. Sums of `f32` add in `f64`, so long sums stay accurate. `print` shows the element type, the
shape and the values, with the first and last three along each long axis once a tensor has more than 1000 elements.
The tensor runtime is added to a program's C only when the program uses tensors.

Matrix products. `@` binds like `*`. `f32` and `f64` products use a cache-blocked kernel; on x86-64 the program
carries AVX-512 and AVX2 versions and picks one from the CPU it runs on, and elsewhere uses a portable version
written with the C compiler's vector extensions. Products with about 2 million multiply-adds or more, and large
batches of small ones, are split across worker threads that the tensor runtime starts on first use;
`NLS_TENSOR_THREADS=n` sets how many (default: the number of CPUs). Integer products add in 64 bits: a product or a
running sum that overflows 64 bits stops the program, and so does a result that does not fit the element type (an
`i32` result past 2^31, an `i8` result past 127). Low precision floats are multiplied as `f32` and the result is
rounded once.

Low precision element types are stored in their own width and computed wider: an operation reads its operands as
`f32` (or `i64` for the integer types), computes, and rounds the result once to the element type. Conversions round
to nearest, ties to even, and match the [ml_dtypes](https://github.com/jax-ml/ml_dtypes) package, except that NaN
into `f4e2m1` stops the program.

| Type | Bits | Values | Past the largest value |
|---|---|---|---|
| `f16` | 16 | IEEE half: 5 exponent bits, 10 mantissa bits, largest 65504 | infinity |
| `bf16` | 16 | bfloat16: f32's exponent range, 7 mantissa bits | infinity |
| `f8e4m3` | 8 | OCP FP8 E4M3: largest 448, no infinity | NaN |
| `f8e5m2` | 8 | OCP FP8 E5M2: largest 57344 | infinity |
| `f4e2m1` | 4 | OCP FP4 E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives | saturates at 6; NaN stops the program |
| `i8`, `u8`, `i4` | 8, 8, 4 | -128 to 127, 0 to 255, -8 to 7 | stops the program |

4-bit types are packed two to a byte. Elements read from them are `float` or `int` like the wider types, sums over
all elements are worked out in `f64` or `i64`, and `print` shows each value in the fewest digits that convert back to
it (whole numbers in full: `448.0`, not `450.0`).

## GPU kernels

A function marked `@kernel` runs on an NVIDIA GPU, once per thread. The compiler turns it into PTX, which is kept in
the program and compiled by the NVIDIA driver when the program first launches a kernel; no CUDA toolkit is needed to
build or run it. The design is in [decision 0012](../decisions/0012-gpu.md), and `std.gpu` lists the GPUs. GPU
programs are built by the self-hosted compiler (the default); the Python compiler does not take them.

```
@kernel
fn saxpy(a: f32, x: Tensor<f32>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(x) { y[i] = a * x[i] + y[i] }
}

let xg = x.to("cuda")                             # a copy on GPU 0; "cuda:1" is the second GPU
let yg = y.to("cuda")
saxpy.launch((n + 255) / 256, 256, 3.0, xg, yg)   # blocks, threads per block, then the kernel's arguments
let got = yg.to("cpu")                            # waits for the kernel, then copies back
```

The grid and the block are an `int` or a list of 1 to 3 `int`s (x, y, z). A kernel's parameters are `i32`, `i64`,
`f32`, `f64`, `bool` and tensors of those number types or of `f16`, `bf16`, `f8e4m3` and `f8e5m2`; `int` and `float`
arguments are converted, and an `int` that does not fit an `i32` parameter stops the program. Inside a kernel:

- **Threads:** `thread_id(axis)`, `block_id(axis)`, `block_dim(axis)`, `grid_dim(axis)` and `global_id(axis)`
  (`block_id * block_dim + thread_id`), with the axis a literal 0, 1 or 2; all are `i64`.
- **Code:** `let`, `var`, assignment and `+=` and the like, `if`, `while`, `for i in a..b`, `break`, `continue` and
  `return`. Values are `i32`, `i64`, `f32`, `f64` and `bool`; there are no strings, lists or structs.
- **Tensors:** `x[i]` and `x[i] = v` with one flat index, and `len(x)`.
- **Narrow floats:** a tensor parameter or shared array may also hold `f16`, `bf16`, `f8e4m3` or `f8e5m2`. Reading
  an element gives an `f32` (exactly), and storing an `f32` rounds it to the element type to nearest, ties to even,
  with the same results as `.f16()`, `.bf16()` and the rest on the CPU: past the largest value `f16`, `bf16` and
  `f8e5m2` become infinity and `f8e4m3` becomes NaN. Arithmetic is in `f32`. See
  [decision 0035](../decisions/0035-kernel-narrow-types.md).
- **Shared arrays:** `let tile: Shared<f32> = shared(256)` at the top of the kernel's body makes an array that the
  threads of a block share (`f32`, `f64`, `i32`, `i64` or a narrow float, a length written as a number, 48 KiB at
  most in all). It is
  used as `tile[i]`, `tile[i] = v` and `len(tile)`, with the same index check as a tensor. `barrier()` waits until
  every thread of the block has reached it.
- **Tensor cores:** `frag_a(sa, row, col, ld)`, `frag_b(sb, row, col, ld)` and `frag_bt(sb, row, col, ld)` load
  16 x 16 and 16 x 8 pieces of shared `f16` or `bf16` arrays (16 x 32 and 32 x 8 for `f8e4m3` and `f8e5m2`, whose b
  is kept transposed and loaded with `frag_bt`); `var acc = frag_zero()`, `acc = mma(fa, fb, acc)` and
  `frag_store(c, acc, row, col, ld)` multiply them into 16 x 8 `f32` accumulators and store those. These run on a
  whole warp at once: they may not sit under a condition or loop that can differ between the threads of a warp, and
  the block must be a whole number of warps. On the CPU path the sums are added in k order with `fma`, so a GPU's
  can differ in the last bits. See [decision 0030](../decisions/0030-tensor-cores.md).
- **Functions:** the conversions `i32`, `i64`, `f32`, `f64`, `int` and `float`; `sqrt`, `abs`, `min`, `max`, `floor`,
  `ceil`, `exp`, `log`, `tanh`, `sin`, `cos` and `pow(x, y)`; `fma(a, b, c)`, which is `a * b + c` rounded once; the bit casts `f32_bits`, `f32_from_bits`, `f64_bits` and `f64_from_bits`; and functions
  marked `@device`.

A function marked `@device` is called from kernels and other `@device` functions, not from the host:

```
@device
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)) }
```

It takes and returns the kernel value types, returns a value on every path, and may not be generic, call itself
(directly or through others), use `barrier()` or declare shared arrays. `exp`, `log`, `tanh`, `sin`, `cos` and `pow`
are `@device` functions in `std.gpu`, written in Neuralese: within 1.1 ulps (`exp`, `log`) and 1.3 ulps (the others)
for `f32` and `f64`, with C's special cases, the same on every GPU and on the CPU. The designs are in
[decision 0014](../decisions/0014-kernel-features.md) and [decision 0021](../decisions/0021-gpu-tanh-sin-cos-pow.md).

A launch whose tensors are all on the CPU runs the kernel on the CPU, with the same checks, rounding and messages.
Threads run one after another, or, in a kernel with `barrier()`, one system thread per GPU thread of a block (1024
at most). It is meant for checking kernels and for machines without a GPU, not for speed. A launch that mixes CPU and
GPU tensors stops the program.

The rules are the CPU's. Integer overflow, division by zero, a shift count out of range and an index out of range
stop the program with the CPU's message, the kernel's line and the kernel's name. Float arithmetic rounds to nearest
with no fused multiply-add, as the CPU code does. A failed check ends its thread and is reported when the program next
waits for the GPU: a copy back to the CPU, `gpu.sync()`, `s.sync()` on a stream, or the end of the program.

A tensor moved to a GPU is contiguous. `reshape` and `view` work on it (they change only the shape, and the result
shares its memory). Elementwise arithmetic on `f32` and `f64` tensors runs on the GPU: `+ - * /`, unary `-`, `abs`,
`relu`, `sqrt`, `exp`, `log`, `sigmoid`, `maximum`, `minimum` and `clamp`, with numbers and broadcasting as on the
CPU, and `tanh`, `sin`, `cos` and `pow(p)` with a number `p`. The compiler makes each expression of them one kernel,
so `(x * y + 1.0).relu()` reads `x` and `y` once and writes the result once; on CPU tensors the same expression runs
one operation at a time as before. The results are the CPU's bit for bit, except `exp`, `log`, `sigmoid`, `tanh`,
`sin`, `cos` and `pow`, which use `std.gpu`'s own functions, within 1.3 ulps
([decisions 0017](../decisions/0017-gpu-elementwise.md) and [0021](../decisions/0021-gpu-tanh-sin-cos-pow.md)).
`i32` and `i64` tensors take `+ - * /`, unary `-`, `abs`, `relu`, `maximum`, `minimum` and `clamp` on the GPU with the
CPU's checks and messages for overflow and division by zero, and `x += y` (and `-=`, `*=`, `/=`) is one kernel with
`y`'s operations ([decision 0024](../decisions/0024-gpu-integer-elementwise.md)). `sum`, `mean`, `max` and `min`,
over every element or along an axis, run on the GPU for all four types, in one kernel with the elementwise
expression they are called on: `(x * x).mean(-1, true)` reads `x` once. Floats add in `f64` and integers in `i64`,
with the CPU's checks and messages; a sum can differ from the CPU's in its last bits, and an `f32` sum along an outer
axis is the more accurate `f64` sum rounded once ([decision 0028](../decisions/0028-gpu-reductions.md)). Conversions
between `f32`, `f64`, `i32`, `i64`, `f16`, `bf16`, `f8e4m3` and `f8e5m2` (`.bf16()`, `.f32()` and the rest) run on the
GPU as one kernel each, with the CPU's results bit for bit and its checks for values that do not fit
([decision 0041](../decisions/0041-gpu-conversions.md)). The other CPU
operations on tensors (indexing, `argmax` and other reductions, other views, printing the values) do not work on a
GPU tensor yet and say so; move it back with `.to("cpu")`. `t.device()` is `"cpu"` or `"cuda:N"`.

`a.matmul(b)` with both tensors on the same GPU runs there through NVIDIA's cuBLAS library, for `f32` and `f64`, with
the CPU's rules for shapes. Leading batch axes must be equal on both sides, or one side has none and is used for every
batch. cuBLAS is opened when a program first multiplies on the GPU: from the folders in `NLS_CUDA_LIBS` (separated by
`:`), the system's library path, the CUDA toolkit's folder, or a Python environment that has NVIDIA's wheels
(`nvidia-cublas-cu12`) or PyTorch; `NLS_CUDA_SEARCH=off` looks only in `NLS_CUDA_LIBS`, which is how the tests keep
a real cuBLAS or NCCL out of their runs. When it is not found, or `NLS_CUBLAS=off` is set, the product runs on kernels
written in Neuralese in `std.gpu` instead (`gpu.matmul_f32` and `gpu.matmul_f64`): 64 x 64 tiles of the result
in shared memory, each thread working out 4 x 4 of them with `fma`. Every element is the fma of its products in
order, so the result is the same on every GPU and on the CPU. They are the start of Neuralese's own matrix product,
measured against cuBLAS by `bench/gemm/run.py` ([decision 0016](../decisions/0016-own-gemm.md)); cuBLAS stays the
default where it is found until they are as fast.

For `f16`, `bf16`, `f8e4m3` and `f8e5m2` tensors, `a.matmul(b)` on a GPU always runs std.gpu's tensor-core kernels
(`gpu.matmul_bf16` and the like): the products are added in `f32` and each element of the result is rounded once to
the operands' type, as on the CPU, though in another order, so the last place can differ. They need a GPU of compute
capability 8.0 or later, 8.9 for FP8; on an older one the product stops with a message that says so, and `.f32()`
copies can be multiplied instead ([decision 0031](../decisions/0031-gpu-narrow-matmul.md)).

### Streams and graphs

GPU work goes on a stream: kernels, `matmul`, the collectives of `std.dist` and copies between tensors on one GPU
run in the order they were sent to their stream, and work on two streams may run at the same time. Until a program
says otherwise everything goes on each GPU's default stream, so it all runs in order. A copy between the CPU and a
GPU (`t.to(...)`, `gpu.copy_f32` from a CPU tensor) waits for the work on every stream of that GPU first. `std.gpu`
makes more streams, events that order them, and CUDA graphs, which record a step once and replay it without
launching each kernel again. The design is in [decision 0015](../decisions/0015-streams-graphs.md).

```
let s = gpu.stream("cuda")                         # a new stream on GPU 0
gpu.on(s, fn() { saxpy.launch(blocks, 256, 2.0, x, y) })   # GPU work inside goes on s
let e = gpu.event("cuda")
s.record(e)                                        # e is done once everything sent to s so far has run
gpu.default_stream("cuda").wait(e)                 # what is sent to the default stream from now on starts after that
s.sync()                                           # waits for s; stops the program if a kernel on it failed a check

let g = gpu.capture(s, fn() { step(x, y) })       # records step's GPU work into a graph; none of it runs yet
for i in 0..1000 { g.replay() }                    # runs the recorded work, on the current stream of g's GPU
gpu.copy_f32(x, batch)                             # a graph reads the same memory each time: copy new inputs in
g.release()                                        # frees the graph and the tensors it kept
```

Two streams are ordered only by an event: without `s.wait(e)`, work on one can run before, after or alongside work
on the other. Inside `gpu.capture` the work may only use the recording GPU, on the recording stream, and the
following stop the program with a message naming the step: waiting (`gpu.sync`, `s.sync`, `e.sync`), copying
between the CPU and a GPU, running a kernel on CPU tensors (that would run at once, on the CPU), making streams or
events, recording or waiting for events, and starting another capture. Tensors that the recorded work makes or uses
stay allocated until `g.release()`, so a replay never touches freed memory; `gpu.zeros_like_f32(t)` makes a zeroed
tensor on the current stream and can be used inside. On an NVIDIA driver older than CUDA 11.4 the rest of the GPU
works, and the first stream, event or graph stops the program saying what the driver lacks.

## Statements

```
let x = 1            # cannot be assigned again
let _ = f()          # runs f and drops its result; can be written any number of times
var y = 2            # can: y = 3, y += 1 (also -= *= /= %= &= |= ^= <<= >>= >>>=)
p.field = v          # p must be a var (or reached through a list element)
xs[i] = v
m[k] = v
if c { } else if d { } else { }
while c { }
for i in 0..n { }    # 0, 1, ..., n - 1
for x in xs { }
for k in m { }
match v { Pattern => statement, ... }
break  continue  return v
```

The right side of an assignment runs before the place it is stored in is found, so `xs[0] += grow(xs)` is safe
even when `grow` makes the list move in memory.

Statements end at a newline or `;`. Inside `( )`, `[ ]` and the `{ }` of a map or struct literal lines can be
broken freely, and the closing bracket can stand on its own line.

## Expressions

`+ - * /  %` (ints: `/` truncates and `%` takes the sign of the left side, like C and Rust),
`== != < > <= >=` (numbers, strings, bools for `==`/`!=`, and any type that implements `Eq` or `Ord`), `&& || !`
(short-circuit), `-x`.

Bitwise operators take two `int`s and give an `int`. They work on the 64-bit two's complement form of the number.

| | |
|---|---|
| `a & b`, `a \| b`, `a ^ b` | and, or, exclusive or of each bit |
| `~a` | every bit flipped: `~a` is `-a - 1` |
| `a << n` | bits moved left by `n`, zeros in from the right. Bits that leave at the top are dropped: this is not an overflow, so `1 << 63` is the smallest `int` |
| `a >> n` | bits moved right by `n`, copies of the sign bit in from the left (arithmetic): `-16 >> 2` is `-4`, `-1 >> 63` is `-1` |
| `a >>> n` | bits moved right by `n`, zeros in from the left (logical): `-1 >>> 60` is `15` |

The shift count `n` must be from 0 to 63. A count written as a number outside that range is an error at compile
time; any other count is checked when the program runs and stops it with `shift count 64 is out of range (0 to 63)`
and the line. None of these operators ever branches on the value, so they take the same time whatever the bits
are. A byte read from `bytes` is an `int` from 0 to 255, so `b[i] ^ k` works, and `b[i] ^= k` checks that the
result still fits in a byte. `std.bits` has rotations, bit counts, arithmetic modulo 2^64 and unsigned comparison.

Order, loosest first: `||`, `&&`, `== !=`, `< > <= >=`, `|`, `^`, `&`, `<< >> >>>`, `+ -`, `* / %`, then unary
`- ! ~`, then calls, `.field`, `[index]`. The bitwise operators bind tighter than comparisons, as in Rust and
unlike C: `x & 1 == 0` means `(x & 1) == 0`.

## Built-in functions and methods

| | |
|---|---|
| `print(a, b, ...)` | values separated by spaces, then a newline; lists and structs print in full |
| `len(x)` | length of a str, bytes, list or map |
| `str(x)` `int(x)` `float(x)` `bytes(x)` | conversions (`int("12a")` is an error with the line) |
| `sqrt exp log log1p sin cos tan floor ceil pow abs min max` | maths |
| `input()` | one line from standard input, without the newline (`""` at the end) |
| `exit(code)` | stop now with an exit code |
| `panic(msg)` | stop with `panic at line N: msg` and exit code 101 |
| `spawn(f)` | start a thread running `f` (no arguments); returns a `Thread<T>` ([Threads](#threads)) |
| `task(f)` | start a task on this thread running `f` (no arguments); returns a `Task<T>` ([Tasks](#tasks)) |
| Thread: `.join() .await .is_done()` | wait for the result (`.await` lets this thread's other tasks run); whether the thread has ended |
| `channel()` `channel(n)` | a `Channel<T>`, unbounded or holding at most `n` ([Channels](#channels)) |
| Channel: `.send(v) .recv() .try_recv() .close() .len() .is_closed()` | `recv` and `try_recv` give an `Option<T>` |
| `mutex(v)` | a `Mutex<T>` guarding a copy of `v` ([Mutex and Atomic](#mutex-and-atomic)) |
| Mutex: `.with(f) .update(f) .get() .set(v)` | `f` runs while the lock is held |
| `atomic(n)` | an `Atomic` int |
| Atomic: `.get() .set(v) .add(d) .swap(v) .compare_and_set(expect, v)` | each one atomic instruction |
| list: `.push(v) .pop() .len() .clear()` | |
| map: `.has(k) .get(k, d) .remove(k) .keys() .values() .len() .clear()` | |
| str: `.len() .contains(s) .starts_with(s) .ends_with(s) .split(sep) .trim() .upper() .lower() .replace(a, b)` | |
| str: `.find(s)` (an `Option<int>` byte position) `.slice(a, b)` (bytes a to b) `.chars()` (one str per Unicode character) `.bytes()` | strings are UTF-8; `len` counts bytes |
| `ord(c)` `chr(n)` | Unicode code point of a character, and back |
| int, float, str, bytes: `.cmp(x)`; also bool: `.eq(x)` | the built-in `Ord` and `Eq` methods (`3.cmp(5)` is -1) |

`main` takes nothing and returns nothing or an `int` (the exit code).

## Memory

Reference counting, decided by the compiler: every variable holding a string, list or struct with such fields owns
one count; temporaries are released at the end of their statement; leaving a block, a loop round or the function
releases what was declared there. Enum payloads, map keys and map values are counted the same way. Memory is
freed the moment nothing uses it: no garbage collector and no pauses.
Every test program is also run under AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer: no leaks, no
use after free.

## Errors

At compile time, with the line: syntax errors, unknown names and functions, wrong types, assigning a `let`, a
function that can end without returning, a struct or enum that contains itself, values computed and thrown
away, a `match` that misses a variant or has a case that can never be reached, calling a `var self` method on a
`let`, map keys of a type that cannot be hashed, type arguments that cannot be worked out, `?` in a function
that does not return an `Option`/`Result` of the right kind.

At run time, `panic at line N: ...` on standard error and exit code 101: integer overflow, division by zero, list
index out of range, pop from an empty list, a missing map key, failed conversions, `unwrap`/`expect` on
`None`/`Err`, a `slice` outside the string, `chr` of a number that is not a character, joining or awaiting a thread twice,
sending on a closed channel, a channel capacity below 1, locking a `Mutex` the thread already holds, awaiting a task
twice or from itself (or while holding a `Mutex`), a `Task` sent to another thread, every task of a thread waiting on
another (deadlock), a stack
overflow in a task, `panic(msg)`. A panic in any thread or task stops the whole program.

Recursion too deep for the main stack or a thread's stack stops the program on Linux with `panic: stack overflow` and
exit code 101, without a line. On other systems it ends in the system's own error for bad memory.

Measured speed is in [performance.md](../performance.md); planned features are in the [roadmap](../ROADMAP.md).
