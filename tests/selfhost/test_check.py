"""The self-hosted type checker (compiler/check.nls) against the Python one: the same types, the same typed tree and
the same errors.

compare.py checks the whole test corpus; these cases cover what the corpus rarely has: most of the error messages
typecheck.py gives, the thread handles, generic function values, the checks on closures given to a Mutex, methods
across modules, and components with their markup.
"""

from selfhost import dump

CASES = [
    # abs bad
    'fn main() { print(abs("a")) }\n',
    # assign bad
    "fn f() -> int { return 1 }\nfn main() { f() = 2 }\n",
    # assign change
    "fn main() { var x = 1\n x += 1.5 }\n",
    # assign temp field
    "struct P { x: int }\nfn mk() -> P { return P { x: 1 } }\nfn main() { mk().x = 2 }\n",
    # assign this
    "fn main() { var x = 1\n (x) = 2 }\n",
    # atomic args
    "fn main() { let a: Atomic<int> = atomic(1) }\n",
    # atomic args2
    "fn main() { let a = atomic() }\n",
    # atomic ok
    "fn main() { let a: Atomic = atomic(1)\n a.set(2)\n let b = a.add(3)\n let c = a.swap(4)\n let d = a.compare_and_set(4, 5)\n print(a.get(), b, c, d) }\n",
    # builtin arity
    "fn main() { print(len()) }\n",
    # builtin name
    "fn print(x: int) {}\nfn main() {}\n",
    # bytes static
    'fn main() { let b = bytes.zeros(4)\n let c = bytes.from_hex("00")\n print(b.len(), c) }\n',
    # call arity
    "fn f(a: int) {}\nfn main() { f(1, 2) }\n",
    # chan args
    "fn main() { let c: Channel<int> = channel(1, 2) }\n",
    # chan ok
    "fn main() { let c: Channel<int> = channel(4)\n c.send(1)\n let a = c.recv()\n let b = c.try_recv()\n c.close()\n print(c.len(), c.is_closed())\n for v in c { print(v) } }\n",
    # chan untyped
    "fn main() { let c = channel() }\n",
    # closure nothing
    "fn ap(f: fn() -> int) -> int { return f() }\nfn main() { print(ap(fn() { print(1) })) }\n",
    # closure void
    "fn main() { let f = fn() => print(1)\n let g: fn() -> int = fn() => print(1) }\n",
    # dup field
    "struct S { a: int, a: int }\nfn main() {}\n",
    # dup func
    "fn f() {}\nfn f() {}\nfn main() {}\n",
    # dup variant
    "enum E { A, A }\nfn main() {}\n",
    # enum count
    "enum E { A(int), B }\nfn main() { let e = E.A(1, 2) }\n",
    # enum novar
    "enum E { A, B }\nfn main() { let e = E.C }\n",
    # extern bad
    "extern fn f(m: {str: int})\nfn main() {}\n",
    # extern runtime map (decision 0019)
    "extern fn nls_map_scap(m: {str: int}) -> int\nfn main() { let m: {str: int} = {}\n print(nls_map_scap(m)) }\n",
    # extern ref
    "extern fn nls_os_pid() -> int\nfn main() { let f = nls_os_pid }\n",
    # field fn
    "struct H { f: fn(int) -> int }\nfn main() { let h = H { f: fn(x) => x + 1 }\n print(h.f(1)) }\n",
    # float bad
    "fn main() { print(float(true)) }\n",
    # float list
    "fn main() { let xs = [1, 2, 3.5]\n print(xs) }\n",
    # for bad
    "fn main() { for x in 5 { print(x) } }\n",
    # genum count
    "enum E<T> { A(T), B }\nfn main() { let e = E.A(1, 2) }\n",
    # genum novar
    "enum E<T> { A(T), B }\nfn main() { let e = E.C(1) }\n",
    # gfunc arity
    "fn id<T>(x: T) -> T { return x }\nfn main() { print(id(1, 2)) }\n",
    # gimpl dup
    "struct B<T> { v: T }\nimpl B<T> { fn get(self) -> T { return self.v } }\nimpl B<T> { fn get(self) -> T { return self.v } }\nfn main() {}\n",
    # gimpl field
    "struct B<T> { v: T }\nimpl B<T> { fn v(self) -> T { return self.v } }\nfn main() {}\n",
    # gimpl params
    "struct B<T> { v: T }\nimpl B { fn get(self) -> int { return 1 } }\nfn main() {}\n",
    # gimpl unknown
    "impl Q<T> { fn f(self) {} }\nfn main() {}\n",
    # gref bound
    "fn s<T: Ord>(x: T) -> T { return x }\nstruct P { x: int }\nfn main() { let f: fn(P) -> P = s }\n",
    # gref inner
    "fn id<T>(x: T) -> T { return x }\nfn ap<T>(x: T) -> T { let f: fn(T) -> T = id\n return f(x) }\nfn main() { print(ap(1)) }\n",
    # gref missing
    "fn k<T, U>(x: T) -> T { return x }\nfn main() { let f: fn(int) -> int = k }\n",
    # gref ok
    "fn id<T>(x: T) -> T { return x }\nfn main() { let f: fn(int) -> int = id\n let g: fn(int) -> int = id\n print(f(1), g(2)) }\n",
    # gref unknown
    "fn id<T>(x: T) -> T { return x }\nfn main() { let f = id }\n",
    # grow
    "enum L<T> { Nil, Cons(T, [L<[T]>]) }\nfn main() { let l: L<int> = L.Nil }\n",
    # gstatic arity
    "struct S<T> { v: [T] }\nimpl S<T> { fn new() -> S<T> { return S { v: [] } } }\nfn main() { let s: S<int> = S.new(1) }\n",
    # gstatic novar
    "struct S<T> { v: [T] }\nfn main() { let s = S.nope() }\n",
    # gstatic self
    "struct S<T> { v: [T] }\nimpl S<T> { fn get(self) -> int { return 1 } }\nfn main() { let s = S.get() }\n",
    # handle args
    "fn main() { let c: Channel<int, str> = channel() }\n",
    # has param fn
    "fn ap<T>(f: fn(T) -> T, x: T) -> T { let g: fn(T) -> T = f\n let c: Channel<T> = channel()\n return g(x) }\nfn main() { print(ap(fn(x) => x + 1, 1)) }\n",
    # hide type
    "struct P { x: int }\nfn f<P>(x: P) {}\nfn main() {}\n",
    # impl gargs
    "trait T { fn a(self) }\nstruct B<T> { v: T }\nimpl T for B { fn a(self) {} }\nfn main() {}\n",
    # impl native
    "impl Eq for int { fn eq(self, o: int) -> bool { return true } }\nfn main() {}\n",
    # impl native2
    "struct P { x: int }\nimpl Eq for P { fn eq(self, o: P) -> bool { return true }\n fn ne<U>(self) {} }\nfn main() {}\n",
    # impl no params
    "struct P { x: int }\nimpl P<T> { fn get(self) -> int { return 1 } }\nfn main() {}\n",
    # impl noparams
    "trait T { fn a(self) }\nstruct P { x: int }\nimpl T for P<U> { fn a(self) {} }\nfn main() {}\n",
    # impl tparams
    "trait T { fn a(self) }\nstruct P { x: int }\nimpl T for P { fn a<U>(self) {} }\nfn main() {}\n",
    # impl twice
    "trait T { fn a(self) }\nstruct P { x: int }\nimpl T for P { fn a(self) {} }\nimpl T for P { fn a(self) {} }\nfn main() {}\n",
    # impl two m
    "trait T { fn a(self) }\nstruct P { x: int }\nimpl T for P { fn a(self) {}\n fn a(self) {} }\nfn main() {}\n",
    # impl unknown
    "impl Nope { fn f(self) {} }\nfn main() {}\n",
    # impl unknown t
    "trait T { fn a(self) }\nimpl T for Nope { fn a(self) {} }\nfn main() {}\n",
    # index assign
    'fn main() { var s = "ab"\n s[0] = "c" }\n',
    # index bad
    "fn main() { let x = 1\n print(x[0]) }\n",
    # infer fail
    "struct B<T> { v: T }\nfn mk<T>() -> B<T> { return B { v: [] } }\nfn main() { let b = mk() }\n",
    # infer fail2
    "fn first<T>(xs: [T], f: fn(T) -> {str: T}, m: Option<T>) -> T { return xs[0] }\nfn main() { print(first([], fn(x) => {}, None)) }\n",
    # infer fail3
    "struct P { x: int }\nfn pick<T>(a: [T], b: P) -> T { return a[0] }\nfn main() { print(pick([], P { x: 1 })) }\n",
    # int bad
    "fn main() { print(int([1])) }\n",
    # io
    'fn main() { let s = input()\n if s == "x" { panic("no") }\n exit(0) }\n',
    # len bad
    "fn main() { print(len(1)) }\n",
    # list empty lists
    "fn main() { let xs = [[], []] }\n",
    # list mixed num
    "fn main() { let xs = [1, 2.5]\n let ys = [2.5, 1]\n print(xs, ys) }\n",
    # list nomethod
    "fn main() { let xs = [1]\n xs.nope() }\n",
    # main generic
    "fn main<T>() {}\n",
    # main params
    "fn main(x: int) {}\n",
    # map key bad
    "fn main() { let m: {float: int} = {} }\n",
    # map key lit
    "fn main() { let m = {1.5: 2} }\n",
    # map key param
    "fn f<T>(m: {T: int}) {}\nfn main() {}\n",
    # match float
    "fn main() { match 1.5 { _ => print(1) } }\n",
    # match lit enum
    "enum E { A, B }\nfn main() { match E.A { 1 => print(1)\n _ => print(2) } }\n",
    # match lit twice
    "fn main() { match 1 { 1 => print(1)\n 1 => print(2)\n _ => print(3) } }\n",
    # match twice
    "enum E { A, B }\nfn main() { match E.A { A => print(1)\n A => print(2)\n B => print(3) } }\n",
    # match var on int
    "fn main() { match 1 { Foo => print(1)\n _ => print(2) } }\n",
    # math
    'fn main() { print(sqrt(2), pow(2, 3), abs(-1), abs(-1.5), min(1, 2), max(1, 2.5), ord("a"), chr(65)) }\n',
    # method count
    "fn main() { let xs = [1]\n xs.push(1, 2) }\n",
    # method dup
    "struct P { x: int }\nimpl P { fn f(self) {} }\nimpl P { fn f(self) {} }\nfn main() {}\n",
    # method field
    "struct P { x: int }\nimpl P { fn x(self) -> int { return 1 } }\nfn main() {}\n",
    # min bad
    'fn main() { print(min(1, "a")) }\n',
    # mixed
    "fn main() { let x = 1 + 2.5\n let y = 2.5 * 2\n print(x, y, 1 < 2.5) }\n",
    # mod bad
    'fn main() { print(1.5 % "a") }\n',
    # mutex args
    "fn main() { let m = mutex() }\n",
    # mutex fn bad
    "fn main() { let m = mutex(1)\n m.update(fn(v: str) => v) }\n",
    # mutex fn var
    "fn main() { let m = mutex(1)\n let f = fn(v: int) => v\n m.update(f) }\n",
    # mutex lockable
    "enum E { A(int), B([int]) }\nstruct Q { e: E, q: [Q] }\nfn main() { let m = mutex(1)\n let e = E.A(1)\n let q = Q { e: e, q: [] }\n let r = m.with(fn(v: int) -> int {\n let z = q\n return v\n }) }\n",
    # mutex lockable ok
    "enum E { A(int), B(str) }\nstruct Q { e: E, n: int }\nfn main() { let m = mutex(1)\n let q = Q { e: E.A(1), n: 2 }\n let r = m.with(fn(v: int) -> int {\n let z = q\n return v\n }) }\n",
    # mutex ok
    "struct P { x: int }\nfn bump(v: int) -> int { return v + 1 }\nfn main() { let m = mutex(1)\n m.update(bump)\n m.update(fn(v) => v + 1)\n let r = m.with(fn(v) => v * 2)\n m.set(3)\n print(m.get(), r)\n let n = mutex(P { x: 1 })\n let s = n.with(fn(p) => p.x) }\n",
    # mutex void
    "fn f() {}\nfn main() { let m = mutex(f()) }\n",
    # needs targs
    "struct B<T> { v: T }\nfn main() { let b: B = B { v: 1 } }\n",
    # negate
    'fn main() { print(-"a") }\n',
    # no field
    "struct P { x: int }\nfn main() { let p = P { x: 1 }\n print(p.y) }\n",
    # no fields
    "fn main() { let x = 1\n print(x.y) }\n",
    # no targs
    "struct P { x: int }\nfn main() { let p: P<int> = P { x: 1 } }\n",
    # no value
    "fn f() {}\nfn main() { let x = f() }\n",
    # nomethod
    "fn main() { print(1.5.nope()) }\n",
    # opt arity
    "fn main() { let o = Some(1)\n print(o.unwrap(1)) }\n",
    # opt method bad
    "fn main() { let o = Some(1)\n print(o.nope()) }\n",
    # param nomethod
    "trait Z { fn zero() -> Self }\nfn f<T: Z>(x: T) -> T { return x.nope() }\nfn main() {}\n",
    # param op
    "fn f<T>(a: T, b: T) -> bool { return a < b }\nfn main() {}\n",
    # param static
    "trait Z { fn zero() -> Self }\nfn f<T: Z>() -> T { return T.nope() }\nfn main() {}\n",
    # param twice
    "fn f(a: int, a: int) {}\nfn main() {}\n",
    # pending err
    'struct B<T> { v: T }\nimpl B<T> { fn bad(self) -> int { return self.v + 1 } }\nfn main() { let b = B { v: "s" }\n print(b.bad()) }\n',
    # pending req
    "struct B<T: Ord> { v: T }\nfn mk<T>(x: T) -> int { return 1 }\nfn use_b<T: Ord>(x: T) -> int { let b = B { v: x }\n return 1 }\nfn main() { print(use_b(1)) }\n",
    # prim direct
    "impl int { fn twice(self) -> int { return self * 2 } }\nfn main() {}\n",
    # prim eq
    "trait T { fn eq(self, o: int) -> bool }\nimpl T for int { fn eq(self, o: int) -> bool { return true } }\nfn main() {}\n",
    # prim eq arity
    "fn main() { print(1.eq(1, 2)) }\n",
    # prim str dup
    "trait T { fn len(self) -> int }\nimpl T for str { fn len(self) -> int { return 1 } }\nfn main() {}\n",
    # print void
    "fn f() {}\nfn main() { print(f()) }\n",
    # redeclare
    "fn main() { let x = 1\n let x = 2 }\n",
    # ret nothing
    "fn f() { return 1 }\nfn main() {}\n",
    # ret value
    "fn f() -> int { return }\nfn main() {}\n",
    # self hide
    "struct S<P> { v: P }\nstruct P { x: int }\nfn main() {}\n",
    # self outside
    "fn f(x: Self) {}\nfn main() {}\n",
    # static novar
    "struct P { x: int }\nfn main() { let p = P.nope() }\n",
    # str nomethod
    'fn main() { print("a".nope()) }\n',
    # str ok
    'fn main() { let s = "ab"\n print(s.chars(), s.bytes(), s.find("a"), s.replace("a", "b"), s.slice(0, 1), s.split(",")) }\n',
    # struct nofield
    "struct P { x: int }\nfn main() { let p = P { x: 1, y: 2 } }\n",
    # struct twice
    "struct P { x: int }\nfn main() { let p = P { x: 1, x: 2 } }\n",
    # struct unknown
    "fn main() { let p = Q { x: 1 } }\n",
    # super missing
    "trait A { fn a(self) -> int }\ntrait B: A { fn b(self) -> int }\nstruct S { x: int }\nimpl B for S { fn b(self) -> int { return 1 } }\nfn main() {}\n",
    # targ count
    "struct B<T> { v: T }\nfn main() { let b: B<int, str> = B { v: 1 } }\n",
    # thread void
    "fn w() { print(1) }\nfn main() { let t: Thread<void> = spawn(w)\n t.join()\n print(t.is_done()) }\n",
    # trait dup
    "trait T { fn a(self) }\ntrait T { fn b(self) }\nfn main() {}\n",
    # trait dup m
    "trait T { fn a(self)\n fn a(self) }\nfn main() {}\n",
    # trait is type
    "struct T { x: int }\ntrait T { fn a(self) }\nfn main() {}\n",
    # trait sig
    'trait T { fn a(self, xs: [int], m: {str: int}, f: fn(int) -> str, o: Option<int>) -> int }\nstruct P { x: int }\nimpl T for P { fn a(self, xs: [int], m: {str: int}, f: fn(int) -> str, o: Option<int>) -> str { return "" } }\nfn main() {}\n',
    # try bad
    "fn f() -> Option<int> { let x = 1? \n return None }\nfn main() {}\n",
    # umethod arity
    "struct P { x: int }\nimpl P { fn get(self) -> int { return self.x } }\nfn main() { let p = P { x: 1 }\n print(p.get(2)) }\n",
    # umethod private
    "struct P { x: int }\nimpl P { fn new() -> P { return P { x: 1 } }\n fn get(self) -> int { return self.x }\n fn bump(var self) { self.x += 1 } }\nfn main() { let p = P.new()\n print(p.new()) }\n",
    # umethod static self
    "struct P { x: int }\nimpl P { fn get(self) -> int { return self.x } }\nfn main() { print(P.get()) }\n",
    # umethod temp
    "struct P { x: int }\nimpl P { fn bump(var self) { self.x += 1 } }\nfn mk() -> P { return P { x: 1 } }\nfn main() { mk().bump() }\n",
    # unknown fn
    "fn main() { nope() }\n",
    # unknown fn2
    "fn main() { let x = foo(1) }\n",
    # unknown generic
    "fn main() { let p: Q<int> = 1 }\n",
    # unknown type
    "fn main() { let x: Nope = 1 }\n",
    # with wrong
    "fn g(s: str) -> int { return 1 }\nfn main() { let m = mutex(1)\n let r = m.with(g) }\n",
    # generic growing call
    "fn f<T>(x: T, n: int) -> int {\n if n == 0 { return 0 }\n return f([x], n - 1) }\nfn main() { print(f(1, 3)) }\n",
    # generic growing closure
    "fn f<T>(x: T, n: int) -> int {\n if n == 0 { return 0 }\n let g = fn() -> int => f([x], n - 1)\n return g() }\n"
    "fn main() { print(f(1, 3)) }\n",
    # generic growing fn value
    "fn f<T>(x: T, n: int) -> int {\n if n == 0 { return 0 }\n let h: fn([T], int) -> int = f\n return h([x], n - 1) }\n"
    "fn main() { print(f(1, 3)) }\n",
    # generic growing method
    "struct Box<T> { v: T }\nimpl Box<T> {\n fn deep(self, n: int) -> int {\n if n == 0 { return 0 }\n"
    " let b = Box { v: [self.v] }\n return b.deep(n - 1) }\n}\nfn main() { print(Box { v: 1 }.deep(3)) }\n",
    # generic deep but finite
    "".join(f"fn g{k}<T>(x: T) -> int {{ return g{k + 1}([x]) }}\n" for k in range(30))
    + "fn g30<T>(x: T) -> int { return 1 }\nfn main() { print(g0(1)) }\n",
    # comp ok
    'component App(title: str = "hi") {\n state n = 0\n let big = n > 3\n fn inc() { n += 1 }\n on mount { inc() }\n on change(n) { print(n) }\n view {\n <div class="a"><h1>{title}</h1><button on:click={fn() => inc()}>add</button>\n if big { <p>big</p> }\n </div>\n }\n}\n',
    # comp twice
    "component A() { view { <p>a</p> } }\ncomponent A() { view { <p>b</p> } }\n",
    # comp type name
    "struct A { x: int }\ncomponent A() { view { <p>a</p> } }\n",
    # comp two props
    "component A(x: int, x: int) { view { <p>a</p> } }\n",
    # comp children type
    "component A(children: int) { view { <p>a</p> } }\n",
    # comp dup name
    "component A(x: int) {\n state x = 1\n view { <p>a</p> }\n}\n",
    # comp state void
    "fn f() {}\ncomponent A() {\n state s = f()\n view { <p>a</p> }\n}\n",
    # comp state view
    "component A(children: View) {\n state s = children\n view { <p>a</p> }\n}\n",
    # comp fn generic
    "component A() {\n fn f<T>(x: T) {}\n view { <p>a</p> }\n}\n",
    # comp fn return
    "component A() {\n fn f() -> int { }\n view { <p>a</p> }\n}\n",
    # comp on twice
    "component A() {\n on mount { }\n on mount { }\n view { <p>a</p> }\n}\n",
    # comp on change
    "component A() {\n fn f() {}\n on change(f) { }\n view { <p>a</p> }\n}\n",
    # comp prop assign
    "component A(x: int) {\n fn f() { x = 2 }\n view { <p>{x}</p> }\n}\n",
    # comp let assign
    "component A() {\n state n = 1\n let m = n + 1\n fn f() { m = 2 }\n view { <p>{m}</p> }\n}\n",
    # comp embed bool
    "component A() {\n state b = true\n view { <p>{b}</p> }\n}\n",
    # comp markup for
    "component A() {\n state n = 3\n view {\n <ul>\n for x in n { <li>{x}</li> }\n </ul>\n }\n}\n",
    # comp unknown comp
    "component A() { view { <B /> } }\n",
    # comp fn as comp
    "fn B() {}\ncomponent A() { view { <B /> } }\n",
    # comp unknown element
    "component A() { view { <blink>x</blink> } }\n",
    # comp void children
    "component A() { view { <br>x</br> } }\n",
    # comp renamed attr
    'component A() { view { <p className="x">a</p> } }\n',
    # comp onclick
    "component A() { view { <button onClick={fn() => print(1)}>a</button> } }\n",
    # comp style
    'component A() { view { <p style="x">a</p> } }\n',
    # comp class type
    "component A() { view { <p class={1}>a</p> } }\n",
    # comp attr type
    "component A() { view { <p title={[1]}>a</p> } }\n",
    # comp unknown event
    "component A() { view { <p on:wobble={fn() => print(1)}>a</p> } }\n",
    # comp event type
    "component A() { view { <p on:click={1}>a</p> } }\n",
    # comp event on comp
    "component B() { view { <p>b</p> } }\ncomponent A() { view { <B on:click={fn() => print(1)} /> } }\n",
    # comp no prop
    "component B(size: int) { view { <p>{size}</p> } }\ncomponent A() { view { <B Size={1} /> } }\n",
    # comp children attr
    "component B(children: View) { view { <div>{children}</div> } }\ncomponent A() { view { <B children={1} /> } }\n",
    # comp no children
    "component B() { view { <p>b</p> } }\ncomponent A() { view { <B><p>x</p></B> } }\n",
    # comp needs prop
    "component B(size: int) { view { <p>{size}</p> } }\ncomponent A() { view { <B /> } }\n",
    # comp children ok
    "component B(children: View, n: int = 2) { view { <div>{children}{n}</div> } }\ncomponent A() {\n state xs = [1, 2]\n view {\n <B><p>x</p>\n for x in xs { <i>{x}</i> }\n </B>\n }\n}\n",
]


# A component from another module, used by name with its module in front.


def test_cases_cover_errors(tmp_path):
    errors = [dump.checked(src, None) for src in CASES]
    errors = [o for o in errors if o.startswith("error\t")]
    assert len(errors) >= 110
    assert len(set(o.split(": ", 1)[1].split(" ")[0] for o in errors)) >= 40
