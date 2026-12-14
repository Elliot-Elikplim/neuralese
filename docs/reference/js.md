# The JavaScript target

`neuralese js` compiles a program to one JavaScript file. It is stage 1 of the front-end work
([decision 0006](../decisions/0006-front-end-programs.md)): the language as it is today, with no components or pages
yet. The file runs on Node.js now; the browser output comes with stage 2.

```sh
neuralese js prog.nls -o prog.js     # write the JavaScript
node prog.js                         # run it
neuralese run --js prog.nls a b c    # compile and run with Node.js in one step
```

`run --js` finds Node.js on `PATH`, or at `NEURALESE_NODE`. Inside a project, `neuralese js` with no file compiles
`src/main.nls` with the project's dependencies, as `neuralese build` does.

## Same program, same results

A program compiled to JavaScript prints the same output, panics with the same message and line, and exits with the
same code as the native build. The test suite holds the two to that: every program test runs both builds and
compares them (set `NEURALESE_NODE=0` to run the native builds alone).

| Value | Native | JavaScript |
|---|---|---|
| `int` | 64-bit integer | a number up to 2^53, a BigInt beyond; all 64 bits are exact and overflow panics the same way |
| `float` | double | number; printed with the same shortest round-trip text (`0.1`, `1e+21`, `-0.0`, `inf`) |
| `str` | UTF-8 bytes | a string with one code unit per UTF-8 byte, so `len`, indexing, `slice` and `find` count bytes as natively; output is written as those bytes |
| `bytes` | buffer | `Uint8Array` with a length |
| struct | value | an object, copied on assignment, on the way into a list, map, enum or closure, and on the way out of a list or map |
| enum | value | an object that is never changed in place, so copies share it |
| list, map | shared | `Array`, `Map`, shared as natively |
| `?` on `Option` and `Result` | early return | an exception caught at the function's edge |

`input()` reads standard input, `main` returning an `int` sets the exit code, and a panic writes `panic at line N:
message` to standard error and exits with code 101.

## What the JavaScript target does not have

Modules that need the operating system stop the compile with the module's name:

```
std/fs.nls line 18: std.fs needs the operating system and has no JavaScript version (it calls nls_sys_error)
```

That covers `std.fs`, `std.io`, `std.os` and `std.http`, and any `extern fn` of your own. `std.strings`, `std.lists`,
`std.json`, `std.time` and `std.path` work on both targets. A browser module (`std.web`) and server functions that
run natively come with later stages of decision 0006.

Threads (`spawn`, `channel`, `mutex`, `atomic`) stop the compile the same way, for example
`threads (spawn) have no JavaScript version yet`. The bitwise
operators (`& | ^ ~ << >> >>>`) work on both targets, on the same 64-bit two's complement values; `std.bits` calls
native functions, so it is native only for now.

## Speed

Wall-clock time on the benchmark programs in `bench/programs`, best of three, including Node's start-up of about
25 ms (Node 22, the same machine for every column):

| Program | Native | Node.js | CPython |
|---|---|---|---|
| fib | 0.010 s | 0.054 s | 0.211 s |
| sieve | 0.032 s | 0.260 s | 1.090 s |
| records | 0.078 s | 0.119 s | 0.454 s |
| maps | 0.221 s | 0.774 s | 0.617 s |
| closures | 0.055 s | 0.267 s | 0.452 s |

The outputs agree on every program. Most of the maps time is Node's own `Map` with a million integer keys: the same
loops written by hand in JavaScript take 0.72 s.
