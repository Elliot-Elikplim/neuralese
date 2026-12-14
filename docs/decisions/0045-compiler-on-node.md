# 0045. The compiler on Node.js: web development on Windows and macOS without a C compiler

## Context

The compiler is written in Neuralese and builds from a C seed (decision 0034), so using Neuralese needs a C compiler
and a POSIX system. The npm package (`npx neuralese`) downloads the Linux release, and on Windows it could only tell
people to use WSL. People who build web apps with Neuralese (`neuralese web`, `build --web`) need no native code at
all: the web target is JavaScript, bundled by esbuild, which comes from npm. They still had to install a C compiler, or
WSL on Windows, to run the compiler itself.

The compiler already has a JavaScript back end (`compiler/jsgen.nls`, decision 0006). It refused the compiler's own
source for three reasons: the command line imports tensor code (`std.npy`, kernel inputs), the standard library's
operating system modules (`std.fs`, `std.os`, `std.io`) have no JavaScript version, and the web build ran shell
commands (`mktemp`, `rm -rf`, `cp -R`, `command -v`, `gzip | wc -c`) that do not exist on Windows.

## Decision

- **A host target.** `nlsc node FILE PATH` compiles a program to JavaScript for Node.js as a tool
  (`jsgen.generate_host`). It differs from `nlsc js` in two ways. An extern function that
  `runtime/nls_node.js` defines is called as it is; that file gives std.fs, std.os, std.io, std.bits and the hashes
  and random bytes of std.crypto on `node:fs`, `node:child_process` and `node:crypto`, with the native conventions
  (a failure leaves a message for `nls_sys_error()`, the C library's wording for the common error codes). And what has
  no JavaScript version (tensors, threads, tasks, an extern the Node runtime does not define) compiles to a call that
  panics when it runs, naming what it was, instead of stopping the compile. `nlsc js` and `nlsc web` are unchanged:
  programs for the browser or for `run --js` still get the error at compile time.
- **The compiler on Node.** `nlsc node compiler/main.nls` gives the whole compiler as one JavaScript file (about
  1.9 MB). It runs every command that needs only files and other programs: `check`, `c`, `js`, `web`, `build --web`,
  `run --js`, `new`, `lint`. It gives the same C and JavaScript as the native compiler, byte for byte, and compiles
  itself back to the same file; `npm/neuralese/build.sh` and `tests/cases/selfhost/node.nlt` check both.
- **Paths on Windows.** The compiler's path code is POSIX (`/` between parts, absolute paths start with `/`), and
  stays so. On Windows the Node runtime gives the working directory, the arguments that name files and the
  environment variables that hold a path as `/C:/Users/x`, and turns every path it hands to Node or to another
  program back into `C:/Users/x`. A program compiled this way never sees a backslash.
- **Programs without a shell.** std.os gets `exec(argv, env, dir, input)`, `exec_call(argv, env, dir)` and
  `platform()`. `exec` runs a program found on `PATH` with no shell between, in a folder, with extra environment
  entries and text on its standard input, and collects what it writes; `exec_call` shares this program's input and
  output instead. Natively they are `fork` and `execvp` (`nls_sys.h`); on Node, `spawnSync`, which runs a `.cmd` or
  `.bat` found on `PATH` through `cmd.exe` with each argument quoted. The web build (`webbuild.nls`), `run --js` and
  the folders the command line makes now use them and std.fs instead of shell commands: temporary folders, removing
  and copying folders, finding a program on `PATH` (`pkgutil`), and running esbuild and Tailwind. On Windows npm's
  `.bin` holds `.cmd` scripts, so a package's command is run as the file its script starts, with node. The gzipped
  size the build reports comes from `gzip` where there is one, else from Node's zlib, which gives the same size.
- **The npm package.** `make npm` (`npm/neuralese/build.sh`) puts `lib/nlsc.js`, the standard library and the
  runtime into the package. `bin/neuralese.js` runs the web commands (`js`, `web`, `build --web`, `run --js`) with
  it on every system, so they need no download and no C compiler anywhere. On Linux on x86_64 every other command
  still runs the native release, downloaded on first use as before. Elsewhere `check`, `c`, `new` and `lint` run on
  Node too, and the commands that build native programs say that they need the native compiler and where to get it.
  `NEURALESE_NPM=js` or `native` picks one way for every command.

## Alternatives

- **WSL only**, as before. It keeps one route, but asks a web developer on Windows to install a Linux system to run a
  compiler whose output is JavaScript.
- **The C compiler as WebAssembly.** `bootstrap/nlsc.c` built with a WebAssembly toolchain and run under Node's WASI.
  It needs another toolchain in the release, Node's WASI is still marked experimental, and WASI has no way to start
  another program, which the web build does to run esbuild.
- **A C compiler in the package** (TinyCC or `zig cc`) on Windows and macOS. It is a larger download for every user,
  and native programs on Windows still need the runtime ported first.

The compiler's own JavaScript back end needs none of these: the parts it lacked were the operating system functions,
which Node has, and a way to leave the tensor code out of the compiled compiler.

## Consequences

- `npx neuralese build --web app.nls` works on Windows and macOS with Node.js and the npm packages the web build
  already needed (React, react-dom, esbuild). CI runs the packed package on `windows-latest` and `macos-latest`.
- `neuralese dev` does not run on Node: its server runs connections as tasks (decision 0009), which have no
  JavaScript version. On Windows it waits for the native Windows build.
- Native programs (`build`, `run`) on Windows need the runtime ported to Windows (tasks, memory, threads, sockets);
  that is the next step.
- The npm package grows from one file to about 730 KB packed (3.4 MB unpacked): the compiler, the standard library
  and the runtime.
- Anything the compiler gains that the Node runtime cannot do (a new extern, threads in the front end) still compiles
  for Node and panics there when it runs. `selfhost/node.nlt` compiles the compiler with the result and catches a
  change to the commands it covers.
