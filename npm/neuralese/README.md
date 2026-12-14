# neuralese

The [Neuralese](https://github.com/Elliot-Elikplim/neuralese) programming language through npm: a statically typed
language that compiles through C to native executables, with GPU kernels written in the language itself.

```
npx neuralese run hello.nls
```

or install the command:

```
npm install -g neuralese
neuralese --help
```

The package has two parts. The compiler compiled to JavaScript runs on Node.js on every system, with no download and
no C compiler: it runs the web commands everywhere, and on Windows and macOS also `check`, `c`, `new` and `lint`.

```
npm install react react-dom esbuild
npx neuralese build --web app.nls      # dist/index.html and one script
npx neuralese web app.nls -o app.mjs   # the JavaScript module
npx neuralese run --js prog.nls        # a program compiled to JavaScript, run by Node.js
```

Native programs (`neuralese run`, `neuralese build`) compile through C. For them, on Linux on x86_64, the first run
downloads the Neuralese release of the same version (about 2 MB) from GitHub, checks it against its published SHA-256
and keeps it in `~/.cache/neuralese` (or `$NEURALESE_CACHE`); a C compiler is needed too (`sudo apt install gcc`). On
Windows, native programs need WSL for now. `NEURALESE_NPM=js` or `NEURALESE_NPM=native` picks one part for every
command.

GPU kernels need only the NVIDIA driver. The language guide, the standard library and the other ways to install
(an install script, `pip install neuralese`) are in the [repository](https://github.com/Elliot-Elikplim/neuralese).

Licensed under MIT or Apache-2.0, at your option.
