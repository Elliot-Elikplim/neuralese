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

The first run downloads the Neuralese release of the same version for Linux on x86_64 (about 2 MB) from GitHub,
checks it against its published SHA-256 and keeps it in `~/.cache/neuralese` (or `$NEURALESE_CACHE`). Programs compile
through C, so a C compiler is needed too (`sudo apt install gcc`). On Windows, use it inside WSL.

GPU kernels need only the NVIDIA driver. The language guide, the standard library and the other ways to install
(an install script, `pip install neuralese`) are in the [repository](https://github.com/Elliot-Elikplim/neuralese).

Licensed under MIT or Apache-2.0, at your option.
