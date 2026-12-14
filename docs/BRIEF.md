# Work brief

Date: 12 December 2026. Owner: Elliot Elikplim.

**What it is.** Neuralese is a statically typed, compiled programming language and its compiler. Programs compile
through C11 to native executables; tensor kernels compile to C or CUDA. It is for developers writing command-line
programs, servers and back ends, systems code and AI and ML code, on Linux first, then macOS and Windows.

**Architecture.** A compiler and toolchain, not a hosted service, so the web architecture types of the engineering
standard do not apply. The compiler is a Python package (`src/neuralese`) with a C runtime; the standard library is
written in Neuralese. Decisions are recorded in [decisions/](decisions/).

**Data.** The compiler reads source files and writes C files and executables. It holds no personal data and makes
no network requests. Programs built with it handle whatever data their authors give them; the standard library
bounds external input (HTTP head and body limits) and reports operating system errors as values.

**Design.** There is no graphical interface. The command line follows common compiler conventions (`check`,
`build`, `run`, exit codes 0, 1 and 2, errors as `file: line N: message`).

**Done for the first release (0.1.0).** The core language, generics, closures, modules and the standard library
listed in the [roadmap](ROADMAP.md); installable with `pip`; documented reference; tests passing in CI on Linux.
