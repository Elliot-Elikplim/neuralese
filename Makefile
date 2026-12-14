# Developer tasks. Run `make help` for the list.
.PHONY: help test test-fast nlsc seed install npm nltest lint fmt bench regen clean

help:
	@echo "make test       run the whole test suite with nltest: the cases and the tests still in Python"
	@echo "make test-fast  run the compiler and std tests only"
	@echo "make nlsc       build the compiler, build/nlsc, from compiler/*.nls with the C seed in bootstrap/"
	@echo "make seed       make bootstrap/nlsc.c the C of today's compiler (once that C builds itself the same)"
	@echo "make install    install the neuralese command in PREFIX (default /usr/local) without Python or pip"
	@echo "make npm        put the compiler compiled to JavaScript, std and the runtime into npm/neuralese/lib"
	@echo "make nltest     build the test runner, build/nltest (build/nltest --help)"
	@echo "make lint       nlsc lint on the .nls sources, then ruff's lint and format check on the Python"
	@echo "make fmt        format the code with ruff"
	@echo "make bench      run the program benchmarks"
	@echo "make regen      compile the runtime code written in Neuralese into the runtime headers"
	@echo "make clean      remove caches and build output"

# The compiler, built from compiler/*.nls by bootstrap/build.sh with only a C compiler: the C seed in bootstrap/nlsc.c
# compiles today's sources (decision 0034). It is built again when its sources, the standard library, the runtime or
# the seed change.
NLSC_ENV = NEURALESE_STD=$(CURDIR)/lib/std NEURALESE_RUNTIME=$(CURDIR)/src/neuralese/runtime NEURALESE_PACKAGES=
NLSC_INPUTS = $(wildcard compiler/*.nls) $(shell find lib/std src/neuralese/runtime -type f) bootstrap/nlsc.c bootstrap/build.sh

nlsc: build/nlsc

build/nlsc: $(NLSC_INPUTS)
	@mkdir -p build
	@echo "building the Neuralese compiler from compiler/*.nls (bootstrap/build.sh)"
	@$(NLSC_ENV) BOOTSTRAP_KEEP=$(CURDIR)/build/nlsc.c bootstrap/build.sh $(CURDIR)/build/nlsc

# A new seed: the C that build/nlsc gives for compiler/*.nls, kept only when a compiler built from it gives the same C
# again. Needed when the compiler's sources use something the old seed cannot compile; otherwise left alone, as each
# new seed adds megabytes to the repository's history.
seed: build/nlsc
	@$(NLSC_ENV) build/nlsc c compiler/main.nls $(CURDIR)/compiler/main.nls > build/seed.c
	@cc -O0 -std=c11 -w -pthread build/seed.c -o build/seed -lm
	@$(NLSC_ENV) build/seed c compiler/main.nls $(CURDIR)/compiler/main.nls | cmp -s - build/seed.c || \
		{ echo "the new seed does not rebuild itself the same; bootstrap/nlsc.c is unchanged" >&2; exit 1; }
	@mv -f build/seed.c bootstrap/nlsc.c
	@echo "bootstrap/nlsc.c is now the C of today's compiler"

# The neuralese command and what it needs, in PREFIX/bin and PREFIX/lib/neuralese (bootstrap/install.sh). Needs only
# a C compiler and sh; bin/neuralese also runs straight from a checkout.
PREFIX ?= /usr/local

install: build/nlsc
	@sh bootstrap/install.sh "$(PREFIX)" build/nlsc

# The npm package's JavaScript compiler, standard library and runtime (npm/neuralese/build.sh, decision 0045). Needs
# node to check that the JavaScript compiler compiles itself the same.
npm: build/nlsc
	@sh npm/neuralese/build.sh build/nlsc

# The test runner, written in Neuralese (tests/runner, docs/decisions/0026-test-runner.md), built by build/nlsc.
nltest: build/nlsc
	@$(NLSC_ENV) build/nlsc c tests/runner/nltest.nls $(CURDIR)/tests/runner/nltest.nls > build/nltest.c.new
	@if grep -q '^error	' build/nltest.c.new; then cat build/nltest.c.new; exit 1; fi
	@if [ -x build/nltest ] && cmp -s build/nltest.c.new build/nltest.c; then mv -f build/nltest.c.new build/nltest.c; \
	else mv -f build/nltest.c.new build/nltest.c && cc -O2 -std=c11 -w build/nltest.c -o build/nltest -lm; fi

# nltest runs the cases and, beside them, the tests still written in Python (as pytest processes, several at once).
# NEURALESE_NLSC: the compiler the Python tests and tools use (src/neuralese/compiler/selfhost.py), so they build no
# other.
test: nltest
	@NEURALESE_NLSC=$(CURDIR)/build/nlsc build/nltest --nlsc $(CURDIR)/build/nlsc

test-fast: nltest
	@NEURALESE_NLSC=$(CURDIR)/build/nlsc build/nltest --nlsc $(CURDIR)/build/nlsc compiler std tests/compiler tests/std

# nlsc lint checks the Neuralese sources (decision 0040); ruff checks the Python that is left.
lint: build/nlsc
	@$(NLSC_ENV) build/nlsc lint compiler lib src tests examples bench site
	ruff check .
	ruff format --check .

fmt:
	ruff format .
	ruff check --fix .

bench: build/nlsc
	@NEURALESE_NLSC=$(CURDIR)/build/nlsc bin/neuralese run bench/programs/run.nls
	@NEURALESE_NLSC=$(CURDIR)/build/nlsc bin/neuralese run bench/json/run.nls

# The generated parts of the runtime headers, from the modules in src/neuralese/runtime/nls/ (headers.txt there pairs
# each module with its header). Run it after changing a module; tests/cases/selfhost/rtgen.nlt fails until then.
RT = $(CURDIR)/src/neuralese/runtime

regen: build/nlsc
	@grep -v '^#' $(RT)/nls/headers.txt | while read -r m h; do \
		[ -n "$$m" ] || continue; \
		$(NLSC_ENV) build/nlsc rt $(RT)/nls/$$m $(RT)/$$h || exit 1; \
	done

clean:
	rm -rf build dist .pytest_cache .ruff_cache bench/programs/*_c
	find . -name __pycache__ -prune -exec rm -rf {} +
