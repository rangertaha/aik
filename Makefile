# aik — common development tasks.
#
# Self-documenting: every target has a `## description` comment and `##@`
# lines start a section. Run `make` or `make help` to list them.

CARGO    ?= cargo
PYTHON   ?= python3
VENV     ?= .venv
MSRV     := $(shell sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)
VERSION  := $(shell sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)
BIN      := target/release/aik
BOOK_SRC := docs
BOOK_OUT := docs/_build/html
SPHINX   := $(VENV)/bin/sphinx-build
COV_MIN  := 90
PORT     ?= 8000

.DEFAULT_GOAL := help
.PHONY: help build release install run \
        test unit props e2e coverage coverage-html \
        fmt fmt-check lint deny msrv check ci \
        docs docs-serve api-docs \
        clean

##@ Help

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "aik $(VERSION)\nUsage: make \033[36m<target>\033[0m\n"} \
		/^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2 } \
		/^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) }' $(MAKEFILE_LIST)

##@ Build

build: ## Debug build of the whole workspace
	$(CARGO) build --workspace --locked

release: ## Optimized `aik` binary (target/release/aik)
	$(CARGO) build --release --locked

install: ## Install `aik` into ~/.cargo/bin
	$(CARGO) install --locked --path .

run: ## Run the CLI with ARGS, e.g. `make run ARGS="intent 'draw a red pixel at (1, 2)'"`
	$(CARGO) run -q --locked -- $(ARGS)

##@ Test

test: ## All tests: unit, property, e2e, CLI and docs (what CI runs)
	$(CARGO) test --workspace --locked

unit: ## Unit tests inside the library crates only
	$(CARGO) test --workspace --locked --lib

props: ## Property-based tests of every crate (proptest)
	$(CARGO) test --workspace --locked --test properties

e2e: ## End-to-end tests: cross-crate scenarios, the CLI binary and docs/cli.md examples
	$(CARGO) test --locked --test e2e --test cli --test docs

coverage: ## Line coverage summary; fails under 90% like CI (needs cargo-llvm-cov)
	$(CARGO) llvm-cov --workspace --locked --summary-only --fail-under-lines $(COV_MIN)

coverage-html: ## HTML coverage report, opened in the browser
	$(CARGO) llvm-cov --workspace --locked --html --open

##@ Quality

fmt: ## Format all code
	$(CARGO) fmt --all

fmt-check: ## Check formatting (fails if `make fmt` would change files)
	$(CARGO) fmt --all --check

lint: ## Clippy on all targets, warnings as errors
	$(CARGO) clippy --workspace --all-targets --all-features --locked -- -D warnings

deny: ## Advisories, licences, bans and sources (needs cargo-deny)
	$(CARGO) deny check

msrv: ## Check the workspace builds on the minimum supported Rust (rust-version in Cargo.toml)
	$(CARGO) +$(MSRV) check --workspace --all-targets --locked

check: fmt-check lint test ## Formatting, lints and all tests

ci: check api-docs deny msrv coverage docs ## Everything CI checks

##@ Documentation

$(VENV)/.installed: $(BOOK_SRC)/requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install -q -r $<
	@touch $@

docs: $(VENV)/.installed ## Build the Sphinx book (docs/_build/html), warnings are errors
	$(SPHINX) -W --keep-going -b html $(BOOK_SRC) $(BOOK_OUT)

docs-serve: docs ## Build the book and serve it on http://localhost:8000 (override with PORT=)
	$(PYTHON) -m http.server $(PORT) --directory $(BOOK_OUT)

api-docs: ## Build the rustdoc API reference (warnings are errors)
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --workspace --no-deps --locked

##@ Cleanup

clean: ## Remove build output and the built book
	$(CARGO) clean
	rm -rf $(BOOK_SRC)/_build
