# aik

**aik** is a composable runtime for AI workloads, written in Rust. It
implements the architecture described in *Composable OS Kernel Architectures
for Autonomous Intelligence* (Singh & Kothari, [arXiv:2508.00604](https://arxiv.org/abs/2508.00604)).
That covers tensor compute, a block memory pool, an ML-aware scheduler, a
hardware abstraction layer, and the RaBAB neurosymbolic reasoning engine.
All of it runs as safe user-space Rust instead of Linux kernel modules.

:::{note}
`aik` runs entirely in user space with `#![forbid(unsafe_code)]` in every
crate. {doc}`paper` explains why, and maps each idea in the paper to the
code that implements it.
:::

:::{tip}
New to the codebase, or here to learn? Start at {doc}`learn/index`.
:::

```{toctree}
:maxdepth: 2
:caption: Guide

getting-started
architecture
cli
paper
```

```{toctree}
:maxdepth: 2
:caption: Components

components/tensor
components/memory
components/scheduler
components/hal
components/neusym
```

```{toctree}
:maxdepth: 2
:caption: Learn

learn/index
```

```{toctree}
:maxdepth: 1
:caption: Project

development
```
