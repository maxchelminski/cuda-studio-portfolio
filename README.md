# CUDA Studio Portfolio

Hands-on GPU performance case studies authored by **Maximilian Chelminski** — built with CUDA C++, verified against independent double-precision CPU references, and packaged with standalone build and replay scripts.

## Case Studies

| Study | Topic | Summary | Folder |
| --- | --- | --- | --- |
| **Week 2 · Handwritten Digit Search** | Shared-memory tiling & 1×2 register tiling (GEMM) | Custom 2-output tiled GEMM beats naive by **1.42×–1.87×** across `K = 64` (digits & random) and `K = 256` with `rel_L2 ~ 1e-7` against FP64 | [`week2-digit-search/`](week2-digit-search/) |
