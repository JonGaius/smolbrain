# 0002 — NumPy first, behind a backend protocol

**Status:** Accepted · **Date:** 2026-12-04

## Context

Low resource usage ultimately needs native code (SIMD, quantized kernels, GPU).
Writing it first would delay everything else, and make the source much harder to read.

## Decision

- Start with pure Python + NumPy.
- All math goes through a `Backend` protocol (`backend/base.py`). Nothing outside `backend/` imports NumPy directly.
- Native backends (C, Metal, CUDA) come later, as alternative implementations of the same protocol.

## Consequences

- Slower than PyTorch at first, by design.
- The protocol must stay small, or every new backend becomes expensive.
