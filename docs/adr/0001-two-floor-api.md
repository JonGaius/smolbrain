# 0001 — Two-floor API

**Status:** Accepted · **Date:** 2026-12-04

## Context

An API that reads like a book (`brain.be_wrong_less()`) is great for 80% of cases,
and a dead end for the rest: as soon as someone needs a custom layer or loss, a
sentence-like API becomes rigid.

## Decision

Two public floors:

- **Top:** `sb.Brain`, sentence-like, opinionated defaults.
- **Bottom:** `sb.numbers` and autograd, explicit and flexible.

The top floor is implemented only with the bottom floor. Users can drop down at any point
(custom `sb.Layer`, custom training loop) without leaving the library.

## Consequences

- Every top-floor feature must be expressible with bottom-floor tools.
- Two APIs to document and test.
