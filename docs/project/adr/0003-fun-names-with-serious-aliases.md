# 0003 — Fun names, with serious aliases

**Status:** Accepted · **Date:** 2026-12-04

## Context

smolbrain's names describe literally what happens (`be_wrong_less`, `forget_on_purpose`,
`make_stuff_up`). That makes code read like a book, and is the point of the project.
But people coming from PyTorch/Keras look for `train`, `dropout`, `generate`.

## Decision

- Every fun name has a serious alias that points to the **same object** (not a wrapper).
- A French layer (`smolbrain.fr`) maps French names to the English ones, with no logic of its own.
- Fun names must be accurate: a joke that hides what the function does is rejected.

## Consequences

- Each concept has up to three names (fun, serious, French). The dictionaries (`docs/reference/dictionary.md`, `docs/fr/reference/dictionnaire.md`) are the source of truth.
- Tests must check that aliases are identical objects.
