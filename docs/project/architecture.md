# Architecture

::: info For contributors
This page is for people who read or change smolbrain's code. To learn deep learning with smolbrain, start with [the book](/book/).
:::

How the code in `src/smolbrain/` is organized, and the rules that keep it that way.

## Two floors

smolbrain has two APIs, stacked:

- **Top floor — `sb.Brain`.** The API that reads like a book. Most users never leave it.
- **Bottom floor — `sb.numbers` + autograd.** Tensors and gradients, for when the top floor is not enough.

Everything on the top floor is built *only* from the bottom floor. No shortcuts.

## Layers

```
src/smolbrain/
│
├── fr/            French translation layer                      ── top
├── llm/           Blabber, tokenizer, generation, summon, chat, LoRA
├── brain/         Brain: the API that reads like a book
├── training/      be_wrong_less, losses, optimizers, callbacks
├── observe/       prove_it, why, show_progress
├── storage/       the .smol file (safetensors)
├── efficiency/    memory estimates, squeezed numbers (quantization)
├── layers/        neurons, pattern_finder, pay_attention, ...
├── data/          datasets, loaders, augmentation
├── core/          numbers (tensors) + autograd
├── backend/       the math engines: NumPy, native (NumPy + C loops), gpu (CuPy)
├── hardware/      what the machine has: memory, cores           ── bottom
│
├── errors.py      errors that teach (usable everywhere)
└── _internal/     private helpers (usable everywhere)
```

### The one rule

**A package may import from packages below it, never above.**
`core` never knows that `Brain` exists. `layers` never knows about training.

This rule is not a convention: it is checked by [import-linter](https://import-linter.readthedocs.io/)
on every commit (`make imports`). The exact contract lives in `pyproject.toml`
under `[tool.importlinter]`.

Siblings on the same line (`training | observe | storage`, `layers | data`,
`backend | hardware`) must also stay independent of each other.

### Why this matters

- **Swappable engine.** Only `backend/` talks to NumPy: `backend/native.py` adds C (`kernels.c`, compiled at first use), `backend/gpu.py` swaps NumPy for CuPy. `sb.run_on()` switches engines without touching anything above.
- **Readable source.** Each package is a chapter. You can read `core/` without knowing `brain/` exists.
- **Testable.** Lower layers are tested in isolation, upper layers on top of them.

## Public API

- Users import from `smolbrain` (or `smolbrain.fr`) only.
- Anything not in `smolbrain.__all__` is internal and may change without notice.
- Modules and packages starting with `_` are private.

## Naming

- Every fun name has a serious alias pointing to the same function (see [ADR 0003](adr/0003-fun-names-with-serious-aliases.md)).
- French names live in `fr/names.py` and only map to English ones. `fr/translation.py` only translates (names, settings, errors and warnings): the French layer never computes anything itself.
