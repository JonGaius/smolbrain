# Contributing

## Setup

```bash
make install
```

This creates `.venv`, installs smolbrain in editable mode with dev tools, and installs the pre-commit hooks.

## Before opening a pull request

```bash
make check
```

It runs, in order: format check, lint (ruff), types (mypy, strict), architecture rules (import-linter), tests (pytest).

## Rules

1. **Respect the layers.** A package never imports from a package above it. See [docs/project/architecture.md](docs/project/architecture.md).
2. **Errors teach.** Raise a `smolbrain.errors` class, and fill `try_this` when there is something to try. A new sentence gets its French twin in `src/smolbrain/fr/messages.py` (same `{holes}`): `tests/unit/fr/test_messages.py` reads the code and says which one is missing.
3. **Names are honest.** A fun name must say what the function really does, and needs a serious alias.
4. **Update the dictionaries.** A new public name gets an entry in `docs/make_dictionaries.py` (a definition in English and in French), then `make dictionaries` writes both pages. It refuses names that aren't in the code.
5. **Tests come with the code.** `tests/unit/` mirrors `src/smolbrain/`.
6. **Big decisions get an ADR** in `docs/project/adr/`.
7. **The book follows the code.** A finished chapter gets its page in `docs/book/` and `docs/fr/livre/`. Run `make docs` to preview it.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `feat(core): add matmul backward`, `fix(errors): ...`, `docs: ...`.
