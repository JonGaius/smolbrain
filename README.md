<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/public/logo-wordmark-dark.svg">
    <img src="docs/public/logo-wordmark.svg" alt="smolbrain" width="420">
  </picture>
</h1>

<p align="center"><strong>A tiny deep learning library that reads like a book.</strong><br>Small brain, low RAM.</p>

```python
import smolbrain as sb

brain = sb.Brain("digit guesser")
brain.looks_at(sb.image(28, 28))
brain.thinks_with(sb.neurons(128), sb.neurons(64))
brain.answers(sb.one_of(10))

brain.here_is_stuff(sb.datasets.digits())
brain.be_wrong_less(times=5)

brain.prove_it(test)
# right 98% of the time. wrong the rest. like everyone.
```

> ⚠️ **Status: pre-alpha.** The code above is the target API, not the current one.
> See the [roadmap](docs/project/roadmap.md) for what works today.

## Why

- **It reads like a book.** Every function says literally what it does. `be_wrong_less()` *is* training.
- **It runs on small machines.** Memory budgets, quantization and mixed precision are first-class, not an afterthought.
- **Its errors teach.** Every error says what went wrong *and* what to try.
- **No magic.** Anything smolbrain decides on its own can be explained with `.why()`.
- **Serious aliases.** Coming from PyTorch or Keras? `be_wrong_less()` is also `train()`.
- **Also in French.** `import smolbrain.fr as sb`, then `cerveau.se_tromper_moins(fois=5)`.

## Documentation

**[The book](https://jongaius.github.io/smolbrain/)**: learn deep learning by building smolbrain, one chapter at a time (English and French).

| | |
|---|---|
| [Dictionary (EN)](docs/reference/dictionary.md) | Every function, its serious alias, and what it really does |
| [Dictionnaire (FR)](docs/fr/reference/dictionnaire.md) | La même chose, avec l'API française |
| [Architecture](docs/project/architecture.md) | How the code is organized, and the rules that keep it that way |
| [Decisions](docs/project/adr/) | Why things are the way they are |
| [Roadmap](docs/project/roadmap.md) | What is built, what is next |

## Development

```bash
make install   # virtualenv + editable install + pre-commit hooks
make check     # format check, lint, types, architecture rules, tests
make docs      # the book, live at http://localhost:5173/smolbrain/
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
