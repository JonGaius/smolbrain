<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/JonGaius/smolbrain/main/docs/public/logo-wordmark-dark.svg">
    <img src="https://raw.githubusercontent.com/JonGaius/smolbrain/main/docs/public/logo-wordmark.svg" alt="smolbrain" width="420">
  </picture>
</h1>

<p align="center"><strong>A tiny deep learning library that reads like a book.</strong><br>Small brain, low RAM.</p>

```python
import smolbrain as sb

sb.same_luck(0)
learning, later = sb.split(sb.datasets.digits(), keep_for_later=0.2)

bro = sb.Brain("digit guesser")
bro.thinks_with(sb.flatten(), 128, 64)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=5)

bro.prove_it(later)
# right 11,399 times out of 12,000: 95.0%
# (always answering 1 would be right 11.1% of the time)

bro.keep("digits")   # sb.open("digits.smol") brings it back tomorrow
```

```bash
pip install smolbrain
```

> ⚠️ **Made to learn, not for serious projects.** smolbrain is here to understand how deep learning works,
> by reading and running every piece. For a real project, use [PyTorch](https://pytorch.org): faster, bigger,
> kept by thousands of people. The book ends with
> [the bridge from smolbrain to PyTorch](https://jongaius.github.io/smolbrain/book/to-pytorch).
>
> **Status: alpha.** Everything above works today (chapters 1 to 17 of the book), but names may still change.
> See the [roadmap](https://github.com/JonGaius/smolbrain/blob/main/docs/project/roadmap.md).

## Why

- **It reads like a book.** Every function says literally what it does. `be_wrong_less()` *is* training.
- **It runs on small machines.** Memory budgets, quantization and mixed precision are first-class, not an afterthought.
- **Its errors teach.** Every error says what went wrong *and* what to try.
- **No magic.** Anything smolbrain decides on its own can be explained with `.why()`.
- **Serious aliases.** Coming from PyTorch or Keras? `be_wrong_less()` is also `train()`.
- **Also in French.** `import smolbrain.fr as sb`, then `bro.se_tromper_moins(fois=5)`.

## Documentation

**[The book](https://jongaius.github.io/smolbrain/)**: learn deep learning by building smolbrain, one chapter at a time (English and French).

| | |
|---|---|
| [Dictionary (EN)](https://github.com/JonGaius/smolbrain/blob/main/docs/reference/dictionary.md) | Every function, its serious alias, and what it really does |
| [Dictionnaire (FR)](https://github.com/JonGaius/smolbrain/blob/main/docs/fr/reference/dictionnaire.md) | La même chose, avec l'API française |
| [Architecture](https://github.com/JonGaius/smolbrain/blob/main/docs/project/architecture.md) | For contributors: how the code is organized, and the rules that keep it that way |
| [Decisions](https://github.com/JonGaius/smolbrain/blob/main/docs/project/adr/) | Why things are the way they are |
| [Roadmap](https://github.com/JonGaius/smolbrain/blob/main/docs/project/roadmap.md) | What is built, what is next |

## Development

```bash
make install   # virtualenv + editable install + pre-commit hooks
make check     # format check, lint, types, architecture rules, tests
make docs      # the book, live at http://localhost:5173/smolbrain/
```

See [CONTRIBUTING.md](https://github.com/JonGaius/smolbrain/blob/main/CONTRIBUTING.md).

## License

[MIT](LICENSE)
