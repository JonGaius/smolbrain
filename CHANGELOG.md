# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Chapter 2, "Neurons and layers": `sb.Layer` (`think`, `learnable`, `forget_blame`),
  `sb.neurons` (also `Dense` / `Linear`), `sb.flatten`, and the activations
  `ignore_negatives`, `smooth_ignore_negatives`, `squash01`, `squash_both_ways`,
  `into_percentages` (also `relu`, `gelu`, `sigmoid`, `tanh`, `softmax`).
- `Numbers`: comparisons, `tanh()`, `max()`.
- `sb.same_luck` (also `seed`), for repeatable random numbers.
- Chapter 1, "Your brain is just numbers": `Numbers` (tensors), `sb.numbers`, `sb.zeros`,
  `sb.ones`, `sb.random`, arithmetic with broadcasting, `@`, `sum`, `mean`, `reshape`,
  `flatten`, `transpose`, `exp`, `log`, and autograd (`find_who_to_blame`, `no_blame`),
  with serious aliases (`tensor`, `backward`, `grad`, `no_grad`, ...).
- `NothingToBlameError` (and `ErreurRienABlamer`).
- The NumPy backend, behind the `Backend` protocol.
- The book: a VitePress site in `docs/`, in English and French, with chapter 1.

- Project skeleton: `src` layout, layered architecture checked by import-linter.
- Errors and warnings that teach (`smolbrain.errors`), with French twins (`smolbrain.fr`).
- Dictionaries (EN/FR), architecture notes, first ADRs, roadmap.
- Logo: the pixel brain and the `smo\Bra!n` wordmark (`docs/public/`).
