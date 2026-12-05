# Roadmap

Each milestone is a chapter of the book. A chapter is done when its code, tests,
dictionary entries and book page (English and French) all exist.

| # | Chapter | Package | Status |
|---|---|---|---|
| 0 | Project skeleton, errors that teach | `errors`, tooling | ✅ Done |
| 1 | Your brain is just numbers: tensors and autograd | `core`, `backend` | ✅ Done |
| 2 | The building blocks: neurons and activations | `layers` | ✅ Done |
| 3 | Being wrong less: losses, optimizers, training loop | `training` | ✅ Done |
| 4 | Building a brain: `sb.Brain` | `brain` | ✅ Done |
| 5 | What the brain learns from: datasets and loaders | `data` | ✅ Done |
| 6 | Checking its work: `prove_it`, `why`, plots | `observe` | ✅ Done |
| 7 | Keeping a brain around: `.smol` files | `storage` | ✅ Done |
| 8 | Seeing things: convolutions and pooling | `layers` | ✅ Done |
| 9 | Doing more with less: budget, mixed precision, quantization | `efficiency` | ✅ Done |
| 10 | Paying attention: embeddings, remembering order (RNN, GRU), attention, transformer blocks | `layers` | ✅ Done |
| 11 | Brains that write: Blabber, chopper (tokenizer), generation | `llm` | ✅ Done |
| 12 | Learning a bit more: pretrained brains (`summon`), talking (`talk`, `act_like`), LoRA, QLoRA | `llm` | ✅ Done |
| 13 | In French: `import smolbrain.fr`, French errors, a bard that writes Molière | `fr` | ✅ Done |
| 14 | Faster: a native engine (C loops for squeezed tables, `sb.run_on`) | `backend` | ✅ Done |

## Bonus chapters

Other kinds of brains. They are not on the way to the LLM, so they come after it,
and each one reuses what the book already built.

| # | Chapter | Package | Status |
|---|---|---|---|
| 15 | Copying itself: autoencoders and VAE (`sb.itself()`, `sb.unshrink`, `sb.fuzzy_middle`) | `layers`, `brain` | ✅ Done |
| 16 | Who knows whom: graph networks (GNN) (`sb.from_graph`, `sb.ask_the_neighbors`) | `data`, `layers` | ✅ Done |
| 17 | Making things up: GAN and diffusion (`sb.forger_and_detective`, `sb.less_noise`, `bro.dream`) | `brain` | ✅ Done |

## Later

Things a chapter promised, without a chapter of their own yet.

- **Messages in French.** Under `smolbrain.fr`, errors and warnings have French names, and the names in their advice are translated, but their sentences are still English (chapter 13). The plan: a catalog of messages, each with its two languages.
