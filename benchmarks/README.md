# Benchmarks

Measured on one machine: Intel Core i5-6267U (2 cores / 4 threads), 16 GB RAM, macOS 12,
Python 3.10.11. The machine was busy (load average 4–10), so times move by ±20 %.
Intel Macs stop at PyTorch 2.2.2 (with `numpy<2`, `transformers<4.50`).

## 1. MNIST, against micrograd, tinygrad and PyTorch (`mnist/`)

Same arrays for everybody (`make_data.py` writes them from smolbrain), same network:
784-128-64-10, ReLU, cross-entropy, Adam lr=1e-3, batches of 32, 5 epochs, seed 0.
Peak memory with `/usr/bin/time -l`.

| | time, 5 epochs (median of runs) | accuracy | peak memory |
|---|---|---|---|
| smolbrain 0.1.0 (NumPy) | ~34 s (37.5, 40.8, 29.6, 30.3) | 97.78 % | 699 MB |
| PyTorch 2.2.2 (2 threads) | ~20 s (21.1, 22.3, 18.9, 16.9) | 97.43 % | 467 MB |
| tinygrad 0.11.0 (`CPU=1`) | ~119 s (118.9, 104.7, 125.8) | 97.67 % | 330 MB |
| micrograd 0.1.0 | 11.8 s per example → ~41 days, extrapolated | — | 921 MB for one example |

micrograd has no exp/log: timed on 20 examples with squared error on one-hot answers.
smolbrain's peak comes from loading MNIST (28 MB after import, 666 MB once loaded, nothing
more while learning): the loader keeps about three copies of the images.

Size (`loc.py`: non-blank lines that aren't comments, tests excluded):

| | lines of Python | installed, with dependencies |
|---|---|---|
| smolbrain | 11,416 (+102 of C) | 108 MB, of which 107 MB is NumPy (smolbrain itself: 1.5 MB) |
| micrograd | 108 | 24 KB (+ NumPy for the data) |
| tinygrad | 18,681 written by hand + 183,200 generated | 124 MB |
| PyTorch | 502,837 (+ 427,743 of C/C++ headers) | 766 MB |

## 2. SmolLM2-135M, against Hugging Face transformers (`smollm2/`)

The same three files, loaded by both. Five texts (English, French with accents, code,
numbers/emoji/URL, a ChatML conversation), two prompts.

- tokens: identical on 5/5 texts
- logits: largest difference 4.2e-5 to 8.6e-5, for logits of size 31–45; probabilities within 6.3e-6
- most likely next token: same 100 % of the time; top 5: same 100 %
- greedy generation, 40 tokens: identical on both prompts
- one forward pass: smolbrain 0.39–0.63 s, PyTorch 0.17–0.32 s

## 3. On Google Colab, with a graphics card (`colab_gpu.ipynb`)

The same two benchmarks, plus every engine on a graphics card: smolbrain's `gpu` engine
(CuPy), PyTorch on CUDA, tinygrad on CUDA. Upload the notebook to Colab, choose a GPU
runtime, then *Run all*. It saves `colab_results.json` and `colab_llm.json`.

`make_colab_notebook.py` writes the notebook: change that, not the `.ipynb`.

### Results: Tesla T4, 2 Xeon cores at 2.00 GHz (Colab, December 2026)

All of them in [`results/colab_t4.json`](results/colab_t4.json). Median of 3 runs at batch 32,
one run at batch 512.

| | batch 32 | accuracy | batch 512 | accuracy | memory on the card |
|---|---|---|---|---|---|
| smolbrain · numpy | 40.7 s | 97.80 % | | | |
| smolbrain · native | 38.5 s | 97.80 % | 5.0 s | 96.86 % | |
| smolbrain · gpu | 55.6 s | 97.73 % | 3.3 s | 96.86 % | 539 MB |
| PyTorch 2.14 · cpu | 22.5 s | 97.32 % | 2.6 s | 95.67 % | |
| PyTorch 2.14 · gpu | 14.0 s | 97.46 % | 1.1 s | 95.62 % | 239 MB |
| micrograd | ~15 days, extrapolated | | | | |

- At batch 32, smolbrain is **slower** on the card than on the processor: each multiplication
  is tiny, and the card waits for Python between two of them. At batch 512, the card wins
  (3.3 s against 5.0 s), with exactly the same accuracy as on the processor.
- The memory on the card is not measured the same way: PyTorch's is the most it used at once,
  smolbrain's is what CuPy kept in its pool (it keeps freed memory for later).
- PyTorch on the processor used 1 thread (`torch.get_num_threads()`); NumPy's BLAS may use both cores.
- tinygrad didn't run on this pass (its newer versions choose the device with `DEV=`; the
  notebook is fixed).
