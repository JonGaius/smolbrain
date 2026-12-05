import json, pathlib

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# smolbrain — benchmark on Google Colab (GPU)

The same benchmark as `benchmarks/` in the repo, run on a Colab machine.

**Before you start:** *Runtime → Change runtime type → T4 GPU* (or better), then *Runtime → Run all*.

What runs where:

| library | where it computes |
|---|---|
| smolbrain | CPU (`numpy`, `native`), then **GPU** (its `gpu` engine, through CuPy) |
| PyTorch | CPU, then **GPU** (CUDA) |
| tinygrad | CPU, then **GPU** (CUDA) |
| micrograd | CPU, a few examples only, then extrapolated |

The task: MNIST, a 784-128-64-10 network, ReLU, cross-entropy, Adam lr=1e-3, 5 epochs, seed 0.
Every library learns from the very same arrays (written by smolbrain).
Each run is its own Python process, so the memory figures don't mix.
""")

code(r"""
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "no GPU: Runtime > Change runtime type"
!lscpu | grep -E "Model name|^CPU\(s\)"
!free -h | head -2
""")

md("## 1. Install")
code(r"""
# smolbrain from GitHub: the graphics card engine is newer than the version on PyPI.
!pip install -q "smolbrain @ git+https://github.com/JonGaius/smolbrain" tinygrad micrograd

# CuPy: one only (two break each other). Keep Colab's own (cupy-cuda13x today),
# and add the CUDA libraries it needs from PyPI ([ctk]).
import subprocess, sys
from importlib import metadata

pip = lambda *args: subprocess.run([sys.executable, "-m", "pip", "-q", *args], check=True)
cupys = sorted({(d.metadata["Name"] or "").lower() for d in metadata.distributions()} & {"cupy-cuda11x", "cupy-cuda12x", "cupy-cuda13x"}, reverse=True)
keep = cupys[0] if cupys else "cupy-cuda12x"
if len(cupys) > 1:  # they share their files: remove the others, then put the one we keep back whole
    pip("uninstall", "-y", *cupys[1:])
    pip("install", "--force-reinstall", "--no-deps", keep)
pip("install", f"{keep}[ctk]>=14")
print("CuPy:", keep)
import torch, numpy, smolbrain
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "| numpy", numpy.__version__, "| smolbrain", smolbrain.__version__)
""")

md("## 2. The scripts\n\nSettings come from environment variables, so the same scripts run on CPU and GPU.")
code(r'''
%%writefile common.py
import json, os, resource, sys, time
import numpy as np

EPOCHS = int(os.environ.get("EPOCHS", 5))
BATCH = int(os.environ.get("BATCH", 32))
LR, SEED = 1e-3, 0


def data():
    m = np.load("mnist.npz")
    return m["xtr"], m["ytr"], m["xte"], m["yte"]


def report(lib, **kw):
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: kilobytes
    print("RESULT " + json.dumps({"lib": lib, "batch": BATCH, "epochs": EPOCHS, "peak_ram_mb": round(peak_mb), **kw}), flush=True)
''')

code(r'''
%%writefile make_data.py
# mnist.npz: the very arrays smolbrain learns from, for the other libraries
import numpy as np
import smolbrain as sb

train, test = sb.datasets.digits(), sb.datasets.digits(test_set=True)
np.savez(
    "mnist.npz",
    xtr=train.inputs.data.reshape(60000, 784).astype("float32"),
    ytr=train.answers.data.astype("int64"),
    xte=test.inputs.data.reshape(10000, 784).astype("float32"),
    yte=test.answers.data.astype("int64"),
)
print("mnist.npz written")
''')

code(r'''
%%writefile b_smolbrain.py
import os, time
from common import *
import smolbrain as sb

sb.run_on(os.environ.get("ENGINE", "numpy"), quiet=True)  # first: the data then loads there
train, test = sb.datasets.digits(), sb.datasets.digits(test_set=True)  # the arrays of mnist.npz
sb.same_luck(SEED)
bro = sb.Brain("mlp")
bro.thinks_with(sb.flatten(), 128, 64)
bro.answers(sb.one_of(10))
t = time.perf_counter()
bro.be_wrong_less(train, times=EPOCHS, bite_size=BATCH, step=LR, quiet=True)
train_s = time.perf_counter() - t
acc = bro.prove_it(test, quiet=True).score
extra = {"data_lives_in": type(train.inputs.data).__module__.split(".")[0]}  # "cupy": on the card
if sb.engine() == "gpu":
    import cupy
    extra["gpu_mb"] = round(cupy.get_default_memory_pool().total_bytes() / 2**20)
    extra["gpu"] = sb.backend.gpu.card_name()
where = "gpu" if sb.engine() == "gpu" else "cpu (" + sb.engine() + ")"
report("smolbrain", version=sb.__version__, device=where, train_s=train_s, acc=acc, **extra)
''')

code(r'''
%%writefile b_torch.py
import os, time
from common import *
import torch
from torch import nn

dev = torch.device(os.environ.get("DEVICE", "cpu"))
xtr, ytr, xte, yte = data()
torch.manual_seed(SEED)
# on the GPU, the whole of MNIST lives there (190 MB): no copy per batch
xtr, ytr, xte, yte = (torch.from_numpy(a).to(dev) for a in (xtr, ytr, xte, yte))
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss()
sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
sync()
t = time.perf_counter()
for _ in range(EPOCHS):
    order = torch.randperm(len(xtr), device=dev)
    for i in range(0, len(xtr), BATCH):
        rows = order[i : i + BATCH]
        opt.zero_grad()
        loss_fn(model(xtr[rows]), ytr[rows]).backward()
        opt.step()
sync()
train_s = time.perf_counter() - t
with torch.no_grad():
    acc = (model(xte).argmax(1) == yte).float().mean().item()
extra = {"gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20), "gpu": torch.cuda.get_device_name()} if dev.type == "cuda" else {"threads": torch.get_num_threads()}
report("pytorch", version=torch.__version__, device=dev.type, train_s=train_s, acc=acc, **extra)
''')

code(r'''
%%writefile b_tinygrad.py
# the device comes from the environment: DEV=CPU or DEV=CUDA (older tinygrad: CPU=1, CUDA=1)
import time
from common import *
import tinygrad
from tinygrad import Tensor, TinyJit, nn, Device

xtr, ytr, xte, yte = data()
Tensor.manual_seed(SEED)


class MLP:
    def __init__(self):
        self.l1, self.l2, self.l3 = nn.Linear(784, 128), nn.Linear(128, 64), nn.Linear(64, 10)

    def __call__(self, x):
        return self.l3(self.l2(self.l1(x).relu()).relu())


model = MLP()
opt = nn.optim.Adam(nn.state.get_parameters(model), lr=LR)


@TinyJit
@Tensor.train()
def step(x, y):
    opt.zero_grad()
    loss = model(x).sparse_categorical_crossentropy(y).backward()
    opt.step()
    return loss


rng = np.random.default_rng(SEED)
t = time.perf_counter()
for _ in range(EPOCHS):
    order = rng.permutation(len(xtr))
    for i in range(0, len(xtr) - BATCH + 1, BATCH):  # whole batches only: the JIT wants one shape
        rows = order[i : i + BATCH]
        step(Tensor(xtr[rows]).realize(), Tensor(ytr[rows].astype("int32")).realize()).realize()
train_s = time.perf_counter() - t
acc = (model(Tensor(xte)).argmax(1).numpy() == yte).mean()
report("tinygrad", version=getattr(tinygrad, "__version__", "?"), device=Device.DEFAULT.lower(), train_s=train_s, acc=float(acc))
''')

code(r'''
%%writefile b_micrograd.py
# micrograd works number by number (scalar autograd): a full epoch is out of reach.
# We time N examples (forward, backward, step), then extrapolate. Loss: squared error on one-hot
# (micrograd has no exp/log); the network is the same 784-128-64-10.
import os, time
from common import *
from micrograd.nn import MLP

N = int(os.environ.get("N", 5))
xtr, ytr, xte, yte = data()
model = MLP(784, [128, 64, 10])
t = time.perf_counter()
for k in range(N):
    out = model(list(map(float, xtr[k])))
    loss = sum((o - (1.0 if j == ytr[k] else 0.0)) ** 2 for j, o in enumerate(out))
    model.zero_grad()
    loss.backward()
    for p in model.parameters():
        p.data -= 0.01 * p.grad
per_example = (time.perf_counter() - t) / N
report("micrograd", device="cpu", s_per_example=per_example, train_s=per_example * 60000 * EPOCHS, extrapolated=True)
''')

code(r"""
!python make_data.py
""")

md("## 3. Run\n\n`run()` starts one script in its own process and keeps its `RESULT` line. Every run prints as it ends.")
code(r'''
import json, os, subprocess, sys
import pandas as pd

results = []


def run(name, script, repeat=1, **env):
    for _ in range(repeat):
        e = {**os.environ, **{k: str(v) for k, v in env.items()}}
        p = subprocess.run([sys.executable, script], env=e, capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line is None:
            print(f"✗ {name} failed\n", p.stdout[-2000:], p.stderr[-3000:])
            return
        r = {"run": name, **json.loads(line[7:])}
        results.append(r)
        print(f"✓ {name:28} {r['train_s']:9.1f} s   acc {r.get('acc', float('nan')):.4f}   RAM {r['peak_ram_mb']} MB"
              + (f"   GPU {r['gpu_mb']} MB" if "gpu_mb" in r else ""))


def table():
    df = pd.DataFrame(results)
    cols = [c for c in ["run", "batch", "train_s", "acc", "peak_ram_mb", "gpu_mb", "device", "data_lives_in", "version"] if c in df]
    out = df[cols].groupby(["run", "batch"], sort=False).agg(
        {c: ("median" if c in ("train_s", "acc", "peak_ram_mb", "gpu_mb") else "first") for c in cols[2:]})
    out["runs"] = df.groupby(["run", "batch"], sort=False).size()
    return out.round({"train_s": 1, "acc": 4})
''')

md("### Batch 32 (the same as on the Mac)\n\nAbout 10–15 minutes in all. Lower `REPEAT` to go faster.")
code(r'''
REPEAT = 3
gpu = torch.cuda.is_available()

run("smolbrain · numpy", "b_smolbrain.py", REPEAT, ENGINE="numpy")
run("smolbrain · native", "b_smolbrain.py", REPEAT, ENGINE="native")
if gpu:
    run("smolbrain · gpu", "b_smolbrain.py", REPEAT, ENGINE="gpu")
run("pytorch · cpu", "b_torch.py", REPEAT, DEVICE="cpu")
if gpu:
    run("pytorch · gpu", "b_torch.py", REPEAT, DEVICE="cuda")
run("tinygrad · cpu", "b_tinygrad.py", 1, DEV="CPU")
if gpu:
    run("tinygrad · gpu", "b_tinygrad.py", REPEAT, DEV="CUDA")
run("micrograd (extrapolated)", "b_micrograd.py", 1, N=5)
table()
''')

md(r"""
### Bigger batches (optional)

With batches of 32, a GPU spends its time waiting for Python, not computing.
With 512, it is closer to what it is made for. Accuracy drops a little with fewer steps: that is expected.
""")
code(r'''
for b in (512,):
    run("smolbrain · native", "b_smolbrain.py", 1, ENGINE="native", BATCH=b)
    run("pytorch · cpu", "b_torch.py", 1, DEVICE="cpu", BATCH=b)
    if gpu:
        run("smolbrain · gpu", "b_smolbrain.py", 1, ENGINE="gpu", BATCH=b)
        run("pytorch · gpu", "b_torch.py", 1, DEVICE="cuda", BATCH=b)
        run("tinygrad · gpu", "b_tinygrad.py", 1, DEV="CUDA", BATCH=b)
table()
''')

md("### Save the results\n\nDownload `colab_results.json` (folder icon on the left) to keep them.")
code(r'''
import platform
machine = {"cpu": platform.processor() or subprocess.getoutput("lscpu | grep 'Model name'").split(":")[-1].strip(),
           "cores": os.cpu_count(), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
json.dump({"machine": machine, "results": results}, open("colab_results.json", "w"), indent=1)
print(machine)
table()
''')

md(r"""
## 4. SmolLM2-135M: smolbrain against Hugging Face `transformers` (optional)

smolbrain downloads the model once (~540 MB); `transformers` then loads **the same files**.
The check is done on CPU in float32 on both sides, so the figures can be compared with the Mac's.
Then smolbrain runs it again on the graphics card, and is checked the same way; PyTorch too, for the time.
""")
code(r'''
%%writefile texts.py
TEXTS = [
    "The capital of France is Paris. It is known for the Eiffel Tower, museums and cafés.",
    "Le petit chat est très content : il a mangé des crêpes à la fraise, puis il s'est endormi.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
    "In 2024, 3.14159 × 2 = 6.28318; prices rose by 12% 🚀🔥 — see https://example.com/a?b=1",
    "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
]
PROMPTS = ["Once upon a time, in a small village,", "The three laws of thermodynamics are"]
''')

code(r'''
%%writefile llm_smolbrain.py
import os, sys, time, numpy as np
import smolbrain as sb
from smolbrain.core import no_blame
from texts import TEXTS, PROMPTS

engine = sys.argv[1] if len(sys.argv) > 1 else "numpy"
sb.run_on(engine)  # first: the model then loads there
bro = sb.summon("smollm2-135m")
with no_blame():
    bro(sb.numbers([bro.chopper.numbers(TEXTS[0])]))  # warm-up (the card compiles its kernels)
out = {}
for i, text in enumerate(TEXTS):
    ids = bro.chopper.numbers(text)
    with no_blame():
        t = time.perf_counter()
        scores = bro(sb.numbers([ids])).data
        out[f"t{i}_s"] = time.perf_counter() - t
    out[f"ids{i}"] = np.array(ids)
    out[f"logits{i}"] = np.asarray(scores, dtype=np.float32)[0]
for j, prompt in enumerate(PROMPTS):
    out[f"gen{j}"] = np.array(bro.make_stuff_up(prompt, weirdness=0, max_pieces=40))
np.savez(f"llm_smolbrain_{engine}.npz", **out)
print("saved")
''')

code(r'''
%%writefile llm_hf.py
import json, os, time, numpy as np, torch
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from texts import TEXTS, PROMPTS

torch.backends.cuda.matmul.allow_tf32 = False
folder = os.path.expanduser("~/.cache/smolbrain/smollm2-135m")  # the very same files
tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
model = LlamaForCausalLM.from_pretrained(folder, torch_dtype=torch.float32).eval()
sb = np.load("llm_smolbrain_numpy.npz")
card = np.load("llm_smolbrain_gpu.npz") if os.path.exists("llm_smolbrain_gpu.npz") else None
rows = []
for i, text in enumerate(TEXTS):
    hf_ids = tok.encode(text).ids
    ids = sb[f"ids{i}"].tolist()
    with torch.no_grad():
        t = time.perf_counter()
        logits = model(torch.tensor([ids])).logits[0].numpy()
        cpu_s = time.perf_counter() - t
    ours = sb[f"logits{i}"]
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    q = np.exp(ours - ours.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    rows.append({
        "text": text[:28].replace("\n", " ") + "…",
        "tokens": len(ids),
        "same_tokens": hf_ids == ids,
        "max_logit_diff": float(np.abs(ours - logits).max()),
        "logit_scale": float(np.abs(logits).max()),
        "max_prob_diff": float(np.abs(p - q).max()),
        "top1_agree": float(np.mean(ours.argmax(1) == logits.argmax(1))),
        "top5_same": float(np.mean([set(np.argsort(-a)[:5]) == set(np.argsort(-b)[:5]) for a, b in zip(ours, logits)])),
        "smolbrain_cpu_s": float(sb[f"t{i}_s"]),
        "pytorch_cpu_s": cpu_s,
    })
    if card is not None:  # smolbrain on the card, against transformers on the processor
        on_card = card[f"logits{i}"]
        rows[-1]["gpu_max_logit_diff"] = float(np.abs(on_card - logits).max())
        rows[-1]["gpu_top1_agree"] = float(np.mean(on_card.argmax(1) == logits.argmax(1)))
        rows[-1]["smolbrain_gpu_s"] = float(card[f"t{i}_s"])
gens = []
for j, prompt in enumerate(PROMPTS):
    with torch.no_grad():
        out = model.generate(torch.tensor([tok.encode(prompt).ids]), max_new_tokens=40, do_sample=False)
    hf_text = tok.decode(out[0].tolist())
    gens.append({"prompt": prompt, "same_text": hf_text == str(sb[f"gen{j}"]), "text": hf_text,
                 "same_text_on_card": None if card is None else hf_text == str(card[f"gen{j}"])})
if torch.cuda.is_available():  # the same model on the GPU, for scale
    model = model.cuda()
    for i, r in enumerate(rows):
        x = torch.tensor([sb[f"ids{i}"].tolist()]).cuda()
        with torch.no_grad():
            model(x); torch.cuda.synchronize()  # warm-up
            t = time.perf_counter(); model(x); torch.cuda.synchronize()
        r["pytorch_gpu_s"] = time.perf_counter() - t
print("RESULT " + json.dumps({"texts": rows, "generation": gens}, ensure_ascii=False))
''')

code(r'''
!python llm_smolbrain.py numpy
if torch.cuda.is_available():
    !python llm_smolbrain.py gpu
p = subprocess.run([sys.executable, "llm_hf.py"], capture_output=True, text=True)
llm = json.loads(next(l for l in p.stdout.splitlines() if l.startswith("RESULT "))[7:]) if "RESULT " in p.stdout else print(p.stderr[-3000:])
for g in llm["generation"]:
    print(("✓ same text  " if g["same_text"] else "✗ different  ") + repr(g["text"]))
    if g["same_text_on_card"] is not None:
        print("  on the card: " + ("✓ same text" if g["same_text_on_card"] else "✗ different"))
json.dump(llm, open("colab_llm.json", "w"), indent=1, ensure_ascii=False)
pd.DataFrame(llm["texts"])
''')

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
for c in nb["cells"]:  # nbformat stores sources as lists of lines
    c["source"] = c["source"].splitlines(keepends=True)
pathlib.Path("colab_gpu.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(len(cells), "cells")
