import json, os, time, numpy as np, torch
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from texts import TEXTS, PROMPTS

folder = os.path.expanduser("~/.cache/smolbrain/smollm2-135m")  # the very same 3 files
tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
model = LlamaForCausalLM.from_pretrained(folder, torch_dtype=torch.float32).eval()
sb = np.load("llm_smolbrain.npz")
res = {"texts": []}
for i, text in enumerate(TEXTS):
    hf_ids = tok.encode(text).ids
    sb_ids = sb[f"ids{i}"].tolist()
    with torch.no_grad():
        t = time.perf_counter()
        logits = model(torch.tensor([sb_ids])).logits[0].numpy()
        hf_s = time.perf_counter() - t
    ours = sb[f"logits{i}"]
    diff = np.abs(ours - logits)
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    q = np.exp(ours - ours.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    top5 = np.mean([set(np.argsort(-a)[:5]) == set(np.argsort(-b)[:5]) for a, b in zip(ours, logits)])
    res["texts"].append({
        "pieces": len(sb_ids),
        "same_ids": hf_ids == sb_ids,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "logit_scale": float(np.abs(logits).max()),
        "max_prob_diff": float(np.abs(p - q).max()),
        "argmax_agree": float(np.mean(ours.argmax(1) == logits.argmax(1))),
        "top5_same": float(top5),
        "s_smolbrain": float(sb[f"t{i}_s"]), "s_pytorch": hf_s,
    })
res["generation"] = []
for j, prompt in enumerate(PROMPTS):
    ids = tok.encode(prompt).ids
    with torch.no_grad():
        out = model.generate(torch.tensor([ids]), max_new_tokens=40, do_sample=False)
    hf_text = tok.decode(out[0].tolist())
    sb_text = str(sb[f"gen{j}"])
    res["generation"].append({"prompt": prompt, "same_text": hf_text == sb_text, "hf": hf_text, "smolbrain": sb_text})
print(json.dumps(res, indent=1, ensure_ascii=False))
