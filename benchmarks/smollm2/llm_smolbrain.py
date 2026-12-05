import time, numpy as np
import smolbrain as sb
from smolbrain.core import no_blame
from texts import TEXTS, PROMPTS

bro = sb.summon("smollm2-135m")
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
    text = bro.make_stuff_up(prompt, weirdness=0, max_pieces=40)
    out[f"gen{j}"] = np.array(text)
    out[f"genids{j}"] = np.array(bro.chopper.numbers(text))
np.savez("llm_smolbrain.npz", **out)
print("saved", {k: v.shape for k, v in out.items() if k.startswith("logits")})
