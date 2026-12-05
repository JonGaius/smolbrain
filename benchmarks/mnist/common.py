import json, sys, time
import numpy as np

EPOCHS, BATCH, LR, SEED = 5, 32, 1e-3, 0


def data():
    m = np.load(sys.argv[1] if len(sys.argv) > 1 else "mnist.npz")
    return m["xtr"], m["ytr"], m["xte"], m["yte"]


def report(lib, **kw):
    print("RESULT " + json.dumps({"lib": lib, **kw}), flush=True)
