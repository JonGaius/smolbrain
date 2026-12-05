# micrograd works number by number (scalar autograd): a full epoch is out of reach.
# We time N examples (forward, backward, step), then extrapolate. Loss: squared error on one-hot
# (micrograd has no exp/log), the network is the same 784-128-64-10.
import time
from common import *
from micrograd.nn import MLP

N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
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
report("micrograd", examples_timed=N, s_per_example=per_example, train_s_extrapolated=per_example * 60000 * EPOCHS)
