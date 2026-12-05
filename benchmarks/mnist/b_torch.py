import time
from common import *
import torch
from torch import nn

xtr, ytr, xte, yte = data()
torch.manual_seed(SEED)
xtr, ytr, xte, yte = map(torch.from_numpy, (xtr, ytr, xte, yte))
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss()
t = time.perf_counter()
for _ in range(EPOCHS):
    order = torch.randperm(len(xtr))
    for i in range(0, len(xtr), BATCH):
        rows = order[i : i + BATCH]
        opt.zero_grad()
        loss_fn(model(xtr[rows]), ytr[rows]).backward()
        opt.step()
train_s = time.perf_counter() - t
with torch.no_grad():
    acc = (model(xte).argmax(1) == yte).float().mean().item()
report("pytorch", version=torch.__version__, threads=torch.get_num_threads(), train_s=train_s, acc=acc)
