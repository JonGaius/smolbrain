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
X, Y = Tensor(xtr), Tensor(ytr.astype("int32"))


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
    for i in range(0, len(xtr), BATCH):
        rows = order[i : i + BATCH]
        step(Tensor(xtr[rows]).realize(), Tensor(ytr[rows].astype("int32")).realize()).realize()
train_s = time.perf_counter() - t
acc = (model(Tensor(xte)).argmax(1).numpy() == yte).mean()
report("tinygrad", version=getattr(tinygrad, "__version__", "?"), device=Device.DEFAULT, train_s=train_s, acc=float(acc))
