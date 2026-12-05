import time
from common import *
import smolbrain as sb

train, test = sb.datasets.digits(), sb.datasets.digits(test_set=True)  # the arrays of mnist.npz
sb.same_luck(SEED)
bro = sb.Brain("mlp")
bro.thinks_with(sb.flatten(), 128, 64)
bro.answers(sb.one_of(10))
t = time.perf_counter()
bro.be_wrong_less(train, times=EPOCHS, bite_size=BATCH, step=LR, quiet=True)
train_s = time.perf_counter() - t
report("smolbrain", version=sb.__version__, engine=sb.engine(), train_s=train_s, acc=bro.prove_it(test, quiet=True).score)
