"""Writes mnist.npz: the very arrays smolbrain learns from, for the other libraries."""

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
