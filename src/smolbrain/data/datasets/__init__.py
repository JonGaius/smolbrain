"""Built-in datasets, ready to learn from: ``sb.datasets.digits()``...

| Dataset | What it is | Examples | Answers |
|---|---|---|---|
| ``flowers()`` | 4 measures of iris flowers | 150 | one of 3 kinds |
| ``houses()`` | districts of California, in 1990 | 20,640 | the typical house price |
| ``digits()`` | handwritten digits, 28 x 28 pixels | 60,000 | one of 10 digits |
| ``clothes()`` | pictures of clothes, 28 x 28 pixels | 60,000 | one of 10 kinds |

``flowers`` ships with smolbrain. The others are downloaded the first time.

Credits:

- flowers: R. A. Fisher (1936), via the UCI Machine Learning Repository (CC BY 4.0).
- houses: R. K. Pace and R. Barry (1997), "Sparse Spatial Autoregressions", from
  the StatLib repository, in the version of A. Géron's *Hands-On Machine Learning*.
- digits: MNIST, by Y. LeCun, C. Cortes and C. J. C. Burges (CC BY-SA 3.0).
- clothes: Fashion-MNIST, by Zalando Research (MIT license).
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

from smolbrain.backend import Array, get_backend
from smolbrain.core import Numbers
from smolbrain.data.dataset import Dataset
from smolbrain.data.datasets.registry import BUNDLED, RemoteFile, fetch
from smolbrain.data.loaders import from_csv

__all__ = ["clothes", "digits", "flowers", "houses"]

_MNIST = "https://storage.googleapis.com/cvdf-datasets/mnist/"
_FASHION = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
_HOUSES = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/"

DIGITS = {
    "images": RemoteFile(
        "digits-images.gz",
        _MNIST + "train-images-idx3-ubyte.gz",
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        "9.9 MB",
    ),
    "answers": RemoteFile(
        "digits-answers.gz",
        _MNIST + "train-labels-idx1-ubyte.gz",
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        "29 KB",
    ),
    "test images": RemoteFile(
        "digits-test-images.gz",
        _MNIST + "t10k-images-idx3-ubyte.gz",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        "1.6 MB",
    ),
    "test answers": RemoteFile(
        "digits-test-answers.gz",
        _MNIST + "t10k-labels-idx1-ubyte.gz",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        "5 KB",
    ),
}

CLOTHES = {
    "images": RemoteFile(
        "clothes-images.gz",
        _FASHION + "train-images-idx3-ubyte.gz",
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
        "26 MB",
    ),
    "answers": RemoteFile(
        "clothes-answers.gz",
        _FASHION + "train-labels-idx1-ubyte.gz",
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
        "30 KB",
    ),
    "test images": RemoteFile(
        "clothes-test-images.gz",
        _FASHION + "t10k-images-idx3-ubyte.gz",
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
        "4.4 MB",
    ),
    "test answers": RemoteFile(
        "clothes-test-answers.gz",
        _FASHION + "t10k-labels-idx1-ubyte.gz",
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
        "5 KB",
    ),
}

HOUSES = RemoteFile(
    "houses.csv",
    _HOUSES + "housing.csv",
    "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e",
    "1.4 MB",
)

CLOTHES_NAMES = [
    "t-shirt", "trousers", "pullover", "dress", "coat",
    "sandal", "shirt", "sneaker", "bag", "ankle boot",
]  # fmt: skip


def flowers() -> Dataset:
    """150 iris flowers, measured in centimeters: which of 3 kinds is each one?

    The classic first dataset (Fisher, 1936). Tiny, and it ships with smolbrain.
    """
    return from_csv(BUNDLED / "flowers.csv", answer="kind", name="flowers")


def houses() -> Dataset:
    """20,640 districts of California in 1990: what does a house cost there?

    The answer is the typical house price, in hundreds of thousands of dollars:
    ``2.5`` means $250,000. Some districts have no number of bedrooms: they are
    missing values, on purpose (``sb.make_it_fair(fill_missing=True)``).
    The ``ocean_proximity`` column, made of words, is left out.
    """
    path = fetch(HOUSES, "houses")
    table = from_csv(path, answer="median_house_value", ignore=["ocean_proximity"])
    return Dataset(
        table.inputs,
        table.answers / 100_000,
        name="houses",
        columns=table.columns,
        answer_name="price",
        answers_are_numbers=True,
    )


def digits(*, test_set: bool = False) -> Dataset:
    """60,000 handwritten digits, 28 x 28 pixels from 0 (black) to 1 (white): which digit?

    ``test_set=True`` gives the 10,000 other ones, kept apart by the people who made
    the dataset, to compare brains fairly. (MNIST, by LeCun, Cortes and Burges.)
    """
    images, answers = _idx_pair(DIGITS, "digits", test_set)
    return Dataset(images, answers, name="digits", choices=10)


def clothes(*, test_set: bool = False) -> Dataset:
    """60,000 pictures of clothes, 28 x 28 pixels: t-shirt, trousers, sneaker...?

    Harder than ``digits``, and the same size. (Fashion-MNIST, by Zalando Research.)
    """
    images, answers = _idx_pair(CLOTHES, "clothes", test_set)
    return Dataset(images, answers, name="clothes", choices=CLOTHES_NAMES)


def _idx_pair(files: dict[str, RemoteFile], name: str, test_set: bool) -> tuple[Numbers, Numbers]:
    prefix = "test " if test_set else ""
    images = _read_idx(fetch(files[prefix + "images"], name))
    answers = _read_idx(fetch(files[prefix + "answers"], name))
    return Numbers(images, dtype="float32") / 255, Numbers(answers, dtype="float32")


def _read_idx(path: Path) -> Array:
    """The IDX format of MNIST: a magic number, the size of each dimension, then bytes."""
    raw = gzip.decompress(path.read_bytes())
    dimensions = raw[3]
    shape = struct.unpack(f">{dimensions}I", raw[4 : 4 + 4 * dimensions])
    return get_backend().from_bytes(raw[4 + 4 * dimensions :], tuple(shape), "float32")
