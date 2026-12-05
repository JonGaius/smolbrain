"""Built-in datasets, ready to learn from: ``sb.datasets.digits()``...

| Dataset | What it is | Examples | Answers |
|---|---|---|---|
| ``flowers()`` | 4 measures of iris flowers | 150 | one of 3 kinds |
| ``houses()`` | districts of California, in 1990 | 20,640 | the typical house price |
| ``digits()`` | handwritten digits, 28 x 28 pixels | 60,000 | one of 10 digits |
| ``clothes()`` | pictures of clothes, 28 x 28 pixels | 60,000 | one of 10 kinds |
| ``who_did_it()`` | short sentences about animals | 10,000 | which animal did it |
| ``school()`` | pupils, what they like, and who's friends with whom | 400 (a graph) | their club |
| ``shakespeare()`` | 40,000 lines of Shakespeare's plays | 1,115,394 characters | (a text) |
| ``moliere()`` | 23 of Molière's plays, in French | 1,390,146 characters | (a text) |

``flowers`` ships with smolbrain, and ``who_did_it`` and ``school`` are made up by
smolbrain itself. The others are downloaded the first time.

Credits:

- flowers: R. A. Fisher (1936), via the UCI Machine Learning Repository (CC BY 4.0).
- houses: R. K. Pace and R. Barry (1997), "Sparse Spatial Autoregressions", from
  the StatLib repository, in the version of A. Géron's *Hands-On Machine Learning*.
- digits: MNIST, by Y. LeCun, C. Cortes and C. J. C. Burges (CC BY-SA 3.0).
- clothes: Fashion-MNIST, by Zalando Research (MIT license).
- shakespeare: TinyShakespeare, put together by A. Karpathy for char-rnn (the plays
  themselves are in the public domain).
- moliere: Molière, *Œuvres complètes*, tomes 1 to 3 (Calmann Lévy, 1888, edited by
  Philarète Chasles), from Project Gutenberg (eBooks 40086, 43535 and 50173). Public
  domain. smolbrain keeps only the plays, without the editor's notes.
"""

from __future__ import annotations

import gzip
import random
import re
import struct
from pathlib import Path

from smolbrain.backend import Array, get_backend
from smolbrain.core import Numbers
from smolbrain.data.dataset import Dataset
from smolbrain.data.datasets.registry import BUNDLED, RemoteFile, fetch
from smolbrain.data.graph import GraphData, from_graph
from smolbrain.data.loaders import from_csv
from smolbrain.data.text import Text, from_sentences

__all__ = [
    "clothes",
    "digits",
    "flowers",
    "houses",
    "moliere",
    "school",
    "shakespeare",
    "who_did_it",
]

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

SHAKESPEARE = RemoteFile(
    "shakespeare.txt",
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    "1.1 MB",
)

_GUTENBERG = "https://www.gutenberg.org/cache/epub/"

MOLIERE = [
    RemoteFile(
        "moliere-1.txt",
        _GUTENBERG + "40086/pg40086.txt",
        "5b88ad614467d92d0c6ccbd903df769b051df0da8ffeb4204a767d84ac211a9e",
        "628 KB",
    ),
    RemoteFile(
        "moliere-2.txt",
        _GUTENBERG + "43535/pg43535.txt",
        "d0bc0876c2127e733d090748e320fefdb60a8b2a710729c9f43ad6dea128bd49",
        "580 KB",
    ),
    RemoteFile(
        "moliere-3.txt",
        _GUTENBERG + "50173/pg50173.txt",
        "ef52506ae7db71b0c47f817eed5cd6945e8e2bf656a3847e2c8ea4a5d726fa06",
        "653 KB",
    ),
]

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


def shakespeare() -> Text:
    """Shakespeare's plays, 1,115,394 characters of them: a text to learn to write from.

    Not examples and answers: one long text. ``sb.Blabber`` cuts it into pieces
    and learns to guess each next piece. (TinyShakespeare, by A. Karpathy.)
    """
    path = fetch(SHAKESPEARE, "shakespeare")
    return Text(path.read_text(encoding="utf-8"), "shakespeare")


def moliere() -> Text:
    """23 of Molière's plays, in French, 1,390,146 characters: Shakespeare's French cousin.

    From his complete works (1888 edition, Project Gutenberg), keeping only the
    plays: from each list of characters to its "FIN", without the editor's notes.
    The spelling is the 17th century's: "auroit" for "aurait".
    """
    plays: list[str] = []
    for file in MOLIERE:
        plays += _plays(fetch(file, "moliere").read_text(encoding="utf-8"))
    return Text("\n\n\n".join(plays) + "\n", "moliere")


_FOOTNOTE = re.compile(r"\n *\[\d+\][^\n]*(?:\n(?! *\n)[^\n]*)*")


def _plays(book: str) -> list[str]:
    """Each play of a book, from its list of characters to its "FIN", notes removed."""
    found: list[str] = []
    play: list[str] | None = None
    for line in book.replace("\r\n", "\n").split("\n"):
        if play is None and line.strip().startswith("PERSONNAGES"):
            play = []
        if play is not None:
            play.append(line)
            if re.match(r"\s*FIN D", line):
                found.append(_without_notes("\n".join(play)))
                play = None
    return found


def _without_notes(play: str) -> str:
    play = _FOOTNOTE.sub("", play)
    play = re.sub(r"\[\d+\]", "", play).replace("_", "")
    play = re.sub(r"[ \t]+\n", "\n", play)
    return re.sub(r"\n{3,}", "\n\n", play).strip()


#: The animals and what they do in ``who_did_it``: (it did it, it was done).
ANIMALS = ["bee", "cat", "cow", "dog", "fox", "hen", "owl", "pig"]
DOINGS = [
    ("saw", "seen"), ("chased", "chased"), ("helped", "helped"), ("followed", "followed"),
    ("heard", "heard"), ("pushed", "pushed"), ("called", "called"), ("found", "found"),
]  # fmt: skip
LOOKS = ["big", "small", "old", "young", "happy", "tired", "angry", "shy"]


def who_did_it(count: int = 10_000, *, chatter: bool = True) -> Dataset:
    """Short sentences about two animals: which one **did** it?

    "the cat saw the dog" -> cat. "the dog was seen by the cat" -> cat too.
    Both animals are in every sentence, so the words alone don't tell: only
    their **order** does. With ``chatter=True``, some sentences say more about
    the first animal before getting to the point ("the cat , who was very very
    tired , saw the dog"), to see if the brain remembers who it was about.

    Made up by smolbrain, the same every time. 18 words at most.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        from smolbrain.errors import BadDataError

        raise BadDataError(
            f"who_did_it() makes a number of sentences, from 1. got {count!r}.",
            try_this="sb.datasets.who_did_it(10_000)",
        )
    luck = random.Random(10)  # its own luck: the same sentences whatever sb.same_luck says
    sentences, answers = [], []
    for _ in range(count):
        doer, other = luck.sample(ANIMALS, 2)
        did, done = luck.choice(DOINGS)
        passive = luck.random() < 0.5
        first, second = (other, doer) if passive else (doer, other)
        start = _animal(luck, first)
        if chatter and luck.random() < 0.5:
            very = " very" * luck.randint(0, 4)
            start += f" , who was{very} {luck.choice(LOOKS)} ,"
        end = (
            f"was {done} by {_animal(luck, second)}"
            if passive
            else f"{did} {_animal(luck, second)}"
        )
        sentences.append(f"{start} {end}")
        answers.append(doer)
    return from_sentences(sentences, answers, length=18, name="who did it")


def _animal(luck: random.Random, animal: str) -> str:
    return f"the {luck.choice(LOOKS)} {animal}" if luck.random() < 0.5 else f"the {animal}"


def _idx_pair(files: dict[str, RemoteFile], name: str, test_set: bool) -> tuple[Numbers, Numbers]:
    prefix = "test " if test_set else ""
    images = _read_idx(fetch(files[prefix + "images"], name))
    answers = _read_idx(fetch(files[prefix + "answers"], name))
    # scale the raw pixels: np.power(255, -1) is not exact on every machine
    return Numbers(images * (1 / 255), dtype="float32"), Numbers(answers, dtype="float32")


def _read_idx(path: Path) -> Array:
    """The IDX format of MNIST: a magic number, the size of each dimension, then bytes."""
    raw = gzip.decompress(path.read_bytes())
    dimensions = raw[3]
    shape = struct.unpack(f">{dimensions}I", raw[4 : 4 + 4 * dimensions])
    return get_backend().from_bytes(raw[4 + 4 * dimensions :], tuple(shape), "float32")


# ---------------------------------------------------------------- a school (chapter 16)

CLUBS = {
    "chess": ("puzzles", "maths", "quiet"),
    "drama": ("singing", "costumes", "stories"),
    "football": ("running", "outdoors", "teams"),
    "robots": ("coding", "building", "science"),
}


def school(count: int = 400, *, friends: int = 3, same_club: float = 0.8) -> GraphData:
    """Pupils of a school: what each one likes, who's friends with whom, and their club.

    Each pupil says yes or no to 12 things (puzzles, singing, running, coding...).
    A pupil likes the 3 things of their club a bit more often than the others, but
    not much: the likes alone hardly tell the club. Each pupil also makes
    ``friends`` friends, from their own club ``same_club`` of the time. Friends
    tell a lot more.

    Made up by smolbrain, the same every time. A graph: ``sb.from_graph``.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 8:
        from smolbrain.errors import BadDataError

        raise BadDataError(
            f"school() makes a number of pupils, from 8. got {count!r}.",
            try_this="sb.datasets.school(400)",
        )
    luck = random.Random(16)  # its own luck, like who_did_it
    names = list(CLUBS)
    things = [thing for liked in CLUBS.values() for thing in liked]
    clubs = [names[i % len(names)] for i in range(count)]
    luck.shuffle(clubs)
    likes = [
        [
            1.0 if luck.random() < (0.55 if thing in CLUBS[club] else 0.35) else 0.0
            for thing in things
        ]
        for club in clubs
    ]
    members = {name: [i for i, club in enumerate(clubs) if club == name] for name in names}
    links = []
    for pupil, club in enumerate(clubs):
        for _ in range(friends):
            pool = members[club] if luck.random() < same_club else range(count)
            friend = luck.choice(list(pool))
            if friend != pupil:
                links.append((pupil, friend))
    return from_graph(likes, links, clubs, name="school", columns=things)
