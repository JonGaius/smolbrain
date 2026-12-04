"""smolbrain: a tiny deep learning library that reads like a book.

    >>> import smolbrain as sb

Everything a user should touch is re-exported here. Anything not listed in
``__all__`` is internal and may change without notice.
"""

from smolbrain._version import __version__
from smolbrain.core import (
    Numbers,
    no_blame,
    no_grad,
    numbers,
    ones,
    randn,
    random,
    tensor,
    zeros,
)
from smolbrain.errors import (
    BadDataError,
    GaveUpError,
    MemorizedItWarning,
    NoAnswerError,
    NoDataError,
    NoGpuError,
    NotFoundError,
    NothingToBlameError,
    NotLearningWarning,
    SmolbrainError,
    SmolbrainWarning,
    TooBigError,
    TooMuchChoppingWarning,
    TooSlowWarning,
    UnfairDataWarning,
    WrongJudgeError,
    WrongShapeError,
)

__all__ = [
    "BadDataError",
    "GaveUpError",
    "MemorizedItWarning",
    "NoAnswerError",
    "NoDataError",
    "NoGpuError",
    "NotFoundError",
    "NotLearningWarning",
    "NothingToBlameError",
    "Numbers",
    "SmolbrainError",
    "SmolbrainWarning",
    "TooBigError",
    "TooMuchChoppingWarning",
    "TooSlowWarning",
    "UnfairDataWarning",
    "WrongJudgeError",
    "WrongShapeError",
    "__version__",
    "no_blame",
    "no_grad",
    "numbers",
    "ones",
    "randn",
    "random",
    "tensor",
    "zeros",
]
