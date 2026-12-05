"""``Numbers``: the tensor.

A ``Numbers`` is a block of numbers (one number, a line, a grid, or more
dimensions) that remembers how it was made.

Every operation below does two things:

1. **the calculation** (the *forward* pass), done right away;
2. **the backward rule**, saved for later: how to share the blame for an error
   between the numbers that went into the calculation.

The backward rules are the whole trick of deep learning. Each one is a small
piece of calculus (a derivative), written next to the operation it belongs to,
so you can read them together.

Dictionary, section 1.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import prod
from typing import Any, Union

from smolbrain.backend import Array, Shape, get_backend
from smolbrain.core import autograd
from smolbrain.core.dtypes import DEFAULT_DTYPE
from smolbrain.errors import NothingToBlameError, WrongShapeError, WrongThingError

__all__ = ["Numbers", "stack"]

#: What can be combined with ``Numbers``: other ``Numbers``, or plain Python numbers.
Operand = Union["Numbers", float, int]


def _nothing_to_do(out: Numbers) -> None:
    """The backward rule of numbers that were not made by an operation."""


class Numbers:
    """A block of numbers that remembers how it was made.

    Create one with :func:`smolbrain.numbers`, not with this class directly.
    """

    # Let NumPy hand control to us in ``numpy_array * numbers``.
    __array_ufunc__ = None

    def __init__(
        self,
        data: object,
        *,
        blame_me: bool = False,
        dtype: str | None = None,
    ) -> None:
        if isinstance(data, Numbers):
            data = data.data
        backend = get_backend()

        #: The numbers themselves, in the backend's own format.
        self.data: Array = backend.array(data, dtype or DEFAULT_DTYPE)
        #: Whether this block wants to receive its share of the blame (its gradient).
        self.blame_me: bool = blame_me
        #: Its share of the blame, after ``find_who_to_blame()``. ``None`` before that.
        self.blame: Array = None

        # How it was made: the numbers it came from, and how to pass blame back to them.
        self._parents: tuple[Numbers, ...] = ()
        self._backward: Callable[[Numbers], None] = _nothing_to_do
        self._op: str = ""

    @classmethod
    def _from_op(cls, data: Array, parents: tuple[Numbers, ...], op: str) -> Numbers:
        """The result of an operation. It remembers its parents only if one of them wants blame."""
        out = cls.__new__(cls)
        out.data = data
        out.blame = None
        out.blame_me = autograd.blame_is_on() and any(p.blame_me for p in parents)
        out._parents = parents if out.blame_me else ()
        out._backward = _nothing_to_do
        out._op = op
        return out

    def _receive_blame(self, blame: Array) -> None:
        """Add some blame to this block. Blame adds up when a number is used several times."""
        if not self.blame_me:
            return
        backend = get_backend()
        # Numbers you made yourself get their own copy: you may change it. The blame
        # of numbers made along the way is only read, so no copy (less memory).
        blame = (
            backend.as_kind(blame, self.dtype)
            if self._parents
            else backend.array(blame, self.dtype)
        )
        self.blame = blame if self.blame is None else self.blame + blame

    # ------------------------------------------------------------ looking at it

    @property
    def shape(self) -> Shape:
        """The size of each dimension. ``()`` means a single number."""
        return get_backend().shape(self.data)

    @property
    def dtype(self) -> str:
        """The number type (``"float32"`` by default)."""
        return get_backend().dtype(self.data)

    @property
    def size(self) -> int:
        """How many numbers there are in total."""
        return prod(self.shape)

    def item(self) -> float:
        """The value of a block that holds exactly one number, as a plain Python number."""
        if self.size != 1:
            raise WrongShapeError(
                f"item() needs exactly one number. "
                f"this block has {self.size} (shape {self.shape}).",
                try_this="tolist() to get all of them",
            )
        value = get_backend().to_python(get_backend().reshape(self.data, ()))
        return float(value)

    def tolist(self) -> Any:
        """The numbers as nested Python lists."""
        return get_backend().to_python(self.data)

    def __repr__(self) -> str:
        blame = ", blame_me=True" if self.blame_me else ""
        values = get_backend().pretty(self.data).replace("\n", "\n" + " " * len("numbers("))
        return f"numbers({values}{blame})"

    # ------------------------------------------------------------ adding

    def __add__(self, other: Operand) -> Numbers:
        other = _as_numbers(other, like=self)
        out = Numbers._from_op(_combine(self, other, "add", lambda a, b: a + b), (self, other), "+")

        def backward(out: Numbers) -> None:
            # a + b: if the sum is off by some amount, a and b are both fully to blame.
            self._receive_blame(_unbroadcast(out.blame, self.shape))
            other._receive_blame(_unbroadcast(out.blame, other.shape))

        out._backward = backward
        return out

    def __radd__(self, other: Operand) -> Numbers:
        return self + other

    def __neg__(self) -> Numbers:
        out = Numbers._from_op(-self.data, (self,), "neg")

        def backward(out: Numbers) -> None:
            # -a: same blame, opposite direction.
            self._receive_blame(-out.blame)

        out._backward = backward
        return out

    def __sub__(self, other: Operand) -> Numbers:
        return self + (-_as_numbers(other, like=self))

    def __rsub__(self, other: Operand) -> Numbers:
        return _as_numbers(other, like=self) + (-self)

    # ------------------------------------------------------------ multiplying

    def __mul__(self, other: Operand) -> Numbers:
        other = _as_numbers(other, like=self)
        out = Numbers._from_op(
            _combine(self, other, "multiply", lambda a, b: a * b), (self, other), "*"
        )

        def backward(out: Numbers) -> None:
            # a * b: a's blame is scaled by b, and b's blame is scaled by a.
            # (If b is big, a small change in a makes a big change in the result.)
            self._receive_blame(_unbroadcast(out.blame * other.data, self.shape))
            other._receive_blame(_unbroadcast(out.blame * self.data, other.shape))

        out._backward = backward
        return out

    def __rmul__(self, other: Operand) -> Numbers:
        return self * other

    def __pow__(self, power: float | Numbers) -> Numbers:
        if isinstance(power, Numbers):
            raise TypeError("x ** y only works when y is a plain number (like 2 or 0.5), for now.")
        backend = get_backend()
        out = Numbers._from_op(backend.power(self.data, power), (self,), f"**{power}")

        def backward(out: Numbers) -> None:
            # a ** p: the blame is scaled by p * a ** (p - 1). (The power rule.)
            if power == 0.5:  # a ** -0.5 is 1 / sqrt(a), and sqrt(a) is already there
                self._receive_blame(out.blame * 0.5 / out.data)
            else:
                self._receive_blame(out.blame * power * backend.power(self.data, power - 1))

        out._backward = backward
        return out

    def __truediv__(self, other: Operand) -> Numbers:
        return self * _as_numbers(other, like=self) ** -1

    def __rtruediv__(self, other: Operand) -> Numbers:
        return _as_numbers(other, like=self) * self**-1

    def __matmul__(self, other: Numbers) -> Numbers:
        other = _as_numbers(other, like=self)
        _check_matmul(self, other)
        if len(self.shape) > 2 and len(other.shape) == 2:
            return self._words_at(other)
        out = Numbers._from_op(_combine(self, other, "@", lambda a, b: a @ b), (self, other), "@")

        def backward(out: Numbers) -> None:
            # a @ b: each number of a met a whole column of b, and each number of b met
            # a whole row of a. Passing blame back is the same multiplication, flipped.
            # With more than 2 dimensions, each pair of blocks is multiplied on its own,
            # and a block reused for many (broadcast) gets all their blame, added up.
            self._receive_blame(_unbroadcast(out.blame @ _flipped(other.data), self.shape))
            other._receive_blame(_unbroadcast(_flipped(self.data) @ out.blame, other.shape))

        out._backward = backward
        return out

    def _words_at(self, table: Numbers) -> Numbers:
        """``(examples, words, inputs) @ (inputs, outputs)``, as one big multiplication.

        Every row of every example meets the same table: stacking the rows into one
        tall grid gives the same numbers, with one multiplication instead of one per
        example (much faster).
        """
        backend = get_backend()
        rows = backend.reshape(self.data, (-1, self.shape[-1]))
        flat = rows @ table.data
        out = Numbers._from_op(
            backend.reshape(flat, (*self.shape[:-1], table.shape[1])), (self, table), "@"
        )

        def backward(out: Numbers) -> None:
            blame = backend.reshape(out.blame, (-1, table.shape[1]))
            self._receive_blame(backend.reshape(blame @ _flipped(table.data), self.shape))
            table._receive_blame(_flipped(rows) @ blame)

        out._backward = backward
        return out

    def __rmatmul__(self, other: Numbers) -> Numbers:
        return _as_numbers(other, like=self) @ self

    # ------------------------------------------------------------ exp and log

    def exp(self) -> Numbers:
        """e to the power of each number."""
        out = Numbers._from_op(get_backend().exp(self.data), (self,), "exp")

        def backward(out: Numbers) -> None:
            # exp(a) is its own derivative: the blame is scaled by the result itself.
            self._receive_blame(out.blame * out.data)

        out._backward = backward
        return out

    def log(self) -> Numbers:
        """The natural logarithm of each number."""
        out = Numbers._from_op(get_backend().log(self.data), (self,), "log")

        def backward(out: Numbers) -> None:
            # log(a): the blame is divided by a. Small numbers get a lot of blame.
            self._receive_blame(out.blame / self.data)

        out._backward = backward
        return out

    def tanh(self) -> Numbers:
        """Squash each number between -1 and 1 (the hyperbolic tangent)."""
        out = Numbers._from_op(get_backend().tanh(self.data), (self,), "tanh")

        def backward(out: Numbers) -> None:
            # tanh(a): the blame is scaled by 1 - tanh(a) ** 2. Near 0 it flows freely;
            # for big numbers, where tanh is flat, almost nothing gets through.
            self._receive_blame(out.blame * (1 - out.data**2))

        out._backward = backward
        return out

    # ------------------------------------------------------------ comparing

    def __gt__(self, other: Operand) -> Numbers:
        return self._compare(other, ">", lambda a, b: a > b)

    def __ge__(self, other: Operand) -> Numbers:
        return self._compare(other, ">=", lambda a, b: a >= b)

    def __lt__(self, other: Operand) -> Numbers:
        return self._compare(other, "<", lambda a, b: a < b)

    def __le__(self, other: Operand) -> Numbers:
        return self._compare(other, "<=", lambda a, b: a <= b)

    def _compare(self, other: Operand, symbol: str, fn: Callable[[Array, Array], Array]) -> Numbers:
        """1 where the comparison is true, 0 where it is false.

        A comparison is a yes/no question: nudging a number a tiny bit doesn't change
        the answer. So the result never passes any blame back.
        """
        other = _as_numbers(other, like=self)
        verdict = _combine(self, other, "compare", fn)
        return Numbers(verdict, dtype=self.dtype)

    # ------------------------------------------------------------ summing up

    def sum(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Numbers:
        """Add numbers together: all of them, or only along some dimensions."""
        axes = _normalize_axes(axis, len(self.shape))
        backend = get_backend()
        out = Numbers._from_op(backend.sum(self.data, axes, keepdims), (self,), "sum")

        def backward(out: Numbers) -> None:
            # Every number that went into the sum is fully to blame: the blame of the sum
            # is copied back to each of them.
            kept_shape = tuple(
                1 if (axes is None or i in axes) else size for i, size in enumerate(self.shape)
            )
            blame = backend.reshape(out.blame, kept_shape)
            self._receive_blame(backend.broadcast_to(blame, self.shape))

        out._backward = backward
        return out

    def mean(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Numbers:
        """The average: the sum, divided by how many numbers were added."""
        axes = _normalize_axes(axis, len(self.shape))
        count = prod(self.shape) if axes is None else prod(self.shape[i] for i in axes)
        return self.sum(axis, keepdims) / count

    def max(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Numbers:
        """The biggest number: of all of them, or along some dimensions."""
        axes = _normalize_axes(axis, len(self.shape))
        backend = get_backend()
        out = Numbers._from_op(backend.max(self.data, axes, keepdims), (self,), "max")

        def backward(out: Numbers) -> None:
            # Only the winner made the maximum, so only the winner gets blamed.
            # (If several numbers tie for first place, they share the blame.)
            kept_shape = tuple(
                1 if (axes is None or i in axes) else size for i, size in enumerate(self.shape)
            )
            winner = backend.reshape(out.data, kept_shape)
            is_winner = backend.array(self.data == winner, self.dtype)
            ties = backend.sum(is_winner, axes, True)
            blame = backend.reshape(out.blame, kept_shape)
            self._receive_blame(is_winner * blame / ties)

        out._backward = backward
        return out

    # ------------------------------------------------------------ changing the shape

    def reshape(self, *shape: int | Sequence[int]) -> Numbers:
        """Same numbers, new shape. ``-1`` means "whatever size makes it fit"."""
        new_shape = _shape_from_args(shape)
        backend = get_backend()
        try:
            data = backend.reshape(self.data, new_shape)
        except ValueError:
            raise WrongShapeError(
                f"can't reshape {self.size} numbers (shape {self.shape}) into shape {new_shape}.",
                try_this="the new shape must hold exactly the same number of values",
            ) from None
        out = Numbers._from_op(data, (self,), "reshape")

        def backward(out: Numbers) -> None:
            # Reshaping moves nothing: the blame just takes the old shape back.
            self._receive_blame(backend.reshape(out.blame, self.shape))

        out._backward = backward
        return out

    def flatten(self) -> Numbers:
        """All the numbers on a single line."""
        return self.reshape(-1)

    def transpose(self, *axes: int) -> Numbers:
        """Swap dimensions. With no arguments, reverse them (rows become columns)."""
        order = tuple(axes) if axes else tuple(reversed(range(len(self.shape))))
        backend = get_backend()
        out = Numbers._from_op(backend.transpose(self.data, order), (self,), "transpose")

        def backward(out: Numbers) -> None:
            # Swap the blame back the other way.
            undo = tuple(sorted(range(len(order)), key=order.__getitem__))
            self._receive_blame(backend.transpose(out.blame, undo))

        out._backward = backward
        return out

    def windows(self, size: int, step: int = 1, pad: int = 0) -> Numbers:
        """Every ``size`` x ``size`` square of a batch of images, ready to be looked at.

        The block must have the shape (examples, height, width, maps). Squares start
        every ``step`` pixels, and ``pad`` rows and columns of zeros are added around
        each image first. The result has the shape
        (examples, rows of squares, columns of squares, size, size, maps).

        This is how ``sb.pattern_finder()`` and ``sb.shrink()`` look at an image:
        one small square at a time.
        """
        if len(self.shape) != 4:
            raise WrongShapeError(
                "windows() needs a batch of images: shape (examples, height, width, maps). "
                f"got shape {self.shape}.",
                try_this="x.reshape(examples, height, width, 1) for gray images",
            )
        _, height, width, _ = self.shape
        if size < 1 or step < 1 or pad < 0:
            raise WrongShapeError(
                f"windows() needs a size and a step of at least 1, and a pad of at least 0. "
                f"got size={size}, step={step}, pad={pad}.",
                try_this="windows(3), windows(2, step=2)...",
            )
        if size > min(height, width) + 2 * pad:
            raise WrongShapeError(
                f"squares of {size} x {size} don't fit in images of {height} x {width}.",
                try_this="a smaller size, or bigger images",
            )
        backend = get_backend()
        out = Numbers._from_op(backend.windows(self.data, size, step, pad), (self,), "windows")

        def backward(out: Numbers) -> None:
            # A pixel can be in several squares at once: it gets the blame of each of them.
            self._receive_blame(backend.add_windows(out.blame, self.shape, size, step, pad))

        out._backward = backward
        return out

    def __getitem__(self, index: Any) -> Numbers:
        """Some of the numbers: ``x[0]``, ``x[:, 2]``, ``x[1:3]``, or ``x[positions]``.

        With a block of whole numbers as ``index``, each one picks a row: that's how
        ``sb.word_to_numbers()`` finds the numbers of each word.
        """
        if isinstance(index, Numbers):
            index = get_backend().as_kind(index.data, "int64")
        backend = get_backend()
        try:
            data = self.data[index]
        except (IndexError, TypeError) as problem:
            raise WrongShapeError(
                f"can't pick [{_index_words(index)}] in numbers of shape {self.shape}: {problem}.",
                try_this="x[0] for the first row, x[:, 0] for the first column",
            ) from None
        out = Numbers._from_op(data, (self,), "pick")

        def backward(out: Numbers) -> None:
            # Only the picked numbers were used: they get the blame, the others none.
            # A number picked twice gets both blames.
            self._receive_blame(backend.put_back(out.blame, self.shape, index))

        out._backward = backward
        return out

    @property
    def T(self) -> Numbers:  # noqa: N802 -- the usual name for a transpose
        """Rows become columns. Same as ``transpose()``."""
        return self.transpose()

    # ------------------------------------------------------------ blame

    def find_who_to_blame(self) -> None:
        """Compute every gradient: how much each number contributed to this one.

        Call it on the loss (a single number). Afterwards, each block created with
        ``blame_me=True`` has its share of the blame in ``.blame``.
        """
        if not self.blame_me:
            raise NothingToBlameError(
                "nothing here can be blamed: none of the numbers that made this one "
                "were created with blame_me=True.",
                try_this="sb.numbers(..., blame_me=True) for the numbers you want to improve",
            )
        if self.size != 1:
            raise WrongShapeError(
                "find_who_to_blame() starts from one single number (usually the loss). "
                f"this block has shape {self.shape}.",
                try_this=".sum() or .mean() first, to turn it into one number",
            )

        order = autograd.walk_backwards(self)
        # Numbers made by operations start from zero blame at every walk. Only the
        # numbers you created yourself keep adding up blame, until forget_blame().
        for node in order:
            if node._parents:
                node.blame = None

        self._receive_blame(get_backend().ones(self.shape, self.dtype))
        for node in reversed(order):
            if node._parents:  # numbers you created yourself have no one to pass blame to
                node._backward(node)

    def forget_blame(self) -> None:
        """Clear the blame, before the next ``find_who_to_blame()``."""
        self.blame = None

    # ------------------------------------------------------------ serious aliases

    #: Serious alias of :meth:`find_who_to_blame`.
    backward = find_who_to_blame
    #: Serious alias of :meth:`forget_blame`.
    zero_grad = forget_blame
    #: Serious alias of :meth:`windows` (as in PyTorch).
    unfold = windows

    @property
    def grad(self) -> Array:
        """Serious alias of ``blame``."""
        return self.blame

    @property
    def requires_grad(self) -> bool:
        """Serious alias of ``blame_me``."""
        return self.blame_me


# ---------------------------------------------------------------- helpers


def _as_numbers(value: Operand, *, like: Numbers) -> Numbers:
    """Wrap plain Python numbers, so ``x * 2`` works."""
    if isinstance(value, Numbers):
        return value
    return Numbers(value, dtype=like.dtype)


def _combine(a: Numbers, b: Numbers, verb: str, fn: Callable[[Array, Array], Array]) -> Array:
    """Apply ``fn`` to two blocks, and explain what to do when their shapes don't fit."""
    try:
        return fn(a.data, b.data)
    except TypeError:
        if type(a.data) is type(b.data):
            raise
        raise WrongThingError(
            "these numbers live in two places: some in the processor's memory, "
            "some on the graphics card. they can't meet.",
            try_this='sb.run_on("gpu") first, then make the brain and load the data',
        ) from None
    except ValueError:
        raise WrongShapeError(
            f"can't {verb} shapes {a.shape} and {b.shape}: they don't line up.",
            try_this="shapes match when, from the right, each size is equal or 1. "
            "reshape one of them so they do",
        ) from None


def _unbroadcast(blame: Array, shape: Shape) -> Array:
    """Shrink blame back to ``shape``, after broadcasting stretched a block.

    When ``(3, 4) + (4,)`` is computed, the ``(4,)`` block is reused for each of
    the 3 rows. So its blame is the blame of all 3 rows, added together.
    """
    backend = get_backend()
    blame_shape = backend.shape(blame)
    extra = len(blame_shape) - len(shape)
    stretched = tuple(range(extra)) + tuple(
        extra + i for i, size in enumerate(shape) if size == 1 and blame_shape[extra + i] != 1
    )
    if stretched:
        blame = backend.sum(blame, stretched, True)
    return backend.reshape(blame, shape)


def _check_matmul(a: Numbers, b: Numbers) -> None:
    if len(a.shape) < 2 or len(b.shape) < 2:
        raise WrongShapeError(
            f"@ works on blocks of rows x columns (2 dimensions or more). "
            f"got shapes {a.shape} and {b.shape}.",
            try_this="x.reshape(1, -1) turns a line of numbers into a single row",
        )
    if a.shape[-1] != b.shape[-2]:
        raise WrongShapeError(
            f"a @ b needs as many columns in a as rows in b. "
            f"a is {a.shape} ({a.shape[-1]} columns), b is {b.shape} ({b.shape[-2]} rows).",
            try_this="check if one of them should be flipped with .T",
        )


def _flipped(x: Array) -> Array:
    """Rows become columns, in each block of the last 2 dimensions."""
    order = tuple(range(len(get_backend().shape(x))))
    return get_backend().transpose(x, (*order[:-2], order[-1], order[-2]))


def _normalize_axes(axis: int | Sequence[int] | None, ndim: int) -> tuple[int, ...] | None:
    """Turn ``axis`` into a sorted tuple of positive dimension numbers (``-1`` = the last one)."""
    if axis is None:
        return None
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    for a in axes:
        if not -ndim <= a < ndim:
            raise WrongShapeError(
                f"there is no dimension {a}: this block only has {ndim}.",
                try_this=f"use a number between {-ndim} and {ndim - 1}",
            )
    return tuple(sorted(a % ndim for a in axes))


def _shape_from_args(args: tuple[int | Sequence[int], ...]) -> Shape:
    """Accept both ``f(3, 4)`` and ``f((3, 4))``."""
    if len(args) == 1 and not isinstance(args[0], int):
        return tuple(int(n) for n in args[0])
    return tuple(int(n) for n in args)  # type: ignore[arg-type]


def stack(blocks: Sequence[Numbers | Any], axis: int = 0) -> Numbers:
    """Blocks of the same shape, piled up along a new dimension.

    ``sb.stack([a, b, c], axis=1)`` with three blocks of shape (32, 16) gives a block
    of shape (32, 3, 16). Each block gets back the blame of its own layer.
    """
    items = [block if isinstance(block, Numbers) else Numbers(block) for block in blocks]
    if not items:
        raise WrongShapeError(
            "stack() needs at least one block of numbers.",
            try_this="sb.stack([a, b], axis=0)",
        )
    shapes = {item.shape for item in items}
    if len(shapes) > 1:
        raise WrongShapeError(
            f"stack() needs blocks of the same shape. got {sorted(shapes)}.",
            try_this="reshape them first, so they line up",
        )
    backend = get_backend()
    ndim = len(items[0].shape) + 1
    where = axis if axis >= 0 else ndim + axis
    if not 0 <= where < ndim:
        raise WrongShapeError(
            f"stack() can put the new dimension from 0 to {ndim - 1}, not {axis}.",
            try_this="axis=0 puts the blocks first, axis=-1 last",
        )
    out = Numbers._from_op(
        backend.stack([item.data for item in items], where), tuple(items), "stack"
    )

    def backward(out: Numbers) -> None:
        # Each block gets back its own layer of the blame.
        for position, item in enumerate(items):
            index = (slice(None),) * where + (position,)
            item._receive_blame(out.blame[index])

    out._backward = backward
    return out


def _index_words(index: Any) -> str:
    parts = index if isinstance(index, tuple) else (index,)
    words = []
    for part in parts:
        if isinstance(part, slice):
            start = "" if part.start is None else part.start
            stop = "" if part.stop is None else part.stop
            words.append(f"{start}:{stop}" if part.step is None else f"{start}:{stop}:{part.step}")
        elif isinstance(part, int):
            words.append(str(part))
        else:
            words.append("...")
    return ", ".join(words)
