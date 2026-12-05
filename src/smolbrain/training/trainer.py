"""``be_wrong_less``: the training loop.

This is the loop from chapters 1 and 2, packed into one function:

1. the brain guesses;
2. the judge says how wrong the guesses are (the loss);
3. ``find_who_to_blame()`` gives every number its share of the blame;
4. the optimizer moves every number a little, against its blame.

Repeat for every bite of the data (a *batch*), and that's one round (an *epoch*).
Repeat for as many rounds as asked.

Dictionary, section 5.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from smolbrain.backend import Array, get_backend
from smolbrain.core import Numbers, no_blame
from smolbrain.errors import (
    GaveUpError,
    NoDataError,
    NothingToBlameError,
    NotLearningWarning,
    WrongShapeError,
    teach,
)
from smolbrain.layers import Layer, learning_mode
from smolbrain.layers.base import taken_costs
from smolbrain.training.callbacks import calm_down as calm_blame_down
from smolbrain.training.history import History
from smolbrain.training.losses import Judge, find_judge
from smolbrain.training.optimizers import OptimizerMaker, make_optimizer
from smolbrain.training.schedulers import slowed_down_step

__all__ = ["be_wrong_less", "compute_loss", "how_wrong", "train"]


def be_wrong_less(
    brain: Layer,
    inputs: Numbers | object,
    answers: Numbers | object,
    *,
    times: int = 10,
    judged_by: str | Judge = "squared_error",
    learns_like: str | OptimizerMaker = "smart_steps",
    step: float | None = None,
    carefully: bool = False,
    bite_size: int | None = None,
    calm_down: float | None = None,
    slow_down_over_time: bool = False,
    stop_when_bored: int | None = None,
    check_with: tuple[object, object] | None = None,
    pretend_bigger_bites: int = 1,
    quiet: bool = False,
) -> History:
    """Teach ``brain`` to give ``answers`` for ``inputs``. Returns the :class:`History`.

    - ``times``: how many rounds. Each round goes through all the data once.
    - ``judged_by``: how to measure wrong: ``"squared_error"`` (numbers, the default),
      ``"yes_no_surprise"`` (yes/no) or ``"surprise"`` (one choice among several).
    - ``learns_like``: how to step: ``"smart_steps"`` (Adam, the default) or
      ``"plain_steps"`` (SGD).
    - ``step``: the step size (learning rate). ``carefully=True`` divides it by 10.
    - ``bite_size``: how many examples per step. ``None`` uses all of them at once.
      With a bite size, the data is shuffled every round.
    - ``calm_down``: a limit on the size of the blame (gradient clipping), like 1.0.
    - ``slow_down_over_time``: shrink the step size gently until the last round.
    - ``stop_when_bored``: stop if the loss hasn't improved for that many rounds.
    - ``check_with``: ``(inputs, answers)`` the brain does *not* learn from. After
      each round, it is measured on them too: that's how you see it memorizing.
      ``stop_when_bored`` then watches this loss instead.
    - ``pretend_bigger_bites``: take one step every that many bites, with their
      blame added up. Steps as good as with bites that many times bigger, with
      the memory of one small bite (*gradient accumulation*).
    - ``quiet``: don't print progress.
    """
    judge = find_judge(judged_by)
    _check_pretend(pretend_bigger_bites)
    inputs, answers = _as_numbers(inputs), _as_numbers(answers)
    count = _check_data(inputs, answers)
    check = None
    if check_with is not None:
        check = _as_numbers(check_with[0]), _as_numbers(check_with[1])
        _check_data(*check)

    with no_blame():
        # Some layers learn from all the data before training (make_it_fair).
        brain.get_to_know(inputs)
        # Layers that build their weights on first use need to see data once.
        brain(_rows(inputs, get_backend().arange(1, "int64")))
    numbers = brain.learnable()
    if not numbers:
        raise NothingToBlameError(
            f"{type(brain).__name__} has nothing to learn: no numbers with blame_me=True.",
            try_this="build it from sb.neurons(), or create its numbers with blame_me=True",
        )

    optimizer = make_optimizer(learns_like, numbers, step=step)
    if carefully:
        optimizer.step_size /= 10
    start_step = optimizer.step_size

    history = History()
    best, bored = math.inf, 0
    report_every = max(1, times // 10)
    width = len(str(times))

    for round_number in range(times):
        if slow_down_over_time:
            optimizer.step_size = slowed_down_step(start_step, round_number, times)

        total = 0.0
        bites = list(_bites(count, bite_size))
        for start in range(0, len(bites), pretend_bigger_bites):
            # One step for a group of bites: their blame adds up, each counting
            # for its share of the group (as if they were one big bite).
            group = bites[start : start + pretend_bigger_bites]
            in_group = sum(_length(rows, count) for rows in group)
            optimizer.forget_blame()
            for rows in group:
                x, y = _rows(inputs, rows), _rows(answers, rows)
                # quiet_overflow: GaveUpError explains it better than NumPy's warnings.
                taken_costs()  # nothing left over from an earlier call
                with learning_mode(), get_backend().quiet_overflow():
                    loss = _with_costs(judge(brain(x), y), y)
                value = loss.item()
                if not math.isfinite(value):
                    raise GaveUpError(
                        f"the numbers exploded at round {round_number + 1}: the loss became "
                        f"{value}.",
                        try_this="carefully=True, a smaller step=, or calm_down=1.0",
                    )
                share = _length(rows, count) / in_group
                (loss * share if share != 1 else loss).find_who_to_blame()
                total += value * _length(rows, count)
            if calm_down is not None:
                calm_blame_down(numbers, calm_down)
            optimizer.take_step()

        round_loss = total / count
        history.losses.append(round_loss)
        watched = round_loss
        line = f"wrong by {_short(round_loss)}"
        if check is not None:
            watched = _loss_on(brain, judge, *check)
            history.check_losses.append(watched)
            line += f" ({_short(watched)} on the check data)"
        done = round_number + 1
        if not quiet and (done % report_every == 0 or done == 1 or done == times):
            print(f"round {done:>{width}}/{times}  {line}")

        if stop_when_bored is not None:
            if watched < best * (1 - BORED_BELOW):
                best, bored = watched, 0
            else:
                bored += 1
            if bored >= stop_when_bored:
                history.stopped_early = True
                if not quiet:
                    where = " on the check data" if check is not None else ""
                    print(
                        f"bored: no progress{where} for {stop_when_bored} rounds. "
                        f"stopped at round {done}."
                    )
                break

    optimizer.forget_blame()
    _warn_if_not_learning(history)
    return history


def how_wrong(
    brain: Layer,
    inputs: Numbers | object,
    answers: Numbers | object,
    *,
    judged_by: str | Judge = "squared_error",
) -> float:
    """The loss of ``brain`` on some data, without learning anything."""
    inputs, answers = _as_numbers(inputs), _as_numbers(answers)
    _check_data(inputs, answers)
    with no_blame():
        return find_judge(judged_by)(brain(inputs), answers).item()


#: ``stop_when_bored`` counts a round as progress only if it is at least this much
#: better (0.1%) than the best so far. Tiny improvements forever are boring too.
BORED_BELOW = 0.001


def _warn_if_not_learning(history: History) -> None:
    if history.rounds < 10:
        return
    first, last = history.first, history.last
    if last > first * 1.01:
        teach(
            NotLearningWarning,
            f"the brain got more wrong: from {first:.4f} to {last:.4f} "
            f"in {history.rounds} rounds. its steps are probably too big.",
            try_this="carefully=True, or a smaller step=",
        )
    elif last >= first * 0.99:
        teach(
            NotLearningWarning,
            f"wrong by about the same amount after {history.rounds} rounds "
            f"({first:.4f} at first, {last:.4f} at the end).",
            try_this="a bigger brain, a bigger step=, or more rounds",
        )


#: Serious alias of :func:`be_wrong_less`.
train = be_wrong_less
#: Serious alias of :func:`how_wrong`.
compute_loss = how_wrong


# ---------------------------------------------------------------- helpers


def _loss_on(brain: Layer, judge: Judge, inputs: Numbers, answers: Numbers) -> float:
    """The loss on some data, without learning, a slice at a time to save memory."""
    count, total = inputs.shape[0], 0.0
    backend = get_backend()
    if count <= CHECK_SLICE:  # all at once (the points of a graph must stay together)
        with no_blame(), backend.quiet_overflow():
            return judge(brain(inputs), answers).item()
    with no_blame(), backend.quiet_overflow():
        for start in range(0, count, CHECK_SLICE):
            rows = backend.arange(min(CHECK_SLICE, count - start), "int64") + start
            part = judge(brain(_rows(inputs, rows)), _rows(answers, rows)).item()
            total += part * len(rows)
    return total / count


#: How many examples ``check_with`` measures at once.
CHECK_SLICE = 4096


def _with_costs(loss: Numbers, answers: Numbers) -> Numbers:
    """The judge's loss, plus the costs layers added while thinking (``fuzzy_middle``).

    Judges average over every number of the answers; a layer's cost is per example.
    To add them fairly, the cost is shared among the numbers of one answer: for a
    VAE, that's the usual balance between copying well and staying fuzzy.
    """
    costs = taken_costs()
    if not costs:
        return loss
    per_answer = max(1, answers.size // max(1, answers.shape[0]))
    for cost in costs:
        loss = loss + cost * (1.0 / per_answer)
    return loss


def _check_pretend(times: int) -> None:
    if not isinstance(times, int) or isinstance(times, bool) or times < 1:
        raise WrongShapeError(
            f"pretend_bigger_bites is a number of bites per step, from 1. got {times!r}.",
            try_this="pretend_bigger_bites=4: one step every 4 bites",
        )


def _short(value: float) -> str:
    """0.0123 stays 0.0123; 137244477352837120.0 becomes 1.37e+17."""
    return f"{value:.4f}" if abs(value) < 1e5 else f"{value:.3g}"


def _as_numbers(data: Numbers | object) -> Numbers:
    return data if isinstance(data, Numbers) else Numbers(data)


def _check_data(inputs: Numbers, answers: Numbers) -> int:
    """How many examples there are, after checking inputs and answers match."""
    if len(inputs.shape) == 0 or inputs.shape[0] == 0:
        raise NoDataError(
            "be wrong less... at what? there are no examples in the inputs.",
            try_this="one example per row: inputs of shape (examples, ...)",
        )
    count = inputs.shape[0]
    if len(answers.shape) == 0 or answers.shape[0] != count:
        found = answers.shape[0] if answers.shape else 0
        raise WrongShapeError(
            f"there are {count} examples but {found} answers.",
            try_this="give exactly one answer per example",
        )
    return count


def _bites(count: int, bite_size: int | None) -> Iterator[Array | None]:
    """The rows of each bite. ``None`` means "all rows, in order"."""
    if bite_size is None or bite_size >= count:
        yield None
        return
    order = get_backend().shuffled_order(count)
    for start in range(0, count, bite_size):
        yield order[start : start + bite_size]


def _rows(data: Numbers, rows: Array | None) -> Numbers:
    if rows is None:
        return data
    picker = getattr(data, "pick_rows", None)  # points of a graph keep their graph
    if picker is not None:
        picked: Numbers = picker(rows)
        return picked
    return Numbers(get_backend().take(data.data, rows), dtype=data.dtype)


def _length(rows: Array | None, count: int) -> int:
    return count if rows is None else len(rows)
