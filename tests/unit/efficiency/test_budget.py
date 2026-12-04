"""How much memory learning takes: the budget, checked against reality."""

import tracemalloc

import pytest

import smolbrain as sb
from smolbrain.efficiency import Budget, thinking_memory
from smolbrain.hardware import Machine


def images(count: int = 256) -> sb.Dataset:
    sb.same_luck(0)
    return sb.from_lists(sb.random(count, 12, 12).tolist(), [str(i % 3) for i in range(count)])


def seeing() -> sb.Brain:
    bro = sb.Brain("seeing")
    bro.thinks_with(sb.pattern_finder(4), sb.shrink(2), sb.flatten(), 16)
    return bro


def test_the_budget_is_close_to_what_learning_really_takes() -> None:
    sb.same_luck(0)
    labels = [str(i % 3) for i in range(512)]
    data = sb.from_lists(sb.random(512, 28, 28).tolist(), labels)
    for bite in (32, 128):
        bro = sb.Brain("seeing")
        bro.thinks_with(sb.pattern_finder(8), sb.shrink(2), sb.flatten(), 16)
        budget = bro.budget(data, bite_size=bite, quiet=True)
        tracemalloc.start()
        bro.be_wrong_less(data, times=1, bite_size=bite, quiet=True)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        needed = budget.total - (budget.data or 0)
        assert 0.8 * needed < peak < 1.25 * needed


def test_the_budget_counts_each_part(capsys: pytest.CaptureFixture[str]) -> None:
    bro = seeing()
    bro.learns_like("plain_steps")
    bro.pretend_bigger_bites(4)
    budget = bro.budget(images(), bite_size=8)
    assert budget.numbers == 4 * 10 + 100 * 16 + 16 + 16 * 3 + 3
    assert budget.weights == budget.blame == budget.numbers * 4
    assert budget.steps == budget.weights  # plain_steps remembers 1 per number
    assert budget.step == 2 * 100 * 16 * 4  # 2 per number of its biggest layer
    assert budget.bite == 8 * thinking_memory(bro, (12, 12))
    assert budget.data == 256 * 144 * 4 + 256 * 4
    text = capsys.readouterr().out
    assert "in bites of 8, 4 per step (it feels like 32)" in text
    assert "plain_steps' memory" in text
    assert "the data" in text
    assert sb.Brain.estimate_memory is sb.Brain.budget


def test_the_budget_chooses_bites_like_learning_does() -> None:
    bro = seeing()
    assert bro.budget(images(64), quiet=True).bite_size == 64  # few: all at once
    bro = seeing()
    assert bro.budget(images(1100), quiet=True).bite_size == 32
    bro = seeing()
    bro.looks_at(sb.image(12, 12))
    bro.answers("0", "1", "2")
    without = bro.budget(quiet=True)
    assert without.data is None
    assert without.bite_size == 32
    assert "(plus the data: bro.budget(data) counts it)" in str(without)


def test_the_budget_needs_to_know_the_examples() -> None:
    with pytest.raises(sb.WrongThingError, match="doesn't know what it looks at"):
        seeing().budget()
    bro = seeing()
    bro.looks_at(sb.image(12, 12))
    with pytest.raises(sb.NoAnswerError):
        bro.budget()


def _budget(total_free: int | None) -> Budget:
    machine = Machine(memory=None, free_memory=total_free, cores=1, system="Linux")
    return Budget(
        name="x", numbers=1, weights=1000, blame=1000, steps=0, steps_name="plain_steps",
        steps_per_number=0, step=0, bite_size=1, bites_per_step=1, bite=0, examples=None,
        data=None, machine=machine,
    )  # fmt: skip


def test_the_verdict() -> None:
    assert "it fits: 20% of the 9.8 KB free" in str(_budget(10_000))
    assert "it fits easily" in str(_budget(10**9))
    assert "doesn't fit in the 1000 bytes free" in str(_budget(1000))
    assert "unknown: compare yourself" in str(_budget(None))
