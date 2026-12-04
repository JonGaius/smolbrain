"""The general checking tools: proofs, sureness, confusion, charts, blame, the diary."""

import sys
import types

import pytest

import smolbrain as sb
from smolbrain.observe import (
    Confusion,
    Diary,
    HowSure,
    blame_map,
    draw_blame,
    progress_chart,
    progress_picture,
    prove_choices,
    prove_numbers,
    what_mattered,
)


def test_a_proof_of_choices_counts_and_compares_with_a_lazy_brain() -> None:
    proof = prove_choices(["a", "b", "a", "a"], ["a", "b", "b", "b"], loss=0.5)
    assert proof.right == 2
    assert proof.score == 0.5
    assert proof.lazy_answer == "b"
    assert proof.lazy_score == 0.75
    assert str(proof) == (
        "right 2 times out of 4: 50.0%\n(always answering b would be right 75.0% of the time)"
    )
    assert repr(proof) == "Proof(right 50.0% of 4 examples)"


def test_a_proof_says_yes_and_no_and_counts_lists() -> None:
    assert prove_choices([True, False], [True, True], loss=0.1).lazy_answer == "yes"
    proof = prove_choices([["x"], ["x", "y"]], [["x"], ["y"]], loss=0.1)
    assert proof.right == 1


def test_a_proof_of_numbers_says_how_far_off() -> None:
    proof = prove_numbers([1.0, 3.0], [2.0, 2.0], loss=1.0)
    assert proof.score is None
    assert proof.off_by == 1.0
    assert proof.lazy_score == 0.0  # the average, 2, is exactly right here
    assert str(proof).startswith("off by 1 on average, on 2 examples")
    assert repr(proof) == "Proof(off by 1 on average, on 2 examples)"
    assert prove_numbers([[1.0, 1.0]], [[0.0, 3.0]], loss=1.0).off_by == 1.5


def test_how_sure_prints_the_most_likely_first_and_hides_the_tiny_ones() -> None:
    sure = HowSure({"cat": 0.25, "dog": 0.7495, "fish": 0.0005, True: 0.0})
    assert repr(sure) == "75.0% dog, 25.0% cat, and 2 others below 0.1%"
    assert sure["fish"] == 0.0005
    assert repr(HowSure({False: 0.0})) == "nothing above 0.1%, and 1 other below 0.1%"


def test_the_confusion_table_counts_and_names_the_worst_mistakes() -> None:
    confusion = Confusion(
        ["cat", "dog"], ["cat", "cat", "cat", "dog"], ["cat", "dog", "dog", "dog"]
    )
    assert confusion.counts == [[1, 0], [2, 1]]
    assert confusion.most_confused() == [("dog", "cat", 2)]
    text = str(confusion)
    assert "guessed" in text
    assert "dog taken for cat: 2 times" in text
    assert repr(confusion) == "Confusion(2 choices)"
    assert "most confused" not in str(Confusion([0, 1], [0, 1], [0, 1]))


def test_the_progress_chart_draws_both_lines() -> None:
    history = sb.History([0.9, 0.5, 0.2], check_losses=[0.8, 0.6, 0.7])
    chart = progress_chart(history)
    assert chart.startswith("wrong by\n0.9 |*")
    assert "0.2 |" in chart
    assert "o" in chart
    assert chart.endswith("* learning data   o check data")
    lines = chart.splitlines()
    assert lines[-3].strip().startswith("1")
    assert lines[-3].rstrip().endswith("3  round")


def test_the_progress_chart_squeezes_many_rounds_and_handles_one() -> None:
    long = progress_chart(sb.History([1 / (i + 1) for i in range(500)]), width=40)
    assert max(len(line) for line in long.splitlines()) < 60
    assert "500  round" in long
    one = progress_chart(sb.History([1.0]))
    assert "1  round" in one
    assert "11" not in one


def test_no_progress_to_show_before_learning() -> None:
    with pytest.raises(sb.NoDataError, match="hasn't learned"):
        progress_chart(sb.History())


def test_the_picture_uses_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[str] = []

    class Axes:
        def plot(self, rounds: object, losses: list[float], label: str) -> None:
            drawn.append(label)

        def set_xlabel(self, text: str) -> None: ...

        def set_ylabel(self, text: str) -> None: ...

        def legend(self) -> None: ...

    pyplot = types.SimpleNamespace(subplots=lambda: ("figure", Axes()), show=lambda: None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    figure = progress_picture(sb.History([0.5, 0.4], check_losses=[0.6, 0.5]))
    assert figure == "figure"
    assert drawn == ["learning data", "check data"]


def test_the_picture_says_how_to_get_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)  # makes the import fail
    with pytest.raises(sb.NotFoundError, match=r"smolbrain\[plot\]"):
        progress_picture(sb.History([0.5]))


def test_blame_map_finds_the_input_that_matters() -> None:
    sb.same_luck(0)
    layer = sb.neurons(1)
    x = sb.numbers([[1.0, 2.0]])
    layer(x)
    layer.weights = sb.numbers([[3.0], [0.0]], blame_me=True)
    blame = blame_map(layer, x, lambda out: out.sum())
    assert blame.tolist() == [[3.0, 0.0]]
    assert all(n.blame is None for n in layer.learnable())


def test_draw_blame_draws_bars_for_columns_and_pictures_for_images() -> None:
    bars = draw_blame(sb.numbers([1.0, 2.0]), sb.numbers([1.0, 0.5]), ["size", "age"])
    assert bars.splitlines()[0] == "  size  " + "#" * 30 + "  100%"
    assert "age" in bars
    assert "50%" in bars
    assert "column 0" in draw_blame(sb.numbers([1.0]), sb.numbers([0.0]))
    picture = draw_blame(sb.zeros(4, 4), sb.ones(4, 4))
    assert "the example" in picture
    assert "what mattered" in picture


def test_the_diary_keeps_the_last_word_and_reads_in_order() -> None:
    diary = Diary()
    diary.write("judge", "judged by surprise.")
    diary.write("looks", "looks at 2 columns.")
    diary.write("extra", "something else.")
    diary.write("judge", "judged by squared_error.")
    assert diary.read("bro", ["looks", "judge"]).splitlines() == [
        'brain "bro": what it decided, and why',
        "",
        "- looks at 2 columns.",
        "- judged by squared_error.",
        "- something else.",
    ]


def test_what_mattered_keeps_the_ink_that_pushed_toward_the_answer() -> None:
    image = sb.numbers([[1.0, 0.0], [1.0, 0.5]])
    blame = sb.numbers([[2.0, 5.0], [-1.0, 4.0]])
    assert what_mattered(image, blame).tolist() == [[2.0, 0.0], [0.0, 2.0]]
    assert what_mattered(sb.numbers([1.0, 2.0]), sb.numbers([-3.0, 1.0])).tolist() == [3.0, 1.0]
