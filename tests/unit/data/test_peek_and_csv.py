"""peek, and from_csv."""

from pathlib import Path

import pytest

import smolbrain as sb


def write(tmp_path: Path, text: str, name: str = "table.csv") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_peek_a_table(capsys: pytest.CaptureFixture[str]) -> None:
    data = sb.from_csv(
        Path(sb.datasets.registry.BUNDLED / "flowers.csv"), answer="kind", name="flowers"
    )
    sb.peek(data, 2)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == (
        "flowers: 150 examples of 4 columns, answers one of: setosa, versicolor, virginica"
    )
    assert "sepal_length  sepal_width  petal_length  petal_width  ->  kind" in out
    assert "5.1          3.5           1.4          0.2  ->  setosa" in out
    assert sb.head is sb.peek


def test_peek_shows_missing_values_and_unnamed_columns(capsys: pytest.CaptureFixture[str]) -> None:
    sb.peek(sb.from_lists([[1.0, float("nan")]], [2.5]))
    out = capsys.readouterr().out
    assert "column 0  column 1  ->  answer" in out
    assert "1         ?  ->  2.5" in out


def test_peek_draws_images(capsys: pytest.CaptureFixture[str]) -> None:
    image = [[0.0] * 4, [1.0] * 4, [0.0] * 4, [0.0] * 4]
    data = sb.Dataset(sb.numbers([image] * 5), sb.numbers([1, 2, 3, 4, 5]), choices=10)
    sb.peek(data, 5)
    out = capsys.readouterr().out
    assert "@@@@   @@@@   @@@@   @@@@" in out
    assert "-> 1" in out
    assert "-> 5" in out  # the fifth one, on a second line


def test_peek_other_shapes(capsys: pytest.CaptureFixture[str]) -> None:
    sb.peek(sb.Dataset(sb.zeros(1, 2, 2, 3), sb.zeros(1)), 3)
    assert "example 0: shape (2, 2, 3)" in capsys.readouterr().out


def test_from_csv_with_number_answers(tmp_path: Path) -> None:
    path = write(tmp_path, "rooms,area,note,price\n3,70,a,250\n2,,b,180\n")
    data = sb.from_csv(path, answer="price", ignore=["note"])
    assert data.name == "table"
    assert data.columns == ["rooms", "area"]
    assert data.answers_are_numbers
    rows = data.inputs.tolist()
    assert rows[0] == [3, 70]
    assert rows[1][1] != rows[1][1]  # missing: NaN
    assert data.answers.tolist() == [250, 180]


def test_from_csv_with_word_answers(tmp_path: Path) -> None:
    path = write(tmp_path, "size,kind\n1,small\n9,big\n")
    data = sb.from_csv(path, answer="kind", name="things")
    assert data.choices == ["big", "small"]
    assert data.answers.tolist() == [1, 0]
    assert sb.read_csv is sb.from_csv


def test_from_csv_explains_problems(tmp_path: Path) -> None:
    write(tmp_path, "a,b\n1,2\n")
    with pytest.raises(sb.NotFoundError, match=r'did you mean "table\.csv"'):
        sb.from_csv(tmp_path / "tabel.csv", answer="b")
    with pytest.raises(sb.NotFoundError, match='did you mean "price"'):
        sb.from_csv(write(tmp_path, "rooms,price\n1,2\n"), answer="prise")
    with pytest.raises(sb.NoDataError, match="no examples"):
        sb.from_csv(write(tmp_path, "rooms,price\n"), answer="price")
    with pytest.raises(sb.BadDataError, match=r'line 2: column "city" holds "Paris"'):
        sb.from_csv(write(tmp_path, "city,price\nParis,2\n"), answer="price")
    with pytest.raises(sb.BadDataError, match=r"line 3 .* has no answer"):
        sb.from_csv(write(tmp_path, "rooms,kind\n1,big\n2,\n"), answer="kind")
