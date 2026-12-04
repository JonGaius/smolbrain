"""The NumPy backend fulfils the Backend protocol."""

from smolbrain.backend import Backend, NumpyBackend, get_backend


def test_default_backend_is_numpy() -> None:
    assert get_backend().name == "numpy"


def test_numpy_backend_matches_the_protocol() -> None:
    backend: Backend = NumpyBackend()
    assert backend.shape(backend.zeros((2, 3), "float32")) == (2, 3)


def test_seed_makes_random_repeatable() -> None:
    backend = NumpyBackend()
    backend.seed(42)
    first = backend.to_python(backend.random((3,), "float32"))
    backend.seed(42)
    assert backend.to_python(backend.random((3,), "float32")) == first


def test_sum_and_shape_helpers() -> None:
    backend = NumpyBackend()
    x = backend.ones((2, 3), "float32")
    assert backend.shape(backend.sum(x, (1,), True)) == (2, 1)
    assert backend.shape(backend.transpose(x, (1, 0))) == (3, 2)
    assert backend.shape(backend.broadcast_to(backend.ones((1, 3), "float32"), (4, 3))) == (4, 3)
    assert "1." in backend.pretty(x)


def test_chance_is_between_0_and_1_and_repeatable() -> None:
    backend = NumpyBackend()
    backend.seed(1)
    first = backend.chance((1000,), "float32")
    backend.seed(1)
    assert (backend.chance((1000,), "float32") == first).all()
    assert first.min() >= 0
    assert first.max() < 1
    assert backend.dtype(first) == "float32"
