import numpy as np

from batcalls.labels import HIGH, LOW, MID, assign_band


def test_band_edges():
    got = assign_band([10, 34.99, 35, 50, 75, 75.01, 120])
    assert list(got) == [LOW, LOW, MID, MID, MID, HIGH, HIGH]


def test_accepts_numpy_and_returns_array():
    out = assign_band(np.array([20.0, 100.0]))
    assert isinstance(out, np.ndarray) and len(out) == 2
