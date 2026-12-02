import numpy as np

from batcalls.detect import detect_calls
from batcalls.spectrogram import compute_spectrogram_db
from conftest import FS, tone


def _recording():
    """0.5 s of quiet noise with two 5 ms, 45 kHz 'calls' at 0.1 s and 0.3 s."""
    rng = np.random.default_rng(0)
    x = 0.001 * rng.normal(size=int(0.5 * FS))
    for start in (0.1, 0.3):
        i = int(start * FS)
        c = tone(45_000, 0.005)
        x[i:i + len(c)] += c
    return x


def test_finds_two_calls_at_the_right_times():
    S, f, t = compute_spectrogram_db(_recording(), FS, 512, 64)
    segs = detect_calls(S, f, t, 12_000, 128_000)
    assert segs.shape == (2, 2)
    assert np.allclose(segs[:, 0], [0.1, 0.3], atol=0.003)
    assert np.all(segs[:, 1] > segs[:, 0])


def test_gap_merging():
    S, f, t = compute_spectrogram_db(_recording(), FS, 512, 64)
    # with a 0.5 s merge gap, the two calls become one segment
    segs = detect_calls(S, f, t, 12_000, 128_000, min_gap_s=0.5)
    assert segs.shape == (1, 2)


def test_nothing_detected_returns_empty():
    t = np.linspace(0, 1, 50)
    f = np.linspace(0, 128_000, 10)
    S = np.zeros((10, 50))                  # flat energy -> nothing above threshold
    assert detect_calls(S, f, t, 12_000, 128_000).shape == (0, 2)


def test_uses_sample_std():
    # energy: 9 quiet frames and 1 loud one. With N-1 std (MATLAB) the loud frame
    # sits just below mean + 2*std when k_std=2.85; with N std it sits above.
    f = np.array([50_000.0])
    t = np.arange(10) * 0.01
    energy_db = np.zeros(10)
    energy_db[5] = 10.0
    S = energy_db[None, :]                  # one row, so frame energy in dB == S
    m, s_n, s_n1 = energy_db.mean(), energy_db.std(), energy_db.std(ddof=1)
    k = (10 - m) / s_n1 + 0.01            # loud frame below thresh with N-1 std ...
    assert 10 > m + k * s_n               # ... but above it with N std
    assert detect_calls(S, f, t, 0, 100_000, k_std=k).shape == (0, 2)
