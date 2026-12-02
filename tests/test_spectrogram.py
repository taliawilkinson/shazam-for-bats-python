import numpy as np

from batcalls.spectrogram import compute_spectrogram_db
from conftest import tone


def test_shapes_and_axes(fs):
    x = np.random.default_rng(0).normal(size=10_000)
    S, f, t = compute_spectrogram_db(x, fs, 512, 64)
    n_frames = (10_000 - 512) // 64 + 1
    assert S.shape == (256, n_frames)
    assert f.shape == (256,) and t.shape == (n_frames,)
    assert f[0] == 0 and np.isclose(f[1], fs / 512)
    assert np.isclose(t[0], 256 / fs)            # centre of the first frame
    assert np.isclose(t[1] - t[0], 64 / fs)


def test_tone_lands_in_right_bin(fs):
    S, f, _ = compute_spectrogram_db(tone(50_000, 0.01), fs, 512, 64)
    peak_hz = f[np.argmax(S.mean(axis=1))]
    assert abs(peak_hz - 50_000) <= fs / 512


def test_periodic_hann_matches_reference(fs):
    # one frame, so we can check against a hand-built periodic Hann window
    x = np.random.default_rng(1).normal(size=512)
    S, _, _ = compute_spectrogram_db(x, fs, 512, 64)
    n = np.arange(512)
    win = 0.5 - 0.5 * np.cos(2 * np.pi * n / 512)   # MATLAB hann(512, 'periodic')
    ref = 20 * np.log10(np.abs(np.fft.fft(x * win))[:256] + 1e-12)
    assert np.allclose(S[:, 0], ref)
