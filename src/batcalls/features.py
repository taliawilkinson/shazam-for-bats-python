"""Per-call features.

Port of: matlab_reference/zcr.m and matlab_reference/extract_call_features.m
"""
import numpy as np


def zcr(x):
    """Zero-crossing rate: fraction of adjacent sample pairs that change sign.

    A sample exactly equal to 0 counts as positive (as in the MATLAB).
    For a pure tone at f Hz sampled at fs, ZCR ~= 2 f / fs (two crossings per cycle).
    """
    signs = np.sign(np.asarray(x, dtype=float).ravel())
    signs[signs == 0] = 1
    return float(np.sum(signs[:-1] * signs[1:] < 0) / (len(signs) - 1))


def extract_call_features(seg, fs, fmin, fmax):
    """Return dict: duration_ms, rms, zcr, peak_freq_khz, bandwidth_khz.

    peak_freq_khz : largest FFT magnitude inside [fmin, fmax]
    bandwidth_khz : span from first to last in-band bin within 15 dB of the peak
    FFT length    : max(256, next power of two >= len(seg)), zero-padded.
    """
    x = np.asarray(seg, dtype=float).ravel()
    n = len(x)
    feat = {
        "duration_ms": 1000 * n / fs,
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "zcr": zcr(x),
    }

    nfft = max(256, int(2 ** np.ceil(np.log2(n))))
    mag = np.abs(np.fft.fft(x, n=nfft))[: nfft // 2]
    freqs = np.arange(nfft // 2) * fs / nfft
    in_band = (freqs >= fmin) & (freqs <= fmax)
    mag_b, freqs_b = mag[in_band], freqs[in_band]

    if mag_b.size == 0 or mag_b.max() == 0:
        feat.update(peak_freq_khz=0.0, bandwidth_khz=0.0)
        return feat

    level_db = 20 * np.log10(mag_b / mag_b.max() + 1e-12)
    feat["peak_freq_khz"] = float(freqs_b[np.argmax(mag_b)] / 1000)
    above = np.flatnonzero(level_db > -15)
    feat["bandwidth_khz"] = float((freqs_b[above[-1]] - freqs_b[above[0]]) / 1000)
    return feat
