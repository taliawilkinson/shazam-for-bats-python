import numpy as np
import pytest

from batcalls.features import extract_call_features, zcr
from conftest import tone


def test_zcr_of_a_tone(fs):
    # a sine crosses zero twice per cycle, so ZCR ~= 2 f / fs
    assert zcr(tone(40_000, 0.01)) == pytest.approx(2 * 40_000 / fs, rel=0.02)


def test_zcr_zero_counts_as_positive():
    assert zcr([0, 1, -1, 0]) == pytest.approx(2 / 3)


def test_features_of_a_tone(fs):
    x = tone(60_000, 0.005, amp=0.4)
    feat = extract_call_features(x, fs, 12_000, 128_000)
    assert set(feat) == {"duration_ms", "rms", "zcr", "peak_freq_khz", "bandwidth_khz"}
    assert feat["duration_ms"] == pytest.approx(5.0)
    assert feat["rms"] == pytest.approx(0.4 / np.sqrt(2), rel=0.01)
    assert feat["peak_freq_khz"] == pytest.approx(60, abs=0.5)
    assert 0 < feat["bandwidth_khz"] < 5          # a pure tone is narrow


def test_silent_segment_gives_zeros(fs):
    feat0 = extract_call_features(np.zeros(500), fs, 12_000, 128_000)
    assert feat0["peak_freq_khz"] == 0 and feat0["bandwidth_khz"] == 0
