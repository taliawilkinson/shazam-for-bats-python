import numpy as np
import pytest

FS = 256_000


@pytest.fixture
def fs():
    return FS


def tone(freq_hz, dur_s, fs=FS, amp=0.5):
    t = np.arange(int(round(dur_s * fs))) / fs
    return amp * np.sin(2 * np.pi * freq_hz * t)
