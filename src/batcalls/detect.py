"""Adaptive energy-based call detector.

Port of: matlab_reference/detect_calls.m
"""
import numpy as np


def detect_calls(S_db, f, t, fmin, fmax, k_std=2.0, min_gap_s=0.008, min_dur_s=0.001):
    """Return an (n_calls, 2) array of [start_s, end_s].

    1. In-band frame energy: E = 10*log10(sum |X|^2 + eps) over fmin <= f <= fmax.
    2. Adaptive threshold: mean(E) + k_std * std(E), std with N-1 like MATLAB.
    3. Runs of above-threshold frames become segments (end = first inactive frame).
    4. Segments closer than min_gap_s are merged; ones shorter than min_dur_s dropped.
    """
    band = (f >= fmin) & (f <= fmax)
    power = (10 ** (S_db[band] / 20)) ** 2
    energy_db = 10 * np.log10(power.sum(axis=0) + 1e-12)
    active = energy_db > energy_db.mean() + k_std * energy_db.std(ddof=1)

    segments, start = [], None
    for i, is_active in enumerate(active):
        if is_active and start is None:
            start = t[i]
        elif not is_active and start is not None:
            segments.append([start, t[i]])
            start = None
    if start is not None:
        segments.append([start, t[-1]])
    if not segments:
        return np.empty((0, 2))

    merged = [segments[0]]
    for seg_start, seg_end in segments[1:]:
        if seg_start - merged[-1][1] < min_gap_s:
            merged[-1][1] = seg_end
        else:
            merged.append([seg_start, seg_end])
    merged = np.array(merged)
    return merged[(merged[:, 1] - merged[:, 0]) >= min_dur_s]
