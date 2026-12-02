"""Rule-based frequency-band label (the proxy target used in the report).

Port of the labelling loop in matlab_reference/fig3_scatter.m
"""
import numpy as np

LOW, MID, HIGH = "Low (<35kHz)", "Mid (35-75kHz)", "High (>75kHz)"


def assign_band(peak_freq_khz):
    """< 35 kHz -> LOW, 35..75 kHz inclusive -> MID, > 75 kHz -> HIGH (vectorised)."""
    p = np.asarray(peak_freq_khz, dtype=float)
    return np.select([p < 35, p <= 75], [LOW, MID], default=HIGH)
