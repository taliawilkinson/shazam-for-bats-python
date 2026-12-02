"""End-to-end: recordings -> detected calls -> features -> data/calls_from_wav.csv

Port of: matlab_reference/run_all_detection.m
Needs the raw recordings in data/Bodnant/*.wav.

Usage:  python scripts/run_detection.py
"""
from pathlib import Path

import pandas as pd
from scipy.io import wavfile

from batcalls.detect import detect_calls
from batcalls.features import extract_call_features
from batcalls.labels import assign_band
from batcalls.spectrogram import compute_spectrogram_db

ROOT = Path(__file__).resolve().parents[1]
FRAME, HOP = 512, 64
FMIN, FMAX = 12_000, 128_000
PAD_S = 0.0015          # 1.5 ms padding either side of each detected call


def load_wav(path):
    """scipy reads 16-bit PCM as int16; MATLAB's audioread returns floats in [-1, 1]."""
    fs, x = wavfile.read(path)
    return fs, x.astype(float) / 32768.0


def main():
    rows = []
    for path in sorted((ROOT / "data" / "Bodnant").glob("*.wav")):
        fs, x = load_wav(path)
        S_db, f, t = compute_spectrogram_db(x, fs, FRAME, HOP)
        segs = detect_calls(S_db, f, t, FMIN, FMAX, k_std=2.0, min_gap_s=0.008, min_dur_s=0.001)
        date = path.stem.split("_")[3]

        for call_idx, (start_s, end_s) in enumerate(segs, start=1):
            s = max(0, int(round(start_s * fs)) - int(round(PAD_S * fs)))
            e = min(len(x), int(round(end_s * fs)) + int(round(PAD_S * fs)) + 1)  # +1: inclusive end, like MATLAB
            segment = x[s:e]
            if len(segment) < 20:
                continue
            feat = extract_call_features(segment, fs, FMIN, FMAX)
            rows.append({"file": path.name, "call_idx": call_idx, "start_s": start_s,
                         "end_s": end_s, "date": date, **feat})
        print(f"{path.name}: {len(segs)} calls")

    df = pd.DataFrame(rows)
    df["band"] = assign_band(df["peak_freq_khz"])
    df.to_csv(ROOT / "data" / "calls_from_wav.csv", index=False)
    print(f"\nTotal calls detected: {len(df)}  (MATLAB found 526)")


if __name__ == "__main__":
    main()
