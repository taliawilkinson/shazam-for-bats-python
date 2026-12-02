"""Convert the MATLAB call table (calls_with_band.mat) into data/calls.csv.

Usage:  python scripts/convert_mat.py [path/to/calls_with_band.mat]

This is plumbing, not analysis: it only reshapes your MATLAB struct array
into a pandas DataFrame (one row per detected call).
"""
import sys
from pathlib import Path

import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]


def load_calls_mat(path):
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    rows = [{name: getattr(c, name) for name in c._fieldnames} for c in m["calls"]]
    df = pd.DataFrame(rows)
    if "band" in m:
        df["band"] = list(m["band"])
    df["date"] = df["date"].astype(str)
    return df


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "calls_with_band.mat"
    df = load_calls_mat(src)
    out = ROOT / "data" / "calls.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} calls from {df['file'].nunique()} recordings to {out}")
    print(df["date"].value_counts().to_string())
