from pathlib import Path

import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from batcalls.classify import FEATURES, make_knn

CSV = Path(__file__).resolve().parents[1] / "data" / "calls.csv"


def test_pipeline_shape():
    m = make_knn(7)
    assert isinstance(m, Pipeline)
    assert m[-1].n_neighbors == 7
    clone(m)                                # must be a valid, unfitted estimator


def test_peak_frequency_not_a_feature():
    assert "peak_freq_khz" not in FEATURES


@pytest.mark.skipif(not CSV.exists(), reason="run scripts/convert_mat.py first")
def test_reproduces_matlab_night_split():
    df = pd.read_csv(CSV, dtype={"date": str})
    tr, te = df[df.date == "20251214"], df[df.date == "20251215"]
    acc = make_knn(5).fit(tr[FEATURES], tr.band).score(te[FEATURES], te.band)
    assert acc == pytest.approx(0.953, abs=0.01)    # report: 95.3%
