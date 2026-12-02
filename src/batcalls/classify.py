"""k-NN classifier as a scikit-learn Pipeline.

Port of: matlab_reference/fig5_classify.m and fig6_traintest_nights.m
"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

FEATURES = ["duration_ms", "rms", "zcr", "bandwidth_khz"]   # peak_freq_khz excluded: it defines the label


def make_knn(k=5):
    """Unfitted Pipeline: MinMaxScaler -> KNeighborsClassifier(k).

    The scaler sits inside the pipeline so its min/max are learned from the
    training rows only. (The MATLAB version normalised all calls before
    splitting, which leaks a little test-set information into training.)
    k-NN needs scaling because it uses Euclidean distance: unscaled, the
    feature with the largest range (duration in ms) would dominate.
    """
    return make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=k))
