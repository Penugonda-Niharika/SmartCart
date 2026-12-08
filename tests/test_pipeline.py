import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline import SegmentationModel, engineer_features, load_data, name_segments, remove_outliers  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load_data()


def test_data_shape(raw):
    assert raw.shape == (2240, 22)


def test_feature_engineering_has_no_nans(raw):
    df = engineer_features(raw)
    assert df["Income"].isna().sum() == 0
    assert {"Age", "Total_Spending", "Total_Children", "Customer_Tenure_Days", "Living_With"} <= set(df.columns)


def test_outliers_removed(raw):
    df = remove_outliers(engineer_features(raw))
    assert len(df) == 2236
    assert df["Age"].max() < 90 and df["Income"].max() < 600_000


@pytest.mark.parametrize("algo", ["Agglomerative", "KMeans"])
def test_model_fits_and_predicts(raw, algo):
    m = SegmentationModel(algorithm=algo, n_clusters=4).fit(raw)
    assert set(m.labels_) == {0, 1, 2, 3}
    assert 0.2 < m.silhouette() < 0.6
    sample = m.clean_.drop(columns=["Cluster"]).head(50)
    pred = m.predict(sample)
    assert len(pred) == 50 and set(pred) <= {0, 1, 2, 3}
    # nearest-centroid should agree with the fitted labels for most training points
    assert (pred == m.labels_[:50]).mean() > 0.8


def test_segment_names(raw):
    m = SegmentationModel().fit(raw)
    names = name_segments(m.clean_)
    assert len(names) == 4 and all("·" in n for n in names.values())
