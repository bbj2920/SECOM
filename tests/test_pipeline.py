import numpy as np
import pytest

import config
from pipeline import evaluate, ingest, models
from pipeline.clean import ColumnFilter
from pipeline.stats import rank_features, western_electric


def feats(df):
    return ingest.feature_columns(df)


def test_filter_rules(toy):
    f = ColumnFilter(max_missing_frac=0.5).fit(toy[feats(toy)])
    assert f.reasons_ == {"f001": "constant", "f002": "high_missing", "f003": "duplicate"}
    # same values in a different order are NOT duplicates
    assert "f005" in f.keep_


def test_filter_learns_on_train_only(toy):
    train, test = evaluate.time_split(toy, 0.3)
    test = test.copy()
    test["f004"] = 1.0   # constant only in the test period
    f = ColumnFilter().fit(train[feats(toy)])
    assert "f004" in f.keep_
    assert list(f.transform(test[feats(toy)]).columns) == f.keep_


def test_time_split_is_ordered(toy):
    train, test = evaluate.time_split(toy, 0.3)
    assert train["timestamp"].max() < test["timestamp"].min()
    assert len(test) == 60
    with pytest.raises(ValueError):
        evaluate.time_split(toy.iloc[::-1], 0.3)


def test_metrics_ber():
    m = evaluate.metrics([0, 0, 0, 1], [0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1])
    assert m["recall_fail"] == 1.0
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["ber"] == pytest.approx(1 / 6)


def test_ranking_finds_informative_signal(toy):
    r = rank_features(toy[["f000", "f004"]], toy["fail"])
    assert r.iloc[0]["feature"] == "f004"
    assert r.iloc[0]["q_value"] < 0.05


def test_western_electric_rules():
    x = np.zeros(20)
    x[3] = 3.5                    # rule 1
    x[10:18] = 0.5                # rule 4 on the 8th point
    rules = western_electric(x, 0.0, 1.0)
    assert rules[3] == 1
    assert rules[17] == 4
    assert rules[16] == 0


@pytest.mark.parametrize("key", list(config.MODELS))
def test_every_model_trains(toy, key, monkeypatch):
    monkeypatch.setitem(config.MODELS["pca_lda"], "n_components", 2)  # toy has only 3 clean signals
    train, test = evaluate.time_split(toy, 0.3)
    est = models.build(key, train["fail"]).fit(train[feats(toy)], train["fail"])
    s = models.scores(est, key, test[feats(toy)])
    assert len(s) == len(test) and np.isfinite(s).all()
    imp = models.importance(est, key, test[feats(toy)])
    if key != "dummy":
        assert set(imp["feature"]) <= set(feats(toy))
        assert "f001" not in set(imp["feature"])   # dropped by cleaning inside the pipeline


def test_mspc_limit_labels_sit_at_the_limit_on_log_axes():
    # Plotly reads annotation y on a log axis as log10(value); a raw value stretched the
    # axis to ~1e100.
    import pandas as pd
    from pipeline import plots
    sc = pd.DataFrame({"timestamp": pd.date_range("2008-07-19", periods=4), "wafer_id": list("abcd"),
                       "fail": [0, 1, 0, 0], "t2": [5.0, 90.0, 20.0, 8.0], "q": [50.0, 300.0, 80.0, 60.0]})
    info = {"t2_limit": 101.0, "q_limit": 177.0, "alpha": 0.01, "n_components": 3,
            "explained_variance": 0.7}
    fig = plots.mspc_chart(sc, info, sc["timestamp"].iloc[2])
    ys = sorted(a.y for a in fig.layout.annotations if a.text == "99% limit")
    assert ys == pytest.approx([np.log10(101.0), np.log10(177.0)])
