import numpy as np
import pandas as pd
import pytest

from chess_complexity.modeling.complexity32 import (
    PLAN, COUNTS, CLASSES, labels, feature_names, bootstrap, paired_ap,
)


def test_plan():
    sizes = dict(A=318, C1=3, C2=6, L=12, M=10, N=12, O=8, P=10, Q=8,
                 R=8, S=8, T=10, U=12, V=8, W=10, X=8, Y=8)
    groups = {k: [f"{k}_{i}" for i in range(v)] for k, v in sizes.items()}
    assert len(set(PLAN)) == 32
    assert tuple(len(feature_names(groups, code)) for code in PLAN) == COUNTS
    assert PLAN[15] == "ALMNOPQTUVWXY"
    assert PLAN[22] == "ALMNOPQTUVWXYRS"
    assert feature_names(groups, PLAN[-1]) == groups["C1"]+groups["C2"]
    assert PLAN[24:27] == ("ALMNOPQC1", "ALMNOPQC2", "ALMNOPQC1C2")


def test_labels():
    targets = pd.DataFrame(dict(GameID=["a"]*5, ply_number=range(5), preassigned_data_split="train",
                                cpl_recalculated=[0,.3,1,2,12], class_recalculated=CLASSES,
                                regression_cpl_capped=[0,.3,1,2,10]))
    split = pd.Series(dict(a="validation"))
    _, y, z = labels(targets, split)
    assert y.tolist() == list(range(5))
    np.testing.assert_allclose(np.expm1(z), targets.regression_cpl_capped)
    with pytest.raises(ValueError):
        labels(targets, pd.Series(dict(a="test")))
    with pytest.raises(ValueError):
        labels(pd.concat([targets, targets]), split)


def test_paired_game_bootstrap(tmp_path):
    pd.DataFrame({"GameID":["a","a","b","b"]}).to_csv(tmp_path/"validation_keys.csv", index=False)
    for model in ["E01","E08","E09","E16","E20","E23","E30","E31","M09","H08","H16"]:
        (tmp_path/model).mkdir()
        n = 2 if model.startswith("H") else 4
        np.savez(tmp_path/model/"validation.npz", probabilities=np.full((n, 5), .2),
                 cpl=np.zeros(n) if model != "E01" else np.ones(n))
    (tmp_path/"M09"/"validation.npz").rename(tmp_path/"reference_predictions.npz")
    bootstrap(tmp_path, np.arange(4), np.zeros(4), np.array([4,7,5,7]))
    stats = pd.read_csv(tmp_path/"paired_intervals.csv")
    assert len(stats) == 40
    assert (stats.query("baseline == 'E01' and metric == 'mae'").delta == -1).all()
    assert (stats.query("baseline == 'H08'").upper == 0).all()


def test_weighted_ties():
    from sklearn.metrics import average_precision_score
    y = np.array([0,1,1,0])
    score = np.array([.5,.5,.3,.2])
    weights = np.array([2,2,1,1])
    ap = paired_ap(y, score, np.array([0,0,1,1]), np.array([[2,1]]))
    assert ap[0] == pytest.approx(average_precision_score(y, score, sample_weight=weights))


def test_direct_comparisons():
    from chess_complexity.modeling.complexity32 import DIRECT, DIRECT_PAIRS
    sizes = dict(A=318, C1=3, C2=6, B=18, D=6, E=12, H=10, L=12, M=10, N=12, O=8, P=10,
                 Q=8, R=8, S=8, T=10, U=12, V=8, W=10, X=8, Y=8)
    groups = {k: [f"{k}_{i}" for i in range(v)] for k, v in sizes.items()}
    baseline = set(feature_names(groups, PLAN[30]))
    assert len(baseline) == 459
    assert list(DIRECT) == ["E33", "E34", "E35", "E36"]
    for code, extra in zip(DIRECT.values(), ("BD","E","BDE","H"), strict=True):
        assert set(feature_names(groups, code)) == baseline | set(feature_names(groups, extra))
    assert all(f"E31 {model}" in DIRECT_PAIRS for model in DIRECT)
