import numpy as np
import pandas as pd
import pytest

from chess_complexity.modeling.stepwise import CLASSES, PLAN, labels, partition


def test_corrected_labels_only():
    frame = pd.DataFrame(dict(GameID=["g"]*6, ply_number=range(6),
                              preassigned_data_split="train", cpl_original=99,
                              cpl_recalculated=[0, .3, 1, 2, 5, 15],
                              class_recalculated=CLASSES+[CLASSES[-1]],
                              regression_cpl_capped=[0, .3, 1, 2, 5, 10]))
    split = pd.Series({"g": "validation"})
    _, y, z = labels(frame, split)
    assert y.tolist() == [0, 1, 2, 3, 4, 4]
    np.testing.assert_allclose(np.expm1(z), frame.regression_cpl_capped)
    with pytest.raises(ValueError, match="Split drift"):
        labels(frame, pd.Series({"g": "test"}))
    with pytest.raises(ValueError, match="keys"):
        labels(pd.concat([frame, frame]), split)
    with pytest.raises(ValueError, match="disagree"):
        labels(frame.assign(class_recalculated="accurate"), split)


def test_fixed_roster(tmp_path):
    p = tmp_path/"games.csv"
    with p.open("w") as stream:
        for i in range(-1, 30000):
            game = "GameID" if i < 0 else str(i)
            split = "preassigned_data_split" if i < 0 else ("test" if i >= 25000 else "train")
            stream.write(","+game+","*15+split+",x\n")
    roster = partition(p, 43)
    assert roster.equals(partition(p, 43))
    assert roster.index.is_unique
    assert roster.value_counts().to_dict() == dict(train=20000, validation=2500,
                                                   calibration=2500, test=5000)
    assert set(roster[roster == "test"].index) == set(map(str, range(25000, 30000)))


def test_plan():
    sizes = dict(A=318, B=18, C=9, D=6, E=12, F=6, H=10, I=5, J=6)
    assert [sum(sizes[k] for k in code) for code in PLAN] == [
        318, 327, 345, 351, 363, 373, 378, 384, 390, 5, 15, 33, 72]
