from __future__ import annotations

import json

import pandas as pd

from chess_complexity.data.balanced import BANDS, SELECTOR_COLUMN, build_complete_game_balanced_source
from test_correctness import source_rows


def test_complete_game_builder_marks_balanced_rows_and_keeps_holdouts(tmp_path):
    source = tmp_path / "source.csv"
    pd.DataFrame(source_rows(4)).to_csv(source, index=False)
    outer = tmp_path / "outer.csv"
    pd.DataFrame({
        "game_id": [0], "preassigned_data_split": ["test"],
    }).to_csv(outer, index=False)
    output, manifest = tmp_path / "balanced.csv", tmp_path / "balanced.json"

    report = build_complete_game_balanced_source(source, outer, output, manifest, target_per_band=1, chunk_rows=7)

    built = pd.read_csv(output)
    assert 0 in set(built.GameNum)
    assert set(built.columns) >= {SELECTOR_COLUMN, "FEN", "Clock"}
    assert set(built.groupby("GameNum").size()) == {26}
    assert all(report["selected_model_rows_by_band"][name] >= 1 for name in BANDS)
    assert json.loads(manifest.read_text()) == report
