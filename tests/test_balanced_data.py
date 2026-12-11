from __future__ import annotations

import json

import pandas as pd
import pytest
from test_correctness import source_rows

from chess_complexity.data import balanced
from chess_complexity.data.balanced import (
    BANDS,
    SELECTOR_COLUMN,
    _eligible,
    build_complete_game_balanced_source,
)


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


def test_missing_clock_is_preserved_across_chunk_boundary():
    source = pd.DataFrame({
        "GameNum": [1, 1, 1, 1, 1],
        "Player": ["w", "b", "w", "b", "w"],
        "Clock": ["0:01:00", "0:01:00", "?", "0:00:45", "0:00:15"],
    })
    clocks = {}
    first = _eligible(source.iloc[:4], clocks)
    last = _eligible(source.iloc[4:], clocks)
    assert [*first, *last] == _eligible(source, {}).tolist() == [False, False, True, True, False]


def test_builder_rejects_existing_manifest_before_reading_source(tmp_path):
    output, manifest = tmp_path / "balanced.csv", tmp_path / "balanced.json"
    manifest.write_text("existing report", encoding="utf-8")
    with pytest.raises(FileExistsError, match="balanced.json"):
        build_complete_game_balanced_source(tmp_path / "source.csv", tmp_path / "split.csv", output, manifest)
    assert manifest.read_text(encoding="utf-8") == "existing report"
    assert not output.exists()


def test_builder_preserves_output_created_during_staging(tmp_path, monkeypatch):
    source, outer = tmp_path / "source.csv", tmp_path / "outer.csv"
    pd.DataFrame(source_rows(4)).to_csv(source, index=False)
    pd.DataFrame({"game_id": [0], "preassigned_data_split": ["test"]}).to_csv(outer, index=False)
    output, manifest = tmp_path / "balanced.csv", tmp_path / "balanced.json"
    write_rows = balanced._write_balanced_rows

    def write_with_concurrent_output(*args):
        counts, rows = write_rows(*args)
        output.write_text("other output", encoding="utf-8")
        return counts, rows

    monkeypatch.setattr(balanced, "_write_balanced_rows", write_with_concurrent_output)
    with pytest.raises(FileExistsError):
        build_complete_game_balanced_source(source, outer, output, manifest, target_per_band=1)
    assert output.read_text(encoding="utf-8") == "other output"
    assert not manifest.exists()
