"""Build selected rows from chronological context without discarding boundary history."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from chess_complexity.checkpoints import sha256_file
from chess_complexity.data.balanced import BANDS, _band_indices
from chess_complexity.features.parsers import parse_clock_seconds


def selected_chunks(source, chunk_rows=200_000):
    last_fen, last_clock, last_ply = {}, {}, {}
    for chunk in pd.read_csv(source, chunksize=chunk_rows):
        chunk = chunk.reset_index(drop=True)
        if not chunk.Player.isin(['w', 'b']).all():
            raise ValueError('Invalid player')
        ply = chunk.MoveNumber * 2 + chunk.Player.map({'w': 0, 'b': 1})
        for game, indices in chunk.groupby('GameNum', sort=False).groups.items():
            values = ply.loc[indices].to_numpy()
            if (np.diff(values) != 1).any() or (game in last_ply and values[0] != last_ply[game] + 1):
                raise ValueError(f'Nonconsecutive source history in game {game}')
            last_ply[game] = values[-1]
        chunk['PreFEN'] = chunk.groupby('GameNum', sort=False).FEN.shift()
        first = ~chunk.GameNum.duplicated()
        chunk.loc[first, 'PreFEN'] = [last_fen.get(g) for g in chunk.loc[first, 'GameNum']]
        last_fen.update(chunk.drop_duplicates('GameNum', keep='last').set_index('GameNum').FEN.to_dict())
        post = chunk.Clock.map(parse_clock_seconds)
        previous = post.groupby([chunk.GameNum, chunk.Player], sort=False).shift()
        first = ~chunk[['GameNum', 'Player']].duplicated()
        previous.loc[first] = [last_clock.get((g, p), np.nan)
                              for g, p in chunk.loc[first, ['GameNum', 'Player']].itertuples(index=False, name=None)]
        last = ~chunk[['GameNum', 'Player']].duplicated(keep='last')
        for i in chunk.index[last]:
            last_clock[(chunk.at[i, 'GameNum'], chunk.at[i, 'Player'])] = post.at[i]
        chunk['PreMoveClockSeconds'] = previous
        selected = chunk.loc[chunk.BalancedTrainingRow.eq(1)].copy()
        if selected.PreFEN.isna().any() or not selected.PreMoveClockSeconds.ge(30).all():
            raise ValueError('Selected row lacks preceding FEN or eligible clock')
        yield selected


def build(source: Path, split: Path, output: Path, expected_per_band=200_000, chunk_rows=200_000):
    if output.exists():
        raise FileExistsError(output)
    assignments = pd.read_csv(split)
    if assignments.game_id.duplicated().any():
        raise ValueError('Duplicate assigned game')
    mapping = assignments.set_index('game_id').preassigned_data_split
    counts = {s: Counter() for s in ('train', 'calibration', 'test')}
    games, rows = set(), 0
    partial = output.with_suffix('.partial.csv')
    if partial.exists():
        raise FileExistsError(partial)
    source_hash = sha256_file(source)
    for i, frame in enumerate(selected_chunks(source, chunk_rows)):
        partition = frame.GameNum.map(mapping)
        if partition.isna().any():
            raise ValueError('Unassigned selected game')
        bands = _band_indices(frame.CPL)
        if (bands < 0).any():
            raise ValueError('Invalid selected target')
        for s in counts:
            counts[s].update(BANDS[b] for b in bands[partition.eq(s)])
        games.update(frame.GameNum.astype(int))
        rows += len(frame)
        frame.to_csv(partial, mode='w' if i == 0 else 'a', header=i == 0, index=False)
        if i % 10 == 0:
            print(f'{rows:,} model rows reconstructed', flush=True)
    if counts['train'] != Counter(dict.fromkeys(BANDS, expected_per_band)):
        raise ValueError(f'Training balance differs: {counts["train"]}')
    if sha256_file(source) != source_hash:
        raise ValueError('Context source changed during conversion')
    partial.replace(output)
    retained = assignments.loc[assignments.game_id.isin(games)]
    retained.to_csv(output.with_suffix('.splits.csv'), index=False)
    report = {'source': str(source.resolve()), 'source_sha256': source_hash,
              'output': str(output.resolve()), 'output_sha256': sha256_file(output),
              'split_sha256': sha256_file(split), 'rows': rows, 'games': len(games),
              'assigned_games': assignments.preassigned_data_split.value_counts().to_dict(),
              'retained_games': retained.preassigned_data_split.value_counts().to_dict(),
              'zero_eligible_games': assignments.loc[~assignments.game_id.isin(games)].to_dict('records'),
              'counts': {s: dict(c) for s, c in counts.items()}}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.split, args.output)
