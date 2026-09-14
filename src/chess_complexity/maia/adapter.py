"""Direct CPU adapter to unmodified, pinned official Maia-3 code and weights."""

from __future__ import annotations

import importlib.util
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import chess

from chess_complexity.checkpoints import sha256_file
from chess_complexity.maia.features import Position


def upstream_pin() -> dict:
    return json.loads(Path(__file__).with_name("upstream.json").read_text(encoding="utf-8"))


def verify_dependency(pin: dict) -> None:
    if pin != upstream_pin():
        raise ValueError("Recorded Maia dependency differs from the supported pinned revision.")
    spec = importlib.util.find_spec("maia3")
    if spec is None or spec.origin is None:
        raise ValueError("Install the pinned maia extra before using Maia inference.")
    root = Path(spec.origin).parent
    for name, checksum in pin["code_files"].items():
        if not (root / name).is_file() or sha256_file(root / name) != checksum:
            raise ValueError(f"Maia source differs from recorded upstream revision: {name}")
    if {p.relative_to(root).as_posix() for p in root.rglob("*.py")} != set(pin["code_files"]):
        raise ValueError("Maia package contains unexpected source files.")


class MaiaAdapter:
    def __init__(self, weights: Path, *, threads: int = 8, pin: dict | None = None):
        self.pin = pin or upstream_pin()
        verify_dependency(self.pin)
        if not weights.is_file() or sha256_file(weights) != self.pin["model_sha256"]:
            raise ValueError("Missing or incorrect Maia 5M checkpoint; no fallback/download allowed.")
        import torch
        from maia3.model_registry import resolve_model_spec
        from maia3.models import MAIA3Model
        from maia3.utils import get_all_possible_moves

        if threads < 1:
            raise ValueError("CPU thread count must be positive.")
        torch.set_num_threads(threads)
        self.cfg = SimpleNamespace(**resolve_model_spec("5m").config)
        self.model = MAIA3Model(self.cfg).cpu()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = state.get("model_state_dict", state)
        # This key migration is also performed by the official UCI loader.
        state = {key.replace("smolgen", "gab"): value for key, value in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        self.moves = get_all_possible_moves()
        self.move_index = {move: i for i, move in enumerate(self.moves)}
        self.provenance = {"upstream": self.pin, "weights_path": str(weights.resolve()),
                           "torch_version": version("torch"), "maia_version": version("maia3"),
                           "device": "cpu", "threads": threads,
                           "parameter_count": sum(p.numel() for p in self.model.parameters()),
                           "architecture": vars(self.cfg)}

    def predict(self, positions: list[Position]) -> list[dict[str, float]]:
        import torch
        from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
        from maia3.utils import mirror_move

        tokens, masks, boards = [], [], []
        for position in positions:
            board = chess.Board(position.fen)
            boards.append(board)
            history = [tokenize_board(chess.Board(fen))
                       for fen in (*position.preceding_fens, position.fen)]
            tokens.append(get_historical_tokens(history, self.cfg, 0., 0., 0., 0.))
            mask = get_legal_moves_mask(board, self.move_index)
            if int(mask.sum()) != board.legal_moves.count() or not mask.any():
                raise ValueError("Upstream vocabulary does not cover this legal move set.")
            masks.append(mask)
        if not tokens:
            return []
        with torch.inference_mode():
            logits, _, _ = self.model(torch.stack(tokens),
                torch.tensor([p.mover_rating for p in positions], dtype=torch.float32),
                torch.tensor([p.opponent_rating for p in positions], dtype=torch.float32))
            probability = logits.float().masked_fill(~torch.stack(masks), -torch.inf).softmax(-1)
        result = []
        for board, row in zip(boards, probability, strict=True):
            policy = {}
            for move in sorted(board.legal_moves, key=lambda m: m.uci()):
                uci = move.uci()
                key = uci if board.turn else mirror_move(uci)
                policy[uci] = float(row[self.move_index[key]])
            result.append(policy)
        return result
