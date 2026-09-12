"""Compatible model loading, FEN scoring, and high-risk-position search."""

from chess_complexity.inference.scoring import predict_fen, search_checkpoint

__all__ = ["predict_fen", "search_checkpoint"]
