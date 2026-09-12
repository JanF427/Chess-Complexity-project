## FEN-derived positional feature builders.
## =========================================
## Computes per-ply features from a board position (the pre-move FEN), from the side-to-move perspective.
## Features are split into "own_*" (the player to move) and "opp_*" (the opponent).
## Individual feature groups are toggled via the `config` dict passed to `extract_fen_features` — see FEN_FEATURES in train_move_quality_model.py.

from functools import wraps

import chess
import numpy as np

## Internal constants used by the feature builders below.

CENTER_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)
KING_SAFETY_RADIUS = 2
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}
KING_TACTIC_VALUE = 10
NO_PASSED_PAWN_DISTANCE = 8
STARTING_NON_PAWN_MATERIAL = 62
BISHOP_DIRECTIONS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
ROOK_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
QUEEN_DIRECTIONS = BISHOP_DIRECTIONS + ROOK_DIRECTIONS


def _fen_group_enabled(config: dict, *names: str) -> bool:
    return any(config.get(name, False) for name in names)


def _board_for_turn(board: chess.Board, color: chess.Color) -> chess.Board:
    if board.turn != color and board.is_check():
        raise ValueError("Opponent move features are unavailable while the mover is in check.")
    move_board = board if board.turn == color else board.copy(stack=False)
    if move_board is not board:
        move_board.turn = color
        move_board.ep_square = None
    return move_board


def _requires_turn(function):
    """Mark hypothetical opponent move summaries unavailable during check.

    An empty board supplies only the function's no-moves output schema; its
    numeric values are never used as measurements of the actual position.
    """
    @wraps(function)
    def wrapped(board, color):
        if board.turn != color and board.is_check():
            shape = function(chess.Board(None), color)
            return dict.fromkeys(shape, np.nan) if isinstance(shape, dict) else np.nan
        return function(board, color)
    return wrapped


@_requires_turn
def _legal_move_profile(board: chess.Board, color: chess.Color) -> dict:
    move_board = _board_for_turn(board, color)
    moves = list(move_board.legal_moves)
    pawn_moves = 0
    piece_moves = 0
    queen_moves = 0
    captures = 0

    for move in moves:
        piece = move_board.piece_at(move.from_square)
        if piece is None:
            continue
        if piece.piece_type == chess.PAWN:
            pawn_moves += 1
        else:
            piece_moves += 1
        if piece.piece_type == chess.QUEEN:
            queen_moves += 1
        if move_board.is_capture(move):
            captures += 1

    return {
        "legal_moves": len(moves),
        "pawn_moves": pawn_moves,
        "piece_moves": piece_moves,
        "queen_moves": queen_moves,
        "captures": captures,
    }


def _center_pawn_count(board: chess.Board, color: chess.Color) -> int:
    count = 0
    for square in CENTER_SQUARES:
        piece = board.piece_at(square)
        if piece and piece.color == color and piece.piece_type == chess.PAWN:
            count += 1
    return count


def _material_value(board: chess.Board, color: chess.Color, include_pawns: bool = True) -> int:
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        if include_pawns or piece_type != chess.PAWN:
            total += value * len(board.pieces(piece_type, color))
    return total


def _castled_side_flags(board: chess.Board, color: chess.Color) -> tuple:
    king_square = board.king(color)
    if king_square is None:
        return 0, 0
    back_rank = 0 if color == chess.WHITE else 7
    return (
        int(king_square == chess.square(6, back_rank)),
        int(king_square == chess.square(2, back_rank)),
    )


def _attacked_undefended_profile(board: chess.Board, attacker: chess.Color) -> dict:
    defender = not attacker
    count = 0
    value = 0

    for square, piece in board.piece_map().items():
        if piece.color != defender or piece.piece_type == chess.KING:
            continue
        is_attacked = board.is_attacked_by(attacker, square)
        is_defended = bool(board.attackers(defender, square))
        if is_attacked and not is_defended:
            count += 1
            value += PIECE_VALUES.get(piece.piece_type, 0)

    return {
        "pieces": count,
        "value": value,
    }


def _attacked_piece_profile(board: chess.Board, color: chess.Color) -> dict:
    enemy = not color
    attacked_pieces = 0
    attacked_value = 0
    highest_value = 0
    queen_attacked = 0
    rook_attacked = 0
    major_piece_attacked = 0
    attacked_by_lower_value_pieces = 0
    attacked_by_lower_value = 0

    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue

        attackers = board.attackers(enemy, square)
        if not attackers:
            continue

        piece_value = PIECE_VALUES.get(piece.piece_type, 0)
        attacked_pieces += 1
        attacked_value += piece_value
        highest_value = max(highest_value, piece_value)
        queen_attacked += int(piece.piece_type == chess.QUEEN)
        rook_attacked += int(piece.piece_type == chess.ROOK)
        major_piece_attacked += int(piece.piece_type in (chess.ROOK, chess.QUEEN))

        lower_value_attack = False
        for attacker_square in attackers:
            attacker = board.piece_at(attacker_square)
            if attacker is None or attacker.piece_type == chess.KING:
                continue
            attacker_value = PIECE_VALUES.get(attacker.piece_type, 0)
            if attacker_value < piece_value:
                lower_value_attack = True
                break

        if lower_value_attack:
            attacked_by_lower_value_pieces += 1
            attacked_by_lower_value += piece_value

    return {
        "attacked_pieces": attacked_pieces,
        "attacked_value": attacked_value,
        "highest_attacked_value": highest_value,
        "queen_attacked": queen_attacked,
        "rook_attacked": rook_attacked,
        "major_piece_attacked": major_piece_attacked,
        "attacked_by_lower_value_pieces": attacked_by_lower_value_pieces,
        "attacked_by_lower_value": attacked_by_lower_value,
    }


def _queen_attack_profile(board: chess.Board, color: chess.Color) -> dict:
    attacked_squares = set()
    attacked_piece_squares = set()
    attacked_piece_value = 0

    for queen_square in board.pieces(chess.QUEEN, color):
        for attacked_square in board.attacks(queen_square):
            attacked_squares.add(attacked_square)
            piece = board.piece_at(attacked_square)
            if piece and piece.color != color and piece.piece_type != chess.KING:
                attacked_piece_squares.add(attacked_square)

    for square in attacked_piece_squares:
        piece = board.piece_at(square)
        attacked_piece_value += PIECE_VALUES.get(piece.piece_type, 0)

    return {
        "squares": len(attacked_squares),
        "pieces": len(attacked_piece_squares),
        "value": attacked_piece_value,
    }


def _is_pawn_break(move_board: chess.Board, move: chess.Move, color: chess.Color) -> bool:
    piece = move_board.piece_at(move.from_square)
    if piece is None or piece.color != color or piece.piece_type != chess.PAWN:
        return False

    if move_board.is_capture(move):
        return True

    after = move_board.copy(stack=False)
    after.push(move)
    moved_pawn_square = move.to_square
    enemy = not color

    for target_square in after.attacks(moved_pawn_square):
        target = after.piece_at(target_square)
        if target and target.color == enemy and target.piece_type == chess.PAWN:
            return True

    enemy_pawn_attackers = after.attackers(enemy, moved_pawn_square) & after.pieces(
        chess.PAWN, enemy
    )
    return bool(enemy_pawn_attackers)


@_requires_turn
def _pawn_break_count(board: chess.Board, color: chess.Color) -> int:
    move_board = _board_for_turn(board, color)
    count = 0
    for move in move_board.legal_moves:
        if _is_pawn_break(move_board, move, color):
            count += 1
    return count


def _king_zone_squares(king_square: chess.Square, radius: int):
    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)

    for file_delta in range(-radius, radius + 1):
        for rank_delta in range(-radius, radius + 1):
            if file_delta == 0 and rank_delta == 0:
                continue
            file_index = king_file + file_delta
            rank_index = king_rank + rank_delta
            if 0 <= file_index <= 7 and 0 <= rank_index <= 7:
                yield chess.square(file_index, rank_index)


def _king_zone_profile(board: chess.Board, king_color: chess.Color, radius: int) -> dict:
    king_square = board.king(king_color)
    if king_square is None:
        return {
            "friendly_pawns": np.nan,
            "friendly_pieces": np.nan,
            "enemy_pawns": np.nan,
            "enemy_pieces": np.nan,
            "enemy_attacks": np.nan,
        }

    enemy = not king_color
    friendly_pawns = 0
    friendly_pieces = 0
    enemy_pawns = 0
    enemy_pieces = 0
    enemy_attacks = 0

    for square in _king_zone_squares(king_square, radius):
        piece = board.piece_at(square)
        if piece:
            if piece.color == king_color and piece.piece_type == chess.PAWN:
                friendly_pawns += 1
            elif piece.color == king_color and piece.piece_type != chess.KING:
                friendly_pieces += 1
            elif piece.color == enemy and piece.piece_type == chess.PAWN:
                enemy_pawns += 1
            elif piece.color == enemy and piece.piece_type != chess.KING:
                enemy_pieces += 1
        if board.is_attacked_by(enemy, square):
            enemy_attacks += 1

    return {
        "friendly_pawns": friendly_pawns,
        "friendly_pieces": friendly_pieces,
        "enemy_pawns": enemy_pawns,
        "enemy_pieces": enemy_pieces,
        "enemy_attacks": enemy_attacks,
    }


def _color_in_check(board: chess.Board, color: chess.Color) -> int:
    king_square = board.king(color)
    if king_square is None:
        return 0
    return int(board.is_attacked_by(not color, king_square))


def _king_escape_profile(board: chess.Board, color: chess.Color) -> dict:
    king_square = board.king(color)
    if king_square is None:
        return {
            "legal_moves": np.nan,
            "legal_captures": np.nan,
            "safe_escape_squares": np.nan,
            "own_occupied_escape_squares": np.nan,
            "attacked_escape_squares": np.nan,
            "no_escape": np.nan,
            "only_escape": np.nan,
        }

    enemy = not color
    unavailable = board.turn != color and board.is_check()
    move_board = None if unavailable else _board_for_turn(board, color)
    legal_king_moves = 0
    legal_king_captures = 0

    for move in (() if move_board is None else move_board.legal_moves):
        if move.from_square != king_square:
            continue
        file_delta = abs(chess.square_file(move.to_square) - chess.square_file(move.from_square))
        rank_delta = abs(chess.square_rank(move.to_square) - chess.square_rank(move.from_square))
        if max(file_delta, rank_delta) != 1:
            continue
        legal_king_moves += 1
        if move_board.is_capture(move):
            legal_king_captures += 1

    own_occupied = 0
    attacked_escape_squares = 0
    for square in _king_zone_squares(king_square, radius=1):
        piece = board.piece_at(square)
        if piece is not None and piece.color == color:
            own_occupied += 1
            continue
        if board.is_attacked_by(enemy, square):
            attacked_escape_squares += 1

    return {
        "legal_moves": np.nan if unavailable else legal_king_moves,
        "legal_captures": np.nan if unavailable else legal_king_captures,
        "safe_escape_squares": np.nan if unavailable else legal_king_moves,
        "own_occupied_escape_squares": own_occupied,
        "attacked_escape_squares": attacked_escape_squares,
        "no_escape": np.nan if unavailable else float(legal_king_moves == 0),
        "only_escape": np.nan if unavailable else float(legal_king_moves == 1),
    }


def _capture_value(move_board: chess.Board, move: chess.Move) -> int:
    if not move_board.is_capture(move):
        return 0
    if move_board.is_en_passant(move):
        return PIECE_VALUES[chess.PAWN]
    captured = move_board.piece_at(move.to_square)
    if captured is None or captured.piece_type == chess.KING:
        return 0
    return PIECE_VALUES.get(captured.piece_type, 0)


def _pinned_piece_profile(board: chess.Board, color: chess.Color) -> dict:
    count = 0
    value = 0
    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        if board.is_pinned(color, square):
            count += 1
            value += PIECE_VALUES.get(piece.piece_type, 0)
    return {"pieces": count, "value": value}


def _hanging_king_adjacent_profile(board: chess.Board, color: chess.Color) -> dict:
    king_square = board.king(color)
    if king_square is None:
        return {"pieces": np.nan, "value": np.nan}

    enemy = not color
    count = 0
    value = 0
    for square in _king_zone_squares(king_square, radius=1):
        piece = board.piece_at(square)
        if piece is None or piece.color != color or piece.piece_type == chess.KING:
            continue
        attacked = board.is_attacked_by(enemy, square)
        defended = bool(board.attackers(color, square))
        if attacked and not defended:
            count += 1
            value += PIECE_VALUES.get(piece.piece_type, 0)
    return {"pieces": count, "value": value}


def _fork_target_values(
    after: chess.Board, attack_square: chess.Square, color: chess.Color
) -> list[int]:
    piece = after.piece_at(attack_square)
    if piece is None or piece.color != color or piece.piece_type == chess.KING:
        return []

    enemy = not color
    attacks = after.attacks(attack_square)
    values = []
    enemy_king = after.king(enemy)
    if enemy_king is not None and enemy_king in attacks:
        values.append(KING_TACTIC_VALUE)

    for target_square in attacks:
        target = after.piece_at(target_square)
        if target is None or target.color != enemy or target.piece_type == chess.KING:
            continue
        value = PIECE_VALUES.get(target.piece_type, 0)
        if value >= PIECE_VALUES[chess.KNIGHT]:
            values.append(value)
    return values


def _move_creates_fork(
    after: chess.Board, move: chess.Move, color: chess.Color
) -> tuple[bool, int]:
    values = _fork_target_values(after, move.to_square, color)
    if len(values) < 2:
        return False, 0
    if max(values) < PIECE_VALUES[chess.ROOK] and KING_TACTIC_VALUE not in values:
        return False, 0
    return True, int(sum(sorted(values, reverse=True)[:2]))


def _slider_directions(piece_type: chess.PieceType):
    if piece_type == chess.BISHOP:
        return BISHOP_DIRECTIONS
    if piece_type == chess.ROOK:
        return ROOK_DIRECTIONS
    if piece_type == chess.QUEEN:
        return QUEEN_DIRECTIONS
    return ()


def _ray_squares(square: chess.Square, direction):
    file_index = chess.square_file(square) + direction[0]
    rank_index = chess.square_rank(square) + direction[1]
    while 0 <= file_index <= 7 and 0 <= rank_index <= 7:
        yield chess.square(file_index, rank_index)
        file_index += direction[0]
        rank_index += direction[1]


def _piece_slides_along(piece_type: chess.PieceType, direction) -> bool:
    if piece_type == chess.QUEEN:
        return True
    if piece_type == chess.ROOK:
        return direction in ROOK_DIRECTIONS
    if piece_type == chess.BISHOP:
        return direction in BISHOP_DIRECTIONS
    return False


def _file_pawn_count(board: chess.Board, file_index: int, color: chess.Color) -> int:
    return sum(
        1 for square in board.pieces(chess.PAWN, color) if chess.square_file(square) == file_index
    )


def _open_file_pressure_profile(board: chess.Board, color: chess.Color) -> dict:
    enemy = not color
    rooks_on_open_files = 0
    rooks_on_semi_open_files = 0
    queens_on_open_files = 0
    queens_on_semi_open_files = 0

    for piece_type in (chess.ROOK, chess.QUEEN):
        for square in board.pieces(piece_type, color):
            file_index = chess.square_file(square)
            own_pawns = _file_pawn_count(board, file_index, color)
            enemy_pawns = _file_pawn_count(board, file_index, enemy)
            is_open = own_pawns == 0 and enemy_pawns == 0
            is_semi_open = own_pawns == 0 and enemy_pawns > 0
            if piece_type == chess.ROOK:
                rooks_on_open_files += int(is_open)
                rooks_on_semi_open_files += int(is_semi_open)
            else:
                queens_on_open_files += int(is_open)
                queens_on_semi_open_files += int(is_semi_open)

    enemy_king = board.king(enemy)
    direct_line_pressure = 0
    direct_line_pressure_value = 0
    battery_to_king = 0
    pinned_to_king_pieces = 0
    pinned_to_king_value = 0

    if enemy_king is not None:
        for direction in QUEEN_DIRECTIONS:
            occupied = []
            for square in _ray_squares(enemy_king, direction):
                piece = board.piece_at(square)
                if piece is not None:
                    occupied.append((square, piece))
                    if len(occupied) >= 2:
                        break

            if not occupied:
                continue

            _first_square, first_piece = occupied[0]
            if first_piece.color == color and _piece_slides_along(
                first_piece.piece_type, direction
            ):
                direct_line_pressure += 1
                direct_line_pressure_value += PIECE_VALUES.get(first_piece.piece_type, 0)
                if len(occupied) >= 2:
                    _second_square, second_piece = occupied[1]
                    if second_piece.color == color and _piece_slides_along(
                        second_piece.piece_type, direction
                    ):
                        battery_to_king += 1
                continue

            if (
                first_piece.color == enemy
                and first_piece.piece_type != chess.KING
                and len(occupied) >= 2
            ):
                _second_square, second_piece = occupied[1]
                if second_piece.color == color and _piece_slides_along(
                    second_piece.piece_type, direction
                ):
                    pinned_to_king_pieces += 1
                    pinned_to_king_value += PIECE_VALUES.get(first_piece.piece_type, 0)

    return {
        "rooks_on_open_files": rooks_on_open_files,
        "rooks_on_semi_open_files": rooks_on_semi_open_files,
        "queens_on_open_files": queens_on_open_files,
        "queens_on_semi_open_files": queens_on_semi_open_files,
        "heavy_pieces_on_open_files": rooks_on_open_files + queens_on_open_files,
        "heavy_pieces_on_semi_open_files": rooks_on_semi_open_files + queens_on_semi_open_files,
        "direct_line_pressure_to_king": direct_line_pressure,
        "direct_line_pressure_value": direct_line_pressure_value,
        "battery_to_king": battery_to_king,
        "pinned_to_king_pieces": pinned_to_king_pieces,
        "pinned_to_king_value": pinned_to_king_value,
    }


def _move_creates_skewer(
    after: chess.Board, move: chess.Move, color: chess.Color
) -> tuple[bool, int]:
    piece = after.piece_at(move.to_square)
    if piece is None or piece.color != color:
        return False, 0

    best_value = 0
    for direction in _slider_directions(piece.piece_type):
        first_enemy = None
        for square in _ray_squares(move.to_square, direction):
            target = after.piece_at(square)
            if target is None:
                continue
            if target.color == color:
                break
            if first_enemy is None:
                first_enemy = target
                continue

            front_value = (
                KING_TACTIC_VALUE
                if first_enemy.piece_type == chess.KING
                else PIECE_VALUES.get(first_enemy.piece_type, 0)
            )
            behind_value = (
                0 if target.piece_type == chess.KING else PIECE_VALUES.get(target.piece_type, 0)
            )
            if front_value >= PIECE_VALUES[chess.ROOK] and behind_value > 0:
                best_value = max(best_value, front_value + behind_value)
            break
    return best_value > 0, best_value


def _move_creates_discovered_attack(
    before: chess.Board, after: chess.Board, move: chess.Move, color: chess.Color
) -> tuple[bool, int]:
    enemy = not color
    enemy_king = after.king(enemy)
    attacked_targets = {}

    for piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        for slider_square in after.pieces(piece_type, color):
            if slider_square == move.to_square:
                continue
            before_piece = before.piece_at(slider_square)
            if (
                before_piece is None
                or before_piece.color != color
                or before_piece.piece_type != piece_type
            ):
                continue

            before_attacks = before.attacks(slider_square)
            for target_square in after.attacks(slider_square):
                if target_square in before_attacks:
                    continue
                if enemy_king is not None and target_square == enemy_king:
                    attacked_targets[target_square] = KING_TACTIC_VALUE
                    continue
                target = after.piece_at(target_square)
                if target is not None and target.color == enemy and target.piece_type != chess.KING:
                    value = PIECE_VALUES.get(target.piece_type, 0)
                    if value >= PIECE_VALUES[chess.KNIGHT]:
                        attacked_targets[target_square] = max(
                            attacked_targets.get(target_square, 0),
                            value,
                        )

    if not attacked_targets:
        return False, 0
    return True, int(sum(attacked_targets.values()))


@_requires_turn
def _tactical_move_profile(board: chess.Board, color: chess.Color) -> dict:
    move_board = _board_for_turn(board, color)
    checking_moves = 0
    capture_moves = 0
    capture_value = 0
    max_capture_value = 0
    fork_moves = 0
    max_fork_value = 0
    skewer_moves = 0
    max_skewer_value = 0
    discovered_attack_moves = 0
    max_discovered_attack_value = 0

    for move in move_board.legal_moves:
        if move_board.gives_check(move):
            checking_moves += 1

        victim_value = _capture_value(move_board, move)
        if victim_value:
            capture_moves += 1
            capture_value += victim_value
            max_capture_value = max(max_capture_value, victim_value)

        after = move_board.copy(stack=False)
        after.push(move)

        is_fork, fork_value = _move_creates_fork(after, move, color)
        if is_fork:
            fork_moves += 1
            max_fork_value = max(max_fork_value, fork_value)

        is_skewer, skewer_value = _move_creates_skewer(after, move, color)
        if is_skewer:
            skewer_moves += 1
            max_skewer_value = max(max_skewer_value, skewer_value)

        is_discovered, discovered_value = _move_creates_discovered_attack(
            move_board, after, move, color
        )
        if is_discovered:
            discovered_attack_moves += 1
            max_discovered_attack_value = max(
                max_discovered_attack_value,
                discovered_value,
            )

    return {
        "in_check": _color_in_check(board, color),
        "checking_moves": checking_moves,
        "capture_moves": capture_moves,
        "capture_value": capture_value,
        "max_capture_value": max_capture_value,
        "fork_moves": fork_moves,
        "max_fork_value": max_fork_value,
        "skewer_moves": skewer_moves,
        "max_skewer_value": max_skewer_value,
        "discovered_attack_moves": discovered_attack_moves,
        "max_discovered_attack_value": max_discovered_attack_value,
    }


def _has_hanging_piece_type(
    board: chess.Board, color: chess.Color, piece_type: chess.PieceType
) -> bool:
    enemy = not color
    for square in board.pieces(piece_type, color):
        if board.is_attacked_by(enemy, square) and not board.attackers(color, square):
            return True
    return False


def _reply_threat_profile(board: chess.Board, color: chess.Color) -> dict:
    move_board = _board_for_turn(board, color)
    checking_moves = 0
    max_capture_value = 0
    high_capture_moves = 0
    fork_moves = 0
    max_fork_value = 0

    for move in move_board.legal_moves:
        if move_board.gives_check(move):
            checking_moves += 1

        capture_value = _capture_value(move_board, move)
        max_capture_value = max(max_capture_value, capture_value)
        if capture_value >= PIECE_VALUES[chess.ROOK]:
            high_capture_moves += 1

        after = move_board.copy(stack=False)
        after.push(move)
        is_fork, fork_value = _move_creates_fork(after, move, color)
        if is_fork:
            fork_moves += 1
            max_fork_value = max(max_fork_value, fork_value)

    return {
        "checking_moves": checking_moves,
        "max_capture_value": max_capture_value,
        "high_capture_moves": high_capture_moves,
        "fork_moves": fork_moves,
        "max_fork_value": max_fork_value,
    }


@_requires_turn
def _move_safety_profile(board: chess.Board, color: chess.Color) -> dict:
    move_board = _board_for_turn(board, color)
    moves = list(move_board.legal_moves)
    if not moves:
        return {
            "safe_moves": 0,
            "unsafe_moves": 0,
            "unsafe_move_ratio": np.nan,
            "moves_leaving_hanging_piece": 0,
            "moves_leaving_hanging_queen": 0,
            "moves_leaving_hanging_rook": 0,
            "moves_allowing_check": 0,
            "moves_allowing_high_capture": 0,
            "moves_allowing_fork": 0,
            "avg_resulting_hanging_value": np.nan,
            "max_resulting_hanging_value": np.nan,
            "min_resulting_hanging_value": np.nan,
        }

    enemy = not color
    safe_moves = 0
    moves_leaving_hanging_piece = 0
    moves_leaving_hanging_queen = 0
    moves_leaving_hanging_rook = 0
    moves_allowing_check = 0
    moves_allowing_high_capture = 0
    moves_allowing_fork = 0
    resulting_hanging_values = []

    for move in moves:
        after = move_board.copy(stack=False)
        after.push(move)

        hanging = _attacked_undefended_profile(after, enemy)
        hanging_value = hanging["value"]
        resulting_hanging_values.append(hanging_value)
        leaves_hanging_piece = hanging_value > 0
        leaves_hanging_queen = _has_hanging_piece_type(after, color, chess.QUEEN)
        leaves_hanging_rook = _has_hanging_piece_type(after, color, chess.ROOK)

        reply_threats = _reply_threat_profile(after, enemy)
        allows_check = reply_threats["checking_moves"] > 0
        allows_high_capture = reply_threats["max_capture_value"] >= PIECE_VALUES[chess.ROOK]
        allows_fork = reply_threats["fork_moves"] > 0

        moves_leaving_hanging_piece += int(leaves_hanging_piece)
        moves_leaving_hanging_queen += int(leaves_hanging_queen)
        moves_leaving_hanging_rook += int(leaves_hanging_rook)
        moves_allowing_check += int(allows_check)
        moves_allowing_high_capture += int(allows_high_capture)
        moves_allowing_fork += int(allows_fork)

        if not (
            leaves_hanging_piece
            or leaves_hanging_queen
            or leaves_hanging_rook
            or allows_check
            or allows_high_capture
            or allows_fork
        ):
            safe_moves += 1

    unsafe_moves = len(moves) - safe_moves
    return {
        "safe_moves": safe_moves,
        "unsafe_moves": unsafe_moves,
        "unsafe_move_ratio": unsafe_moves / len(moves),
        "moves_leaving_hanging_piece": moves_leaving_hanging_piece,
        "moves_leaving_hanging_queen": moves_leaving_hanging_queen,
        "moves_leaving_hanging_rook": moves_leaving_hanging_rook,
        "moves_allowing_check": moves_allowing_check,
        "moves_allowing_high_capture": moves_allowing_high_capture,
        "moves_allowing_fork": moves_allowing_fork,
        "avg_resulting_hanging_value": float(np.mean(resulting_hanging_values)),
        "max_resulting_hanging_value": max(resulting_hanging_values),
        "min_resulting_hanging_value": min(resulting_hanging_values),
    }


def _promotion_material_gain(move: chess.Move) -> int:
    if move.promotion is None:
        return 0
    return PIECE_VALUES.get(move.promotion, 0) - PIECE_VALUES[chess.PAWN]


def _legal_exchange_gain(board: chess.Board, move: chess.Move, depth: int = 8) -> float:
    """Material won by a legal capture after optimal same-square recaptures."""
    if not board.is_capture(move):
        return 0.0

    immediate_gain = _capture_value(board, move) + _promotion_material_gain(move)
    if depth <= 0:
        return float(immediate_gain)

    after = board.copy(stack=False)
    after.push(move)
    recapture_gains = [
        _legal_exchange_gain(after, reply, depth - 1)
        for reply in after.legal_moves
        if after.is_capture(reply) and reply.to_square == move.to_square
    ]
    best_recapture = max([0.0, *recapture_gains])
    return float(immediate_gain - best_recapture)


def _defensive_load_profile(board: chess.Board, color: chess.Color) -> dict:
    enemy = not color
    sole_defender_targets = 0
    sole_defender_target_value = 0
    loads = {}

    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        if not board.is_attacked_by(enemy, square):
            continue
        defenders = list(board.attackers(color, square))
        if len(defenders) != 1:
            continue
        sole_defender_targets += 1
        sole_defender_target_value += PIECE_VALUES.get(piece.piece_type, 0)
        loads.setdefault(defenders[0], []).append(square)

    overloaded = [square for square, targets in loads.items() if len(targets) >= 2]
    return {
        "sole_defender_targets": sole_defender_targets,
        "sole_defender_target_value": sole_defender_target_value,
        "overloaded_defenders": len(overloaded),
        "overloaded_defender_value": sum(
            PIECE_VALUES.get(board.piece_at(square).piece_type, 0)
            for square in overloaded
            if board.piece_at(square) is not None
        ),
    }


def _second_sorted_value(values, default=np.nan):
    if len(values) < 2:
        return default
    return sorted(values)[1]


@_requires_turn
def _advanced_move_profile(board: chess.Board, color: chess.Color) -> dict:
    """FEN-only capture, choice, forcing, and tactic-soundness summaries."""
    move_board = _board_for_turn(board, color)
    moves = list(move_board.legal_moves)
    if not moves:
        return {
            "legal_moves": 0,
            "capture_see_count": 0,
            "positive_see_captures": 0,
            "non_losing_see_captures": 0,
            "losing_see_captures": 0,
            "best_capture_see": np.nan,
            "second_best_capture_see": np.nan,
            "capture_see_best_second_gap": np.nan,
            "mean_capture_see": np.nan,
            "median_capture_see": np.nan,
            "total_positive_capture_see": 0.0,
            "tactically_safe_moves": 0,
            "tactically_safe_move_ratio": np.nan,
            "unique_tactically_safe_move": 0.0,
            "unique_lowest_risk_move": 0.0,
            "lowest_move_risk": np.nan,
            "second_lowest_move_risk": np.nan,
            "move_risk_best_second_gap": np.nan,
            "median_move_risk": np.nan,
            "p90_move_risk": np.nan,
            "max_move_risk": np.nan,
            "moves_allowing_positive_see_capture": 0,
            "moves_allowing_mate_in_one": 0,
            "mate_in_one_moves": 0,
            "safe_checking_moves": 0,
            "forcing_check_moves": 0,
            "single_reply_check_moves": 0,
            "capture_check_moves": 0,
            "double_check_moves": 0,
            "discovered_check_moves": 0,
            "min_check_replies": np.nan,
            "avg_check_replies": np.nan,
            "sound_fork_moves": 0,
            "sound_skewer_moves": 0,
            "sound_discovered_attack_moves": 0,
            "sound_tactic_moves": 0,
            "unsound_tactic_moves": 0,
            "unique_sound_tactic_move": 0.0,
            "max_sound_fork_value": 0,
            "max_sound_skewer_value": 0,
            "max_sound_discovered_attack_value": 0,
        }

    capture_see_values = []
    move_risks = []
    tactically_safe_moves = 0
    moves_allowing_positive_see_capture = 0
    moves_allowing_mate_in_one = 0
    mate_in_one_moves = 0
    safe_checking_moves = 0
    forcing_check_moves = 0
    single_reply_check_moves = 0
    capture_check_moves = 0
    double_check_moves = 0
    discovered_check_moves = 0
    check_reply_counts = []
    sound_fork_moves = 0
    sound_skewer_moves = 0
    sound_discovered_attack_moves = 0
    sound_tactic_moves = 0
    unsound_tactic_moves = 0
    max_sound_fork_value = 0
    max_sound_skewer_value = 0
    max_sound_discovered_attack_value = 0

    for move in moves:
        if move_board.is_capture(move):
            capture_see_values.append(_legal_exchange_gain(move_board, move))

        gives_check = move_board.gives_check(move)
        is_capture = move_board.is_capture(move)
        after = move_board.copy(stack=False)
        after.push(move)
        replies = list(after.legal_moves)

        is_fork, fork_value = _move_creates_fork(after, move, color)
        is_skewer, skewer_value = _move_creates_skewer(after, move, color)
        is_discovered, discovered_value = _move_creates_discovered_attack(
            move_board, after, move, color
        )
        is_tactic = is_fork or is_skewer or is_discovered

        best_reply_capture_see = 0.0
        moved_piece_can_be_won = False
        reply_mate_in_one = False
        for reply in replies:
            if after.is_capture(reply):
                reply_see = _legal_exchange_gain(after, reply)
                best_reply_capture_see = max(best_reply_capture_see, reply_see)
                if reply.to_square == move.to_square and reply_see > 0:
                    moved_piece_can_be_won = True

            if after.gives_check(reply):
                reply_after = after.copy(stack=False)
                reply_after.push(reply)
                if reply_after.is_checkmate():
                    reply_mate_in_one = True

        own_hanging_after = _attacked_undefended_profile(after, not color)["value"]
        tactical_risk = max(0.0, best_reply_capture_see, float(own_hanging_after))
        if reply_mate_in_one:
            tactical_risk = 100.0
            moves_allowing_mate_in_one += 1
        if best_reply_capture_see > 0:
            moves_allowing_positive_see_capture += 1
        if tactical_risk <= 0:
            tactically_safe_moves += 1
        move_risks.append(tactical_risk)

        is_mate = after.is_checkmate()
        mate_in_one_moves += int(is_mate)
        if gives_check:
            check_reply_counts.append(len(replies))
            forcing_check_moves += int(len(replies) <= 2)
            single_reply_check_moves += int(len(replies) == 1)
            capture_check_moves += int(is_capture)
            enemy_king = after.king(not color)
            if enemy_king is not None:
                double_check_moves += int(len(after.attackers(color, enemy_king)) >= 2)
            discovered_check_moves += int(is_discovered)
            safe_checking_moves += int(is_mate or not moved_piece_can_be_won)

        if is_tactic:
            sound = not reply_mate_in_one and not moved_piece_can_be_won
            if sound:
                sound_tactic_moves += 1
                if is_fork:
                    sound_fork_moves += 1
                    max_sound_fork_value = max(max_sound_fork_value, fork_value)
                if is_skewer:
                    sound_skewer_moves += 1
                    max_sound_skewer_value = max(max_sound_skewer_value, skewer_value)
                if is_discovered:
                    sound_discovered_attack_moves += 1
                    max_sound_discovered_attack_value = max(
                        max_sound_discovered_attack_value, discovered_value
                    )
            else:
                unsound_tactic_moves += 1

    descending_see = sorted(capture_see_values, reverse=True)
    sorted_risks = sorted(move_risks)
    lowest_risk = sorted_risks[0]
    second_lowest = _second_sorted_value(sorted_risks, default=lowest_risk)
    positive_see = [value for value in capture_see_values if value > 0]
    return {
        "legal_moves": len(moves),
        "capture_see_count": len(capture_see_values),
        "positive_see_captures": len(positive_see),
        "non_losing_see_captures": sum(value >= 0 for value in capture_see_values),
        "losing_see_captures": sum(value < 0 for value in capture_see_values),
        "best_capture_see": descending_see[0] if descending_see else np.nan,
        "second_best_capture_see": descending_see[1] if len(descending_see) >= 2 else np.nan,
        "capture_see_best_second_gap": (
            descending_see[0] - descending_see[1] if len(descending_see) >= 2 else np.nan
        ),
        "mean_capture_see": float(np.mean(capture_see_values)) if capture_see_values else np.nan,
        "median_capture_see": float(np.median(capture_see_values))
        if capture_see_values
        else np.nan,
        "total_positive_capture_see": float(sum(positive_see)),
        "tactically_safe_moves": tactically_safe_moves,
        "tactically_safe_move_ratio": tactically_safe_moves / len(moves),
        "unique_tactically_safe_move": float(tactically_safe_moves == 1),
        "unique_lowest_risk_move": float(sum(value == lowest_risk for value in move_risks) == 1),
        "lowest_move_risk": lowest_risk,
        "second_lowest_move_risk": second_lowest,
        "move_risk_best_second_gap": second_lowest - lowest_risk,
        "median_move_risk": float(np.median(move_risks)),
        "p90_move_risk": float(np.percentile(move_risks, 90)),
        "max_move_risk": max(move_risks),
        "moves_allowing_positive_see_capture": moves_allowing_positive_see_capture,
        "moves_allowing_mate_in_one": moves_allowing_mate_in_one,
        "mate_in_one_moves": mate_in_one_moves,
        "safe_checking_moves": safe_checking_moves,
        "forcing_check_moves": forcing_check_moves,
        "single_reply_check_moves": single_reply_check_moves,
        "capture_check_moves": capture_check_moves,
        "double_check_moves": double_check_moves,
        "discovered_check_moves": discovered_check_moves,
        "min_check_replies": min(check_reply_counts) if check_reply_counts else np.nan,
        "avg_check_replies": float(np.mean(check_reply_counts)) if check_reply_counts else np.nan,
        "sound_fork_moves": sound_fork_moves,
        "sound_skewer_moves": sound_skewer_moves,
        "sound_discovered_attack_moves": sound_discovered_attack_moves,
        "sound_tactic_moves": sound_tactic_moves,
        "unsound_tactic_moves": unsound_tactic_moves,
        "unique_sound_tactic_move": float(sound_tactic_moves == 1),
        "max_sound_fork_value": max_sound_fork_value,
        "max_sound_skewer_value": max_sound_skewer_value,
        "max_sound_discovered_attack_value": max_sound_discovered_attack_value,
    }


def _passed_pawn_squares(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    enemy = not color
    passers = []
    for square in board.pieces(chess.PAWN, color):
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        ahead_ranks = (
            range(rank_index + 1, 8) if color == chess.WHITE else range(rank_index - 1, -1, -1)
        )
        blocked_by_enemy_pawn = any(
            board.piece_at(chess.square(enemy_file, enemy_rank)) == chess.Piece(chess.PAWN, enemy)
            for enemy_file in range(max(0, file_index - 1), min(7, file_index + 1) + 1)
            for enemy_rank in ahead_ranks
        )
        if not blocked_by_enemy_pawn:
            passers.append(square)
    return passers


def _passed_pawn_race_profile(board: chess.Board, color: chess.Color) -> dict:
    unavailable = board.turn != color and board.is_check()
    move_board = None if unavailable else _board_for_turn(board, color)
    enemy = not color
    enemy_king = board.king(enemy)
    passers = _passed_pawn_squares(board, color)
    effective_moves = []
    promotion_plies = []
    outside_king_square = 0
    unblocked = 0
    supported = 0
    connected = 0
    path_attack_counts = []

    for square in passers:
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        direction = 1 if color == chess.WHITE else -1
        promotion_rank = 7 if color == chess.WHITE else 0
        raw_distance = promotion_rank - rank_index if color == chess.WHITE else rank_index
        next_rank = rank_index + direction
        next_square = chess.square(file_index, next_rank) if 0 <= next_rank <= 7 else None
        is_unblocked = next_square is not None and board.piece_at(next_square) is None
        unblocked += int(is_unblocked)

        moves = raw_distance
        starting_rank = 1 if color == chess.WHITE else 6
        two_rank = rank_index + 2 * direction
        if (
            rank_index == starting_rank
            and is_unblocked
            and 0 <= two_rank <= 7
            and board.piece_at(chess.square(file_index, two_rank)) is None
        ):
            moves -= 1
        moves = max(moves, 1)
        effective_moves.append(moves)
        plies = 2 * moves - (1 if board.turn == color else 0)
        promotion_plies.append(plies)

        promotion_square = chess.square(file_index, promotion_rank)
        if enemy_king is not None:
            king_distance = chess.square_distance(enemy_king, promotion_square)
            king_tempo = moves - (1 if board.turn == color else 0)
            outside_king_square += int(king_distance > max(king_tempo, 0))

        path_squares = [
            chess.square(file_index, future_rank)
            for future_rank in range(rank_index + direction, promotion_rank + direction, direction)
        ]
        path_attack_counts.append(
            sum(board.is_attacked_by(enemy, path_square) for path_square in path_squares)
        )
        supported += int(bool(board.attackers(color, square) & board.pieces(chess.PAWN, color)))
        connected += int(
            any(
                abs(chess.square_file(other) - file_index) == 1
                and abs(chess.square_rank(other) - rank_index) <= 1
                for other in passers
                if other != square
            )
        )

    promotion_moves = ([] if unavailable else
                       [move for move in move_board.legal_moves if move.promotion == chess.QUEEN])
    promotion_with_check = sum(move_board.gives_check(move) for move in promotion_moves)
    return {
        "outside_king_square": outside_king_square,
        "unblocked": unblocked,
        "supported": supported,
        "connected": connected,
        "immediate_promotion_moves": np.nan if unavailable else len(promotion_moves),
        "promotion_with_check_moves": np.nan if unavailable else promotion_with_check,
        "fastest_effective_promotion_moves": min(effective_moves)
        if effective_moves
        else NO_PASSED_PAWN_DISTANCE,
        "fastest_promotion_plies": min(promotion_plies)
        if promotion_plies
        else 2 * NO_PASSED_PAWN_DISTANCE,
        "avg_path_attacked_squares": float(np.mean(path_attack_counts))
        if path_attack_counts
        else 0.0,
        "max_path_attacked_squares": max(path_attack_counts) if path_attack_counts else 0,
    }


def _passed_pawn_profile(board: chess.Board, color: chess.Color) -> dict:
    distances = []
    enemy = not color
    for square in board.pieces(chess.PAWN, color):
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        ahead_ranks = (
            range(rank_index + 1, 8) if color == chess.WHITE else range(rank_index - 1, -1, -1)
        )
        is_passed = True
        for enemy_file in range(max(0, file_index - 1), min(7, file_index + 1) + 1):
            for enemy_rank in ahead_ranks:
                piece = board.piece_at(chess.square(enemy_file, enemy_rank))
                if piece and piece.color == enemy and piece.piece_type == chess.PAWN:
                    is_passed = False
                    break
            if not is_passed:
                break
        if is_passed:
            distance = 7 - rank_index if color == chess.WHITE else rank_index
            distances.append(distance)

    if not distances:
        return {
            "count": 0,
            "min_promotion_distance": NO_PASSED_PAWN_DISTANCE,
            "avg_promotion_distance": NO_PASSED_PAWN_DISTANCE,
            "advancement": 0,
        }
    return {
        "count": len(distances),
        "min_promotion_distance": min(distances),
        "avg_promotion_distance": float(np.mean(distances)),
        "advancement": sum(NO_PASSED_PAWN_DISTANCE - distance for distance in distances),
    }


def _heavy_piece_infiltration_profile(board: chess.Board, color: chess.Color) -> dict:
    enemy_half = 0
    deep = 0
    seventh_rank = 0
    value = 0

    for piece_type in (chess.ROOK, chess.QUEEN):
        for square in board.pieces(piece_type, color):
            rank_index = chess.square_rank(square)
            in_enemy_half = rank_index >= 4 if color == chess.WHITE else rank_index <= 3
            in_deep = rank_index >= 5 if color == chess.WHITE else rank_index <= 2
            on_seventh = rank_index == 6 if color == chess.WHITE else rank_index == 1
            if in_enemy_half:
                enemy_half += 1
                value += PIECE_VALUES[piece_type]
            if in_deep:
                deep += 1
            if on_seventh:
                seventh_rank += 1

    return {
        "enemy_half": enemy_half,
        "deep": deep,
        "seventh_rank": seventh_rank,
        "value": value,
    }


def _phase_profile(board: chess.Board) -> dict:
    white_non_pawn = _material_value(board, chess.WHITE, include_pawns=False)
    black_non_pawn = _material_value(board, chess.BLACK, include_pawns=False)
    total_non_pawn = white_non_pawn + black_non_pawn
    queens = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(
        board.pieces(chess.QUEEN, chess.BLACK)
    )
    rooks = len(board.pieces(chess.ROOK, chess.WHITE)) + len(board.pieces(chess.ROOK, chess.BLACK))
    minors = (
        len(board.pieces(chess.KNIGHT, chess.WHITE))
        + len(board.pieces(chess.KNIGHT, chess.BLACK))
        + len(board.pieces(chess.BISHOP, chess.WHITE))
        + len(board.pieces(chess.BISHOP, chess.BLACK))
    )

    white_bishops = list(board.pieces(chess.BISHOP, chess.WHITE))
    black_bishops = list(board.pieces(chess.BISHOP, chess.BLACK))
    opposite_colored_bishops = 0
    if len(white_bishops) == 1 and len(black_bishops) == 1:
        white_color = (
            chess.square_file(white_bishops[0]) + chess.square_rank(white_bishops[0])
        ) % 2
        black_color = (
            chess.square_file(black_bishops[0]) + chess.square_rank(black_bishops[0])
        ) % 2
        opposite_colored_bishops = int(white_color != black_color)

    return {
        "queens_present": int(queens > 0),
        "queenless": int(queens == 0),
        "total_non_pawn_material": total_non_pawn,
        "material_phase": total_non_pawn / STARTING_NON_PAWN_MATERIAL,
        "pawn_endgame": int(total_non_pawn == 0),
        "rook_endgame": int(queens == 0 and minors == 0 and rooks > 0),
        "minor_piece_endgame": int(queens == 0 and rooks == 0 and minors > 0),
        "heavy_piece_endgame": int((queens + rooks) > 0 and total_non_pawn <= 18),
        "opposite_colored_bishops": opposite_colored_bishops,
        "endgame_flag": int(total_non_pawn <= 14),
        "middlegame_flag": int(total_non_pawn >= 30),
    }


## Compute the per-ply FEN feature dict from the side-to-move perspective.
def extract_fen_features(fen: str, config: dict) -> dict:
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError("FEN describes an invalid chess position.")
    side = board.turn
    enemy = not side
    out = {}
    own_tactics = None
    opp_tactics = None
    own_advanced = None
    opp_advanced = None

    def ensure_tactics():
        nonlocal own_tactics, opp_tactics
        if own_tactics is None:
            own_tactics = _tactical_move_profile(board, side)
            opp_tactics = _tactical_move_profile(board, enemy)
        return own_tactics, opp_tactics

    def ensure_advanced():
        nonlocal own_advanced, opp_advanced
        if own_advanced is None:
            own_advanced = _advanced_move_profile(board, side)
            opp_advanced = _advanced_move_profile(board, enemy)
        return own_advanced, opp_advanced

    if _fen_group_enabled(config, "material_piece_count", "piece_counts"):
        out.update(
            {
                "own_pawns": len(board.pieces(chess.PAWN, side)),
                "opp_pawns": len(board.pieces(chess.PAWN, enemy)),
                "own_knights": len(board.pieces(chess.KNIGHT, side)),
                "opp_knights": len(board.pieces(chess.KNIGHT, enemy)),
                "own_bishops": len(board.pieces(chess.BISHOP, side)),
                "opp_bishops": len(board.pieces(chess.BISHOP, enemy)),
                "own_rooks": len(board.pieces(chess.ROOK, side)),
                "opp_rooks": len(board.pieces(chess.ROOK, enemy)),
                "own_queens": len(board.pieces(chess.QUEEN, side)),
                "opp_queens": len(board.pieces(chess.QUEEN, enemy)),
            }
        )

    own_mobility = _legal_move_profile(board, side)
    opp_mobility = _legal_move_profile(board, enemy)

    if _fen_group_enabled(config, "mobility", "legal_move_counts"):
        out.update(
            {
                "own_legal_moves": own_mobility["legal_moves"],
                "opp_legal_moves": opp_mobility["legal_moves"],
                "own_pawn_moves": own_mobility["pawn_moves"],
                "opp_pawn_moves": opp_mobility["pawn_moves"],
                "own_piece_moves": own_mobility["piece_moves"],
                "opp_piece_moves": opp_mobility["piece_moves"],
            }
        )

    if _fen_group_enabled(config, "castling_king_history", "castling"):
        own_kingside = int(board.has_kingside_castling_rights(side))
        own_queenside = int(board.has_queenside_castling_rights(side))
        opp_kingside = int(board.has_kingside_castling_rights(enemy))
        opp_queenside = int(board.has_queenside_castling_rights(enemy))
        own_castled_kingside, own_castled_queenside = _castled_side_flags(board, side)
        opp_castled_kingside, opp_castled_queenside = _castled_side_flags(board, enemy)
        out.update(
            {
                "own_can_castle_kingside": own_kingside,
                "own_can_castle_queenside": own_queenside,
                "opp_can_castle_kingside": opp_kingside,
                "opp_can_castle_queenside": opp_queenside,
                "own_castling_rights": own_kingside + own_queenside,
                "opp_castling_rights": opp_kingside + opp_queenside,
                "own_castled_kingside": own_castled_kingside,
                "own_castled_queenside": own_castled_queenside,
                "opp_castled_kingside": opp_castled_kingside,
                "opp_castled_queenside": opp_castled_queenside,
            }
        )

    if _fen_group_enabled(config, "center_pawn_structure", "center_pawns"):
        own_center_pawns = _center_pawn_count(board, side)
        opp_center_pawns = _center_pawn_count(board, enemy)
        out.update(
            {
                "own_center_pawns": own_center_pawns,
                "opp_center_pawns": opp_center_pawns,
                "center_pawn_diff": own_center_pawns - opp_center_pawns,
            }
        )

    if _fen_group_enabled(config, "captures_contact", "captures"):
        own_tactical, opp_tactical = ensure_tactics()
        out.update(
            {
                "own_capture_moves": own_mobility["captures"],
                "opp_capture_moves": opp_mobility["captures"],
                "own_capture_value": own_tactical["capture_value"],
                "opp_capture_value": opp_tactical["capture_value"],
                "own_max_capture_value": own_tactical["max_capture_value"],
                "opp_max_capture_value": opp_tactical["max_capture_value"],
            }
        )

    if _fen_group_enabled(config, "loose_hanging_material", "attacks"):
        own_hanging = _attacked_undefended_profile(board, enemy)
        opp_hanging = _attacked_undefended_profile(board, side)
        out.update(
            {
                "own_attacked_undefended_pieces": own_hanging["pieces"],
                "own_attacked_undefended_value": own_hanging["value"],
                "opp_attacked_undefended_pieces": opp_hanging["pieces"],
                "opp_attacked_undefended_value": opp_hanging["value"],
            }
        )

    if _fen_group_enabled(config, "direct_threats"):
        own_threats = _attacked_piece_profile(board, side)
        opp_threats = _attacked_piece_profile(board, enemy)
        own_in_check_flag = _color_in_check(board, side)
        opp_in_check_flag = _color_in_check(board, enemy)
        out.update(
            {
                "own_threatened_pieces": own_threats["attacked_pieces"],
                "opp_threatened_pieces": opp_threats["attacked_pieces"],
                "own_threatened_value": own_threats["attacked_value"],
                "opp_threatened_value": opp_threats["attacked_value"],
                "own_highest_threatened_piece_value": own_threats["highest_attacked_value"],
                "opp_highest_threatened_piece_value": opp_threats["highest_attacked_value"],
                "own_queen_under_attack": own_threats["queen_attacked"],
                "opp_queen_under_attack": opp_threats["queen_attacked"],
                "own_rooks_under_attack": own_threats["rook_attacked"],
                "opp_rooks_under_attack": opp_threats["rook_attacked"],
                "own_major_pieces_under_attack": own_threats["major_piece_attacked"],
                "opp_major_pieces_under_attack": opp_threats["major_piece_attacked"],
                "own_lower_value_attacks_on_pieces": own_threats["attacked_by_lower_value_pieces"],
                "opp_lower_value_attacks_on_pieces": opp_threats["attacked_by_lower_value_pieces"],
                "own_lower_value_attack_value": own_threats["attacked_by_lower_value"],
                "opp_lower_value_attack_value": opp_threats["attacked_by_lower_value"],
                "own_check_escape_moves": own_mobility["legal_moves"] if own_in_check_flag else 0,
                "opp_check_escape_moves": opp_mobility["legal_moves"] if opp_in_check_flag else 0,
                "own_only_legal_move_in_check": float(
                    own_in_check_flag and own_mobility["legal_moves"] == 1
                ),
                "opp_only_legal_move_in_check": float(
                    opp_in_check_flag and opp_mobility["legal_moves"] == 1
                ),
            }
        )

    if _fen_group_enabled(config, "queen_activity"):
        own_queen_attacks = _queen_attack_profile(board, side)
        opp_queen_attacks = _queen_attack_profile(board, enemy)
        out.update(
            {
                "own_queen_moves": own_mobility["queen_moves"],
                "opp_queen_moves": opp_mobility["queen_moves"],
                "own_queen_attack_squares": own_queen_attacks["squares"],
                "opp_queen_attack_squares": opp_queen_attacks["squares"],
                "own_queen_attacked_pieces": own_queen_attacks["pieces"],
                "opp_queen_attacked_pieces": opp_queen_attacks["pieces"],
                "own_queen_attacked_value": own_queen_attacks["value"],
                "opp_queen_attacked_value": opp_queen_attacks["value"],
            }
        )

    if _fen_group_enabled(config, "center_pawn_structure", "pawn_breaks"):
        out.update(
            {
                "own_pawn_breaks": _pawn_break_count(board, side),
                "opp_pawn_breaks": _pawn_break_count(board, enemy),
            }
        )

    if _fen_group_enabled(config, "checks_king_danger", "king_safety"):
        own_tactical, opp_tactical = ensure_tactics()
        own_king = _king_zone_profile(board, side, KING_SAFETY_RADIUS)
        opp_king = _king_zone_profile(board, enemy, KING_SAFETY_RADIUS)
        out.update(
            {
                "own_in_check": own_tactical["in_check"],
                "opp_in_check": opp_tactical["in_check"],
                "own_checking_moves": own_tactical["checking_moves"],
                "opp_checking_moves": opp_tactical["checking_moves"],
                "own_king_zone_friendly_pawns": own_king["friendly_pawns"],
                "own_king_zone_friendly_pieces": own_king["friendly_pieces"],
                "own_king_zone_enemy_pawns": own_king["enemy_pawns"],
                "own_king_zone_enemy_pieces": own_king["enemy_pieces"],
                "own_king_zone_enemy_attacks": own_king["enemy_attacks"],
                "opp_king_zone_friendly_pawns": opp_king["friendly_pawns"],
                "opp_king_zone_friendly_pieces": opp_king["friendly_pieces"],
                "opp_king_zone_enemy_pawns": opp_king["enemy_pawns"],
                "opp_king_zone_enemy_pieces": opp_king["enemy_pieces"],
                "opp_king_zone_enemy_attacks": opp_king["enemy_attacks"],
            }
        )

    if _fen_group_enabled(config, "king_escape"):
        own_escape = _king_escape_profile(board, side)
        opp_escape = _king_escape_profile(board, enemy)
        out.update(
            {
                "own_king_legal_moves": own_escape["legal_moves"],
                "opp_king_legal_moves": opp_escape["legal_moves"],
                "own_king_legal_captures": own_escape["legal_captures"],
                "opp_king_legal_captures": opp_escape["legal_captures"],
                "own_king_safe_escape_squares": own_escape["safe_escape_squares"],
                "opp_king_safe_escape_squares": opp_escape["safe_escape_squares"],
                "own_king_own_occupied_escape_squares": own_escape["own_occupied_escape_squares"],
                "opp_king_own_occupied_escape_squares": opp_escape["own_occupied_escape_squares"],
                "own_king_attacked_escape_squares": own_escape["attacked_escape_squares"],
                "opp_king_attacked_escape_squares": opp_escape["attacked_escape_squares"],
                "own_king_no_escape": own_escape["no_escape"],
                "opp_king_no_escape": opp_escape["no_escape"],
                "own_king_only_escape": own_escape["only_escape"],
                "opp_king_only_escape": opp_escape["only_escape"],
            }
        )

    if _fen_group_enabled(config, "material_piece_count", "material_imbalance"):
        own_material = _material_value(board, side)
        opp_material = _material_value(board, enemy)
        own_non_pawn_material = _material_value(board, side, include_pawns=False)
        opp_non_pawn_material = _material_value(board, enemy, include_pawns=False)
        total_material = own_material + opp_material
        out.update(
            {
                "own_material": own_material,
                "opp_material": opp_material,
                "material_diff": own_material - opp_material,
                "abs_material_diff": abs(own_material - opp_material),
                "non_pawn_material_diff": own_non_pawn_material - opp_non_pawn_material,
                "abs_non_pawn_material_diff": abs(own_non_pawn_material - opp_non_pawn_material),
                "material_imbalance_ratio": abs(own_material - opp_material)
                / max(total_material, 1),
            }
        )

    if _fen_group_enabled(config, "tactical_motifs"):
        own_tactical, opp_tactical = ensure_tactics()
        own_pins = _pinned_piece_profile(board, side)
        opp_pins = _pinned_piece_profile(board, enemy)
        out.update(
            {
                "own_fork_moves": own_tactical["fork_moves"],
                "opp_fork_moves": opp_tactical["fork_moves"],
                "own_max_fork_value": own_tactical["max_fork_value"],
                "opp_max_fork_value": opp_tactical["max_fork_value"],
                "own_skewer_moves": own_tactical["skewer_moves"],
                "opp_skewer_moves": opp_tactical["skewer_moves"],
                "own_max_skewer_value": own_tactical["max_skewer_value"],
                "opp_max_skewer_value": opp_tactical["max_skewer_value"],
                "own_discovered_attack_moves": own_tactical["discovered_attack_moves"],
                "opp_discovered_attack_moves": opp_tactical["discovered_attack_moves"],
                "own_max_discovered_attack_value": own_tactical["max_discovered_attack_value"],
                "opp_max_discovered_attack_value": opp_tactical["max_discovered_attack_value"],
                "own_pinned_pieces": own_pins["pieces"],
                "opp_pinned_pieces": opp_pins["pieces"],
                "own_pinned_value": own_pins["value"],
                "opp_pinned_value": opp_pins["value"],
            }
        )

    if _fen_group_enabled(config, "static_exchange"):
        own_advanced, opp_advanced = ensure_advanced()
        own_hanging = _attacked_undefended_profile(board, enemy)
        opp_hanging = _attacked_undefended_profile(board, side)
        own_load = _defensive_load_profile(board, side)
        opp_load = _defensive_load_profile(board, enemy)
        out.update(
            {
                "own_hanging_pieces_corrected": own_hanging["pieces"],
                "opp_hanging_pieces_corrected": opp_hanging["pieces"],
                "own_hanging_value_corrected": own_hanging["value"],
                "opp_hanging_value_corrected": opp_hanging["value"],
                "own_capture_see_count": own_advanced["capture_see_count"],
                "opp_capture_see_count": opp_advanced["capture_see_count"],
                "own_positive_see_captures": own_advanced["positive_see_captures"],
                "opp_positive_see_captures": opp_advanced["positive_see_captures"],
                "own_non_losing_see_captures": own_advanced["non_losing_see_captures"],
                "opp_non_losing_see_captures": opp_advanced["non_losing_see_captures"],
                "own_losing_see_captures": own_advanced["losing_see_captures"],
                "opp_losing_see_captures": opp_advanced["losing_see_captures"],
                "own_best_capture_see": own_advanced["best_capture_see"],
                "opp_best_capture_see": opp_advanced["best_capture_see"],
                "own_second_best_capture_see": own_advanced["second_best_capture_see"],
                "opp_second_best_capture_see": opp_advanced["second_best_capture_see"],
                "own_capture_see_best_second_gap": own_advanced["capture_see_best_second_gap"],
                "opp_capture_see_best_second_gap": opp_advanced["capture_see_best_second_gap"],
                "own_mean_capture_see": own_advanced["mean_capture_see"],
                "opp_mean_capture_see": opp_advanced["mean_capture_see"],
                "own_median_capture_see": own_advanced["median_capture_see"],
                "opp_median_capture_see": opp_advanced["median_capture_see"],
                "own_total_positive_capture_see": own_advanced["total_positive_capture_see"],
                "opp_total_positive_capture_see": opp_advanced["total_positive_capture_see"],
                "own_sole_defender_targets": own_load["sole_defender_targets"],
                "opp_sole_defender_targets": opp_load["sole_defender_targets"],
                "own_sole_defender_target_value": own_load["sole_defender_target_value"],
                "opp_sole_defender_target_value": opp_load["sole_defender_target_value"],
                "own_overloaded_defenders": own_load["overloaded_defenders"],
                "opp_overloaded_defenders": opp_load["overloaded_defenders"],
                "own_overloaded_defender_value": own_load["overloaded_defender_value"],
                "opp_overloaded_defender_value": opp_load["overloaded_defender_value"],
            }
        )

    if _fen_group_enabled(config, "choice_difficulty"):
        own_advanced, opp_advanced = ensure_advanced()
        out.update(
            {
                "own_tactically_safe_moves": own_advanced["tactically_safe_moves"],
                "opp_tactically_safe_moves": opp_advanced["tactically_safe_moves"],
                "own_tactically_safe_move_ratio": own_advanced["tactically_safe_move_ratio"],
                "opp_tactically_safe_move_ratio": opp_advanced["tactically_safe_move_ratio"],
                "own_unique_tactically_safe_move": own_advanced["unique_tactically_safe_move"],
                "opp_unique_tactically_safe_move": opp_advanced["unique_tactically_safe_move"],
                "own_unique_lowest_risk_move": own_advanced["unique_lowest_risk_move"],
                "opp_unique_lowest_risk_move": opp_advanced["unique_lowest_risk_move"],
                "own_lowest_move_risk": own_advanced["lowest_move_risk"],
                "opp_lowest_move_risk": opp_advanced["lowest_move_risk"],
                "own_second_lowest_move_risk": own_advanced["second_lowest_move_risk"],
                "opp_second_lowest_move_risk": opp_advanced["second_lowest_move_risk"],
                "own_move_risk_best_second_gap": own_advanced["move_risk_best_second_gap"],
                "opp_move_risk_best_second_gap": opp_advanced["move_risk_best_second_gap"],
                "own_median_move_risk": own_advanced["median_move_risk"],
                "opp_median_move_risk": opp_advanced["median_move_risk"],
                "own_p90_move_risk": own_advanced["p90_move_risk"],
                "opp_p90_move_risk": opp_advanced["p90_move_risk"],
                "own_max_move_risk": own_advanced["max_move_risk"],
                "opp_max_move_risk": opp_advanced["max_move_risk"],
                "own_moves_allowing_positive_see_capture": own_advanced[
                    "moves_allowing_positive_see_capture"
                ],
                "opp_moves_allowing_positive_see_capture": opp_advanced[
                    "moves_allowing_positive_see_capture"
                ],
                "own_moves_allowing_mate_in_one": own_advanced["moves_allowing_mate_in_one"],
                "opp_moves_allowing_mate_in_one": opp_advanced["moves_allowing_mate_in_one"],
            }
        )

    if _fen_group_enabled(config, "forcing_threats"):
        own_advanced, opp_advanced = ensure_advanced()
        own_mate_threat = opp_advanced["mate_in_one_moves"] > 0
        opp_mate_threat = own_advanced["mate_in_one_moves"] > 0
        own_defenses = (
            own_advanced["legal_moves"] - own_advanced["moves_allowing_mate_in_one"]
            if own_mate_threat
            else 0
        )
        opp_defenses = (
            opp_advanced["legal_moves"] - opp_advanced["moves_allowing_mate_in_one"]
            if opp_mate_threat
            else 0
        )
        out.update(
            {
                "own_mate_in_one_moves": own_advanced["mate_in_one_moves"],
                "opp_mate_in_one_moves": opp_advanced["mate_in_one_moves"],
                "own_has_mate_in_one": float(own_advanced["mate_in_one_moves"] > 0),
                "opp_has_mate_in_one": float(opp_advanced["mate_in_one_moves"] > 0),
                "own_moves_stopping_all_mate_in_one": own_defenses,
                "opp_moves_stopping_all_mate_in_one": opp_defenses,
                "own_only_move_stops_mate_in_one": float(own_mate_threat and own_defenses == 1),
                "opp_only_move_stops_mate_in_one": float(opp_mate_threat and opp_defenses == 1),
                "own_safe_checking_moves": own_advanced["safe_checking_moves"],
                "opp_safe_checking_moves": opp_advanced["safe_checking_moves"],
                "own_forcing_check_moves": own_advanced["forcing_check_moves"],
                "opp_forcing_check_moves": opp_advanced["forcing_check_moves"],
                "own_single_reply_check_moves": own_advanced["single_reply_check_moves"],
                "opp_single_reply_check_moves": opp_advanced["single_reply_check_moves"],
                "own_capture_check_moves": own_advanced["capture_check_moves"],
                "opp_capture_check_moves": opp_advanced["capture_check_moves"],
                "own_double_check_moves": own_advanced["double_check_moves"],
                "opp_double_check_moves": opp_advanced["double_check_moves"],
                "own_discovered_check_moves": own_advanced["discovered_check_moves"],
                "opp_discovered_check_moves": opp_advanced["discovered_check_moves"],
                "own_min_check_replies": own_advanced["min_check_replies"],
                "opp_min_check_replies": opp_advanced["min_check_replies"],
                "own_avg_check_replies": own_advanced["avg_check_replies"],
                "opp_avg_check_replies": opp_advanced["avg_check_replies"],
            }
        )

    if _fen_group_enabled(config, "sound_tactics"):
        own_advanced, opp_advanced = ensure_advanced()
        out.update(
            {
                "own_sound_fork_moves": own_advanced["sound_fork_moves"],
                "opp_sound_fork_moves": opp_advanced["sound_fork_moves"],
                "own_sound_skewer_moves": own_advanced["sound_skewer_moves"],
                "opp_sound_skewer_moves": opp_advanced["sound_skewer_moves"],
                "own_sound_discovered_attack_moves": own_advanced["sound_discovered_attack_moves"],
                "opp_sound_discovered_attack_moves": opp_advanced["sound_discovered_attack_moves"],
                "own_sound_tactic_moves": own_advanced["sound_tactic_moves"],
                "opp_sound_tactic_moves": opp_advanced["sound_tactic_moves"],
                "own_unsound_tactic_moves": own_advanced["unsound_tactic_moves"],
                "opp_unsound_tactic_moves": opp_advanced["unsound_tactic_moves"],
                "own_unique_sound_tactic_move": own_advanced["unique_sound_tactic_move"],
                "opp_unique_sound_tactic_move": opp_advanced["unique_sound_tactic_move"],
                "own_max_sound_fork_value": own_advanced["max_sound_fork_value"],
                "opp_max_sound_fork_value": opp_advanced["max_sound_fork_value"],
                "own_max_sound_skewer_value": own_advanced["max_sound_skewer_value"],
                "opp_max_sound_skewer_value": opp_advanced["max_sound_skewer_value"],
                "own_max_sound_discovered_attack_value": own_advanced[
                    "max_sound_discovered_attack_value"
                ],
                "opp_max_sound_discovered_attack_value": opp_advanced[
                    "max_sound_discovered_attack_value"
                ],
            }
        )

    if _fen_group_enabled(config, "king_adjacent_hanging"):
        own_hanging_king_adjacent = _hanging_king_adjacent_profile(board, side)
        opp_hanging_king_adjacent = _hanging_king_adjacent_profile(board, enemy)
        out.update(
            {
                "own_hanging_king_adjacent_pieces": own_hanging_king_adjacent["pieces"],
                "opp_hanging_king_adjacent_pieces": opp_hanging_king_adjacent["pieces"],
                "own_hanging_king_adjacent_value": own_hanging_king_adjacent["value"],
                "opp_hanging_king_adjacent_value": opp_hanging_king_adjacent["value"],
            }
        )

    if _fen_group_enabled(config, "passed_pawns"):
        own_passers = _passed_pawn_profile(board, side)
        opp_passers = _passed_pawn_profile(board, enemy)
        out.update(
            {
                "own_passed_pawns": own_passers["count"],
                "opp_passed_pawns": opp_passers["count"],
                "own_passed_pawn_min_promotion_distance": own_passers["min_promotion_distance"],
                "opp_passed_pawn_min_promotion_distance": opp_passers["min_promotion_distance"],
                "own_passed_pawn_avg_promotion_distance": own_passers["avg_promotion_distance"],
                "opp_passed_pawn_avg_promotion_distance": opp_passers["avg_promotion_distance"],
                "own_passed_pawn_advancement": own_passers["advancement"],
                "opp_passed_pawn_advancement": opp_passers["advancement"],
            }
        )

    if _fen_group_enabled(config, "pawn_races"):
        own_race = _passed_pawn_race_profile(board, side)
        opp_race = _passed_pawn_race_profile(board, enemy)
        out.update(
            {
                "own_passed_pawns_outside_king_square": own_race["outside_king_square"],
                "opp_passed_pawns_outside_king_square": opp_race["outside_king_square"],
                "own_unblocked_passed_pawns": own_race["unblocked"],
                "opp_unblocked_passed_pawns": opp_race["unblocked"],
                "own_supported_passed_pawns": own_race["supported"],
                "opp_supported_passed_pawns": opp_race["supported"],
                "own_connected_passed_pawns": own_race["connected"],
                "opp_connected_passed_pawns": opp_race["connected"],
                "own_immediate_promotion_moves": own_race["immediate_promotion_moves"],
                "opp_immediate_promotion_moves": opp_race["immediate_promotion_moves"],
                "own_promotion_with_check_moves": own_race["promotion_with_check_moves"],
                "opp_promotion_with_check_moves": opp_race["promotion_with_check_moves"],
                "own_fastest_effective_promotion_moves": own_race[
                    "fastest_effective_promotion_moves"
                ],
                "opp_fastest_effective_promotion_moves": opp_race[
                    "fastest_effective_promotion_moves"
                ],
                "own_fastest_promotion_plies": own_race["fastest_promotion_plies"],
                "opp_fastest_promotion_plies": opp_race["fastest_promotion_plies"],
                "own_avg_passed_pawn_path_attacks": own_race["avg_path_attacked_squares"],
                "opp_avg_passed_pawn_path_attacks": opp_race["avg_path_attacked_squares"],
                "own_max_passed_pawn_path_attacks": own_race["max_path_attacked_squares"],
                "opp_max_passed_pawn_path_attacks": opp_race["max_path_attacked_squares"],
            }
        )

    if _fen_group_enabled(config, "heavy_piece_infiltration", "infiltration"):
        own_infiltration = _heavy_piece_infiltration_profile(board, side)
        opp_infiltration = _heavy_piece_infiltration_profile(board, enemy)
        out.update(
            {
                "own_heavy_pieces_enemy_half": own_infiltration["enemy_half"],
                "opp_heavy_pieces_enemy_half": opp_infiltration["enemy_half"],
                "own_heavy_pieces_deep": own_infiltration["deep"],
                "opp_heavy_pieces_deep": opp_infiltration["deep"],
                "own_heavy_pieces_on_seventh": own_infiltration["seventh_rank"],
                "opp_heavy_pieces_on_seventh": opp_infiltration["seventh_rank"],
                "own_heavy_piece_infiltration_value": own_infiltration["value"],
                "opp_heavy_piece_infiltration_value": opp_infiltration["value"],
            }
        )

    if _fen_group_enabled(config, "open_file_pressure"):
        own_lines = _open_file_pressure_profile(board, side)
        opp_lines = _open_file_pressure_profile(board, enemy)
        out.update(
            {
                "own_rooks_on_open_files": own_lines["rooks_on_open_files"],
                "opp_rooks_on_open_files": opp_lines["rooks_on_open_files"],
                "own_rooks_on_semi_open_files": own_lines["rooks_on_semi_open_files"],
                "opp_rooks_on_semi_open_files": opp_lines["rooks_on_semi_open_files"],
                "own_queens_on_open_files": own_lines["queens_on_open_files"],
                "opp_queens_on_open_files": opp_lines["queens_on_open_files"],
                "own_queens_on_semi_open_files": own_lines["queens_on_semi_open_files"],
                "opp_queens_on_semi_open_files": opp_lines["queens_on_semi_open_files"],
                "own_heavy_pieces_on_open_files": own_lines["heavy_pieces_on_open_files"],
                "opp_heavy_pieces_on_open_files": opp_lines["heavy_pieces_on_open_files"],
                "own_heavy_pieces_on_semi_open_files": own_lines["heavy_pieces_on_semi_open_files"],
                "opp_heavy_pieces_on_semi_open_files": opp_lines["heavy_pieces_on_semi_open_files"],
                "own_direct_line_pressure_to_king": own_lines["direct_line_pressure_to_king"],
                "opp_direct_line_pressure_to_king": opp_lines["direct_line_pressure_to_king"],
                "own_direct_line_pressure_value": own_lines["direct_line_pressure_value"],
                "opp_direct_line_pressure_value": opp_lines["direct_line_pressure_value"],
                "own_battery_to_king": own_lines["battery_to_king"],
                "opp_battery_to_king": opp_lines["battery_to_king"],
                "own_pinned_to_king_pieces": own_lines["pinned_to_king_pieces"],
                "opp_pinned_to_king_pieces": opp_lines["pinned_to_king_pieces"],
                "own_pinned_to_king_value": own_lines["pinned_to_king_value"],
                "opp_pinned_to_king_value": opp_lines["pinned_to_king_value"],
            }
        )

    if _fen_group_enabled(config, "phase_flags"):
        out.update(_phase_profile(board))

    if _fen_group_enabled(config, "move_safety"):
        own_safety = _move_safety_profile(board, side)
        opp_safety = _move_safety_profile(board, enemy)
        out.update(
            {
                "own_safe_moves": own_safety["safe_moves"],
                "opp_safe_moves": opp_safety["safe_moves"],
                "own_unsafe_moves": own_safety["unsafe_moves"],
                "opp_unsafe_moves": opp_safety["unsafe_moves"],
                "own_unsafe_move_ratio": own_safety["unsafe_move_ratio"],
                "opp_unsafe_move_ratio": opp_safety["unsafe_move_ratio"],
                "own_moves_leaving_hanging_piece": own_safety["moves_leaving_hanging_piece"],
                "opp_moves_leaving_hanging_piece": opp_safety["moves_leaving_hanging_piece"],
                "own_moves_leaving_hanging_queen": own_safety["moves_leaving_hanging_queen"],
                "opp_moves_leaving_hanging_queen": opp_safety["moves_leaving_hanging_queen"],
                "own_moves_leaving_hanging_rook": own_safety["moves_leaving_hanging_rook"],
                "opp_moves_leaving_hanging_rook": opp_safety["moves_leaving_hanging_rook"],
                "own_moves_allowing_check": own_safety["moves_allowing_check"],
                "opp_moves_allowing_check": opp_safety["moves_allowing_check"],
                "own_moves_allowing_high_capture": own_safety["moves_allowing_high_capture"],
                "opp_moves_allowing_high_capture": opp_safety["moves_allowing_high_capture"],
                "own_moves_allowing_fork": own_safety["moves_allowing_fork"],
                "opp_moves_allowing_fork": opp_safety["moves_allowing_fork"],
                "own_avg_resulting_hanging_value": own_safety["avg_resulting_hanging_value"],
                "opp_avg_resulting_hanging_value": opp_safety["avg_resulting_hanging_value"],
                "own_max_resulting_hanging_value": own_safety["max_resulting_hanging_value"],
                "opp_max_resulting_hanging_value": opp_safety["max_resulting_hanging_value"],
                "own_min_resulting_hanging_value": own_safety["min_resulting_hanging_value"],
                "opp_min_resulting_hanging_value": opp_safety["min_resulting_hanging_value"],
            }
        )

    if _fen_group_enabled(config, "game_progress", "move_progress"):
        out.update(
            {
                "fullmove_number_feature": board.fullmove_number,
                "ply_from_fen_feature": board.ply(),
                "halfmove_clock_feature": board.halfmove_clock,
            }
        )

    if board.is_check():
        # Comparisons/boolean conversions must not turn unavailable profiles into zero.
        for name in (
            "opp_has_mate_in_one", "own_moves_stopping_all_mate_in_one",
            "own_only_move_stops_mate_in_one", "opp_moves_stopping_all_mate_in_one",
            "opp_only_move_stops_mate_in_one",
        ):
            if name in out:
                out[name] = np.nan
        if "opp_in_check" in out:
            out["opp_in_check"] = 0
    return out


def fen_feature_group_columns(group_names) -> dict[str, list[str]]:
    """Return the stable raw output columns produced by each FEN group."""
    return {
        group_name: list(extract_fen_features(chess.STARTING_FEN, {group_name: True}))
        for group_name in group_names
    }
