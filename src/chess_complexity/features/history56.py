"""Game-local history, using only boards already visible before the prediction."""
from collections import Counter, deque
from dataclasses import dataclass
from math import nan
from statistics import fmean

import chess

from chess_complexity.features.fen import PIECE_VALUES, _capture_value, _legal_exchange_gain

GROUPS = {k: v.split() for k, v in {
    "T": """last_move_capture last_move_check last_move_promotion last_move_castling
        last_move_capture_value last_move_piece_type last_move_distance last_move_retreat
        last_move_created_threats last_move_opened_lines""",
    "U": """mobility_change material_balance_change king_danger_change hanging_material_change
        threatened_material_change defensive_dependency_change safe_move_count_change
        plausible_move_count_change newly_attacked_pieces newly_pinned_pieces
        newly_available_tactics attack_map_change""",
    "V": """recapture_available recapture_count best_recapture_see sole_recapture
        unsafe_recapture_available consecutive_captures same_square_exchange_length
        non_recapture_safe_alternatives""",
    "W": """recent_capture_count recent_check_count recent_forcing_move_count
        recent_material_turnover recent_mean_legal_moves recent_mean_safe_moves
        recent_mean_tactical_risk recent_max_tactical_risk recent_mean_defensive_load consecutive_high_complexity_positions""",
    "X": """previous_position_occurrences recent_position_similarity unchanged_piece_fraction
        repeated_piece_moves recent_move_reversals persistent_threat_count new_threat_ratio
        persistent_defensive_obligations""",
    "Y": """previously_moved_piece_attacked previously_moved_piece_captured
        previous_threat_neutralized previous_threat_ignored opponent_created_counterthreat
        previous_attack_line_blocked previous_defender_removed forced_relocation_of_previous_piece""",
}.items()}
COLUMNS = sum(GROUPS.values(), [])


def val(b, s):
    return PIECE_VALUES.get(b.piece_type_at(s), 0)


def edges(b, c, friendly=False):
    targets = b.occupied_co[c if friendly else not c] & ~b.kings
    return {(s, t) for s in chess.scan_forward(b.occupied_co[c])
            for t in chess.scan_forward(b.attacks_mask(s) & targets)}


def sliders(b, c):
    return {s: b.attacks_mask(s) for s in chess.scan_forward(
        b.occupied_co[c] & (b.bishops | b.rooks | b.queens))}


def snapshot(b, c):
    """Fixed perspective even when comparing against the opponent's turn."""
    attacked = edges(b, not c)
    targets = {t for s, t in attacked}
    sole = set()
    hanging = 0
    for t in targets:
        defenders = b.attackers_mask(c, t)
        if not defenders:
            hanging += val(b, t)
        elif defenders.bit_count() == 1:
            sole.add((chess.lsb(defenders), t))
    king = b.king(c)
    danger = sum(b.attackers_mask(not c, t).bit_count()
                 for t in chess.scan_forward(chess.BB_KING_ATTACKS[king] | 1 << king))
    pinned = {s for s in chess.scan_forward(b.occupied_co[c] & ~b.kings) if b.is_pinned(c, s)}
    maps = []
    for side in (c, not c):
        mask = 0
        for s in chess.scan_forward(b.occupied_co[side]):
            mask |= b.attacks_mask(s)
        maps.append(mask)
    return dict(attacked=attacked, targets=targets, sole=sole, hanging=hanging,
                threat=sum(val(b, t) for t in targets), danger=danger, pinned=pinned, maps=maps)


def choices(b, c):
    """Quick proxy: material exposed on destination less immediate gain."""
    if b.turn != c:
        if b.is_check():
            return None
        b = b.copy(stack=False)
        b.turn = c
        b.ep_square = None
    safe, plausible, tactical, risks = set(), set(), set(), []
    for m in list(b.legal_moves):
        gain = _capture_value(b, m)
        b.push(m)
        s = m.to_square
        attackers = b.attackers_mask(not c, s)
        exposure = 0
        if attackers:
            cheapest = min(PIECE_VALUES.get(b.piece_type_at(t), 10)
                           for t in chess.scan_forward(attackers))
            exposure = val(b, s) - (cheapest if b.is_attacked_by(c, s) else 0)
        risk = max(0, exposure-gain)
        risks.append(risk)
        fork = (b.attacks_mask(s) & b.occupied_co[not c] & ~b.pawns).bit_count() >= 2
        if b.is_check() or fork or m.promotion:
            tactical.add(m)
        if not risk:
            safe.add(m)
            if gain or m in tactical or (1 << s) & chess.BB_CENTER:
                plausible.add(m)
        b.pop()
    return dict(n=len(risks), safe=safe, plausible=plausible, tactics=tactical,
                avg=fmean(risks) if risks else 0, peak=max(risks, default=0))


@dataclass
class Step:
    board: chess.Board
    move: chess.Move
    gain: int
    check: bool
    forcing: bool
    options: dict
    load: int
    repeated: bool
    reversal: bool


def changes(old, new, options, prev):
    c = new.turn
    m = prev.move
    a, d = snapshot(old, c), snapshot(new, c)
    prior = choices(old, c)
    before, after = sliders(old, not c), sliders(new, not c)
    opened = sum(bool(after[s] & ~before[s]) for s in before.keys() & after.keys())
    created = d["attacked"] - a["attacked"]
    delta = chess.square_rank(m.to_square)-chess.square_rank(m.from_square)
    t = [prev.gain > 0, prev.check, bool(m.promotion), old.is_castling(m), prev.gain,
         old.piece_type_at(m.from_square), chess.square_distance(m.from_square, m.to_square),
         delta < 0 if old.turn else delta > 0, len(created), opened]
    u = [options["n"]-prior["n"] if prior else nan,
         -prev.gain-(PIECE_VALUES[m.promotion]-1 if m.promotion else 0),
         d["danger"]-a["danger"], d["hanging"]-a["hanging"], d["threat"]-a["threat"],
         len(d["sole"])-len(a["sole"]),
         len(options["safe"])-len(prior["safe"]) if prior else nan,
         len(options["plausible"])-len(prior["plausible"]) if prior else nan,
         len(d["targets"]-a["targets"]), len(d["pinned"]-a["pinned"]),
         len(options["tactics"]-prior["tactics"]) if prior else nan,
         sum((x ^ y).bit_count() for x, y in zip(d["maps"], a["maps"]))]
    return t, u, a, d


def disruption(own, reply, now, options):
    c = now.turn
    origin, middle = own.board, reply.board
    square = own.move.to_square
    removed = now.color_at(square) != c
    created = edges(middle, c)-edges(origin, c)
    surviving = edges(now, c)
    defended = edges(middle, c, True)-edges(origin, c, True)
    new_enemy_attacks = edges(now, not c)-edges(middle, not c)
    blocked = any(now.color_at(s) == c and now.color_at(t) == (not c)
                  and chess.between(s, t) & now.occupied for s, t in created-surviving)
    attacked = not removed and now.is_attacked_by(not c, square)
    # Require a safe escape, and every alternative leaves the piece en prise.
    forced = False
    if attacked and now.piece_type_at(square) != chess.KING and any(m.from_square == square for m in options["safe"]):
        forced = True
        for m in list(now.legal_moves):
            if m.from_square == square:
                continue
            now.push(m)
            wins = any(_legal_exchange_gain(now, r) > 0
                       for r in now.generate_legal_captures(to_mask=1 << square))
            now.pop()
            if not wins:
                forced = False
                break
    return [attacked, removed, bool(created-surviving), bool(created & surviving),
            bool(created and new_enemy_attacks), blocked,
            any(now.color_at(s) != c for s, _ in defended), forced]


def history(rows, wanted):
    """Rows are consecutive (ply, pre_fen, move_uci, post_fen) for one game."""
    history7 = deque(maxlen=7)
    positions = Counter()
    captures = exchange = streak = 0
    prior_square = None
    first_ply, _, first_uci, post = rows[0]
    first = chess.Move.from_uci(first_uci)
    b = chess.Board(post)
    for ply, fen, uci, post in rows[1:]:
        if ply != first_ply+1 or chess.Board(fen).fen() != b.fen():
            raise ValueError(f"History gap at ply {ply}")
        first_ply = ply
        c = b.turn
        key = tuple(b.fen().split()[:4])
        options = choices(b, c)
        load = len(snapshot(b, c)["sole"])
        if ply in wanted:
            t, u, v, w, x, y = ([nan]*len(cols) for cols in GROUPS.values())
            x[0] = positions[key]
            if not history7:
                u0, v0 = first.from_square, first.to_square
                piece = chess.PAWN if first.promotion else b.piece_type_at(v0)
                castle = piece == chess.KING and chess.square_distance(u0, v0) == 2
                t[1:4] = [b.is_check(), bool(first.promotion), castle]
                t[5:8] = [piece, chess.square_distance(u0, v0),
                          (v0//8-u0//8)*(1 if c else -1) > 0]
                t[0] = u0 % 8 != v0 % 8 if piece == chess.PAWN else b.halfmove_clock == 0
                if not t[0]:
                    t[4] = 0
            if history7:
                prev = history7[-1]
                old = prev.board
                t, u, a, d = changes(old, b, options, prev)
                recaps = [r for r in b.generate_legal_captures()
                          if prev.gain and r.to_square == prev.move.to_square]
                gains = [_legal_exchange_gain(b, r) for r in recaps]
                v = [bool(recaps), len(recaps), max(gains, default=nan), len(recaps) == 1,
                     any(g < 0 for g in gains), captures, exchange,
                     len(options["safe"].difference(recaps))]
                pieces = set(b.piece_map().items())
                boards = [set(h.board.piece_map().items()) for h in history7]
                x = [positions[key], fmean(len(pieces & p)/len(pieces | p) for p in boards),
                     len(pieces.intersection(*boards))/len(pieces),
                     sum(h.repeated for h in history7) if len(history7) >= 2 else nan,
                     sum(h.reversal for h in history7) if len(history7) >= 2 else nan,
                     len(d["attacked"] & a["attacked"]),
                     len(d["attacked"]-a["attacked"])/max(1, len(d["attacked"])),
                     len(d["sole"] & a["sole"])]
                w = [sum(h.gain > 0 for h in history7), sum(h.check for h in history7),
                     sum(h.forcing for h in history7), sum(h.gain for h in history7),
                     fmean(h.options["n"] for h in history7),
                     fmean(len(h.options["safe"]) for h in history7),
                     fmean(h.options["avg"] for h in history7),
                     max(h.options["peak"] for h in history7), fmean(h.load for h in history7), streak]
                if len(history7) >= 2:
                    y = disruption(history7[-2], prev, b, options)
            yield ply, len(history7), [*t, *u, *v, *w, *x, *y]
        positions[key] += 1
        m = b.parse_uci(uci)
        gain = _capture_value(b, m)
        after = b.copy(stack=False)
        after.push(m)
        if after.fen() != chess.Board(post).fen():
            raise ValueError(f"Illegal board transition at {ply}")
        captures = captures+1 if gain else 0
        exchange = (exchange+1 if prior_square == m.to_square else 1) if gain else 0
        prior_square = m.to_square if gain else None
        streak = streak+1 if options["n"] >= 10 and len(options["safe"])*2 < options["n"] else 0
        previous_own = history7[-2].move if len(history7) >= 2 else first
        repeated = bool(history7) and previous_own.to_square == m.from_square
        reversal = repeated and previous_own.from_square == m.to_square
        check = after.is_check()
        forcing = check or gain > 0 or bool(m.promotion)
        history7.append(Step(b, m, gain, check, forcing, options, load, repeated, reversal))
        b = after
