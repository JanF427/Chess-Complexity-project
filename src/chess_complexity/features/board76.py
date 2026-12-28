"""Side-to-move FEN descriptors. All tactical estimates are bounded heuristics."""
from collections import Counter
from itertools import islice

import chess
import numpy as np

from chess_complexity.features.fen import (
    PIECE_VALUES, _capture_value, _legal_exchange_gain, _promotion_material_gain,
)

GROUPS = {
    "L": """moves_gaining_mobility max_mobility_gain moves_improving_centralization
        development_moves moves_attacking_higher_value_piece moves_creating_multiple_attacks
        moves_rescuing_threatened_piece moves_with_tempo moves_creating_promotion_threat
        moves_increasing_king_pressure moves_opening_attack_lines moves_combining_attractive_traits""",
    "M": """max_defender_load defender_load_concentration defensive_dependency_chain_length
        pinned_sole_defenders immobile_sole_defenders moves_abandoning_defense
        moves_breaking_defense_chain max_abandoned_material_value mean_abandoned_material_value
        defensive_dependency_density""",
    "N": """captures_with_hidden_material_loss max_capture_illusion mean_capture_illusion
        checks_exposing_own_king attacks_abandoning_defense captures_opening_enemy_lines
        moves_allowing_counterattack moves_allowing_intermediate_check
        moves_allowing_intermediate_capture apparently_safe_moves_allowing_tactics
        attractive_moves_with_tactical_risk deceptive_move_ratio""",
    "O": """safe_retreat_moves only_safe_move_is_retreat only_safe_move_is_quiet
        only_safe_move_is_king_move only_safe_move_is_defensive safe_moves_reducing_mobility
        safe_moves_abandoning_center unsafe_natural_alternatives""",
    "P": """immediate_loss_moves delayed_loss_moves hidden_loss_ratio max_hidden_material_loss
        mean_hidden_material_loss moves_allowing_forcing_sequence moves_allowing_check_capture_sequence
        moves_allowing_deflection moves_allowing_discovered_counterattack tactical_evaluation_instability""",
    "Q": """plausible_move_count plausible_safe_move_count plausible_unsafe_move_count
        move_attractiveness_entropy attractiveness_best_second_gap attractiveness_concentration
        attractiveness_risk_correlation most_attractive_move_risk""",
    "R": """estimated_human_top1_probability estimated_human_top3_mass estimated_human_entropy
        estimated_human_effective_moves estimated_human_top1_top2_gap estimated_human_unsafe_mass
        estimated_human_capture_mass estimated_human_counterintuitive_mass""",
    "S": """estimated_expected_cpl estimated_cpl_std estimated_top1_cpl estimated_p_accurate
        estimated_p_inaccuracy estimated_p_mistake estimated_p_blunder estimated_p_severe_blunder""",
}
GROUPS = {k: v.split() for k, v in GROUPS.items()}
HAND = sum((GROUPS[k] for k in "LMNOPQ"), [])
MOVE = """piece from_file from_rank to_file to_rank distance capture gain check promotion
    castle mobility center development higher attacks threat rescue tempo promotion_threat
    pressure opened traits abandoned exposed enemy_open counter intercheck intercapture
    retreat quiet defensive see immediate delayed sequence check_capture deflection discovered
    risk appeal material legal_count in_check""".split()


def value(b, s):
    return PIECE_VALUES.get(b.piece_type_at(s), 0)


def pressure(b, c):
    king = b.king(not c)
    return sum(b.attackers_mask(c, s).bit_count()
               for s in chess.scan_forward(chess.BB_KING_ATTACKS[king] | 1 << king))


def lines(b, c):
    sliders = (b.bishops | b.rooks | b.queens) & b.occupied_co[c]
    return {s: b.attacks_mask(s) & b.occupied_co[not c] for s in chess.scan_forward(sliders)}


def opened(before, b, c, origin):
    return any(s != origin and b.attacks_mask(s) & b.occupied_co[not c] & ~old
               for s, old in before.items() if b.color_at(s) == c)


def dependencies(b, c):
    result = {}
    for s in chess.scan_forward(b.occupied_co[c] & ~b.kings):
        defenders = b.attackers_mask(c, s)
        if defenders.bit_count() == 1 and b.is_attacked_by(not c, s):
            result[s] = chess.lsb(defenders)
    return result


def chain(graph, s):
    seen = set()
    while s in graph and s not in seen:
        seen.add(s)
        s = graph[s]
    return len(seen)


def center(s):
    return abs(2*chess.square_file(s)-7) + abs(2*chess.square_rank(s)-7)


def follow_check(after, escapes, defended):
    """For a forcing check, minimize the checking side's next capture over all evasions."""
    losses, diverted = [], []
    for escape in escapes:
        cost = _capture_value(after, escape)
        cost += _promotion_material_gain(escape)
        after.push(escape)
        options = [(_legal_exchange_gain(after, m), m.to_square)
                   for m in after.generate_legal_captures()]
        gain, target = max(options, default=(0, -1))
        losses.append(-100 if after.is_checkmate() else max(0, gain)-cost)
        diverted.append(defended.get(target) == escape.from_square and gain > cost)
        after.pop()
    return min(losses), all(diverted)


def consequences(b, move, gain, threat):
    # b is the child. Extend every check with one through four legal evasions.
    direct = delayed = 0
    next_capture = False
    check = elsewhere = discovered = deflection = sequence = False
    defended = None
    enemy_lines = lines(b, b.turn)
    blockers = [b.attacks_mask(s) & b.occupied_co[b.turn] for s in enemy_lines]
    for r in b.legal_moves:
        capture = b.is_capture(r)
        checking = b.gives_check(r)
        if not (capture or checking or r.promotion):
            if not discovered and any(mask & (1 << r.from_square) for mask in blockers):
                child = b.copy(stack=False)
                child.push(r)
                discovered |= opened(enemy_lines, child, b.turn, r.from_square)
            continue
        if r.promotion and not capture:
            direct = max(direct, _promotion_material_gain(r))
        if capture:
            profit = _legal_exchange_gain(b, r)
            direct = max(direct, profit)
            elsewhere |= profit > 0 and r.to_square != move.to_square
        if checking:
            check |= r.to_square != move.to_square
        child = b.copy(stack=False)
        child.push(r)
        discovered |= opened(enemy_lines, child, b.turn, r.from_square)
        if checking:
            escapes = list(islice(child.legal_moves, 5))
            if not escapes:
                direct = 100
            elif len(escapes) <= 4:
                if defended is None:
                    defended = dependencies(b, not b.turn)
                loss, diverted = follow_check(child, escapes, defended)
                sequence |= loss > 0 or len(escapes) == 1
                next_capture |= loss > 0
                bonus = _capture_value(b, r) + _promotion_material_gain(r)
                delayed = max(delayed, loss + bonus)
                deflection |= diverted
    shallow = max(0, direct-gain) if direct != 100 else 100
    deep = max(shallow, delayed-gain)
    return (direct > threat > 0, check, elsewhere, shallow, deep-shallow,
            sequence, next_capture, deflection, discovered, deep)


def describe(fen):
    b = chess.Board(fen)
    c = b.turn
    moves = sorted(b.legal_moves, key=chess.Move.uci)
    if not b.is_valid() or not moves:
        raise ValueError(f"Invalid or terminal pre-FEN: {fen}")
    deps = dependencies(b, c)
    load = Counter(deps.values())
    mobile = {m.from_square for m in moves}
    own, enemy = lines(b, c), lines(b, not c)
    attack, danger = pressure(b, c), pressure(b, not c)
    material = sum(value(b, s) for s in chess.scan_forward(b.occupied))
    mobility_before = Counter(m.from_square for m in moves)
    rows = []
    for m in moves:
        u, v = m.from_square, m.to_square
        piece = b.piece_type_at(u)
        capture = b.is_capture(m)
        gain = (_capture_value(b, m) if capture else 0) + _promotion_material_gain(m)
        see = _legal_exchange_gain(b, m) if capture else 0
        a = b.copy(stack=False)
        a.push(m)
        check = a.is_check()
        attacks = a.attacks_mask(v)
        targets = attacks & a.occupied_co[not c] & ~b.attacks_mask(u) & ~a.kings
        threat = max((value(a, t) for t in chess.scan_forward(targets)), default=0)
        higher = piece != chess.KING and threat > value(a, v)
        hypothetical = a.copy(stack=False)
        hypothetical.turn = c
        hypothetical.ep_square = None
        mobility = sum(1 for _ in hypothetical.generate_legal_moves(from_mask=1 << v)) - mobility_before[u]
        central = center(u)-center(v)
        develop = piece in (2, 3) and chess.square_rank(u) == (0 if c else 7) and chess.square_rank(v) != chess.square_rank(u)
        rescue = b.is_attacked_by(not c, u) and not a.is_attacked_by(not c, v)
        tempo = threat > 0 and (mobility > 0 or central > 0 or develop)
        promote = piece == 1 and chess.square_rank(v) == (6 if c else 1)
        pressure_gain = pressure(a, c)-attack
        expose = pressure(a, not c)-danger
        opens = opened(own, a, c, u)
        enemy_opens = opened(enemy, a, not c, -1)
        abandoned = [t for t in deps if t != u and a.color_at(t) == c
                     and a.is_attacked_by(not c, t) and not a.is_attacked_by(c, t)]
        retreat = (chess.square_rank(v)-chess.square_rank(u))*(1 if c else -1) < 0
        defensive = rescue or any(not a.is_attacked_by(not c, t) or
                                   a.attackers_mask(c, t).bit_count() > 1 for t in deps if t != u)
        traits = sum((capture, check, mobility > 0, central > 0, develop, higher,
                      targets.bit_count() >= 2, rescue, tempo, promote, pressure_gain > 0,
                      opens, bool(m.promotion), b.is_castling(m)))
        appeal = traits + min(3, gain)/3
        counter, inter, other, immediate, delayed, seq, check_capture, divert, disc, risk = consequences(
            a, m, gain, threat)
        rows.append([piece, u%8, u//8, v%8, v//8, chess.square_distance(u, v), capture,
                     gain, check, m.promotion or 0, b.is_castling(m), mobility, central,
                     develop, higher, targets.bit_count(), threat, rescue, tempo, promote,
                     pressure_gain, opens, traits, sum(value(b, t) for t in abandoned),
                     expose, enemy_opens, counter, inter, other, retreat, not capture and not check,
                     defensive, see, immediate, delayed, seq, check_capture, divert, disc,
                     risk, appeal, material, len(moves), b.is_check()])
        rows[-1].append(len(abandoned))
    matrix = np.asarray(rows, dtype=np.float32)
    x = dict(zip(MOVE, matrix[:, :-1].T, strict=True))
    count = np.count_nonzero
    cap, check, risk = x["capture"] > 0, x["check"] > 0, x["risk"]
    mob, central, lost = x["mobility"], x["center"], x["abandoned"]
    safe = risk == 0
    unique = count(safe) == 1
    appeal = x["appeal"]
    plausible = appeal >= 1.5
    unsafe = plausible & ~safe
    illusion = np.maximum(0, x["gain"][cap]-x["see"][cap])
    hidden = x["delayed"]
    p = np.exp(appeal.astype(float)-appeal.max())
    p /= p.sum()
    ranked = sorted(appeal, reverse=True)
    total = max(1, len(deps))
    vals = [
        count(mob > 0), max(mob), count(central > 0), count(x["development"]),
        count(x["higher"]), count(x["attacks"] >= 2), count(x["rescue"]), count(x["tempo"]),
        count(x["promotion_threat"]), count(x["pressure"] > 0), count(x["opened"]),
        count(x["traits"] >= 2),
        max(load.values(), default=0), sum((v/total)**2 for v in load.values()),
        max((chain(deps, t) for t in deps), default=0), sum(b.is_pinned(c, t) for t in load),
        len(load.keys()-mobile), count(lost), count(matrix[:, -1] >= 2), max(lost),
        lost.mean(), len(deps)/max(1, sum(value(b, t) for t in chess.scan_forward(b.occupied_co[c]))),
        count(cap & (x["see"] < 0)), illusion.max(initial=0), illusion.mean() if len(illusion) else 0,
        count(check & (x["exposed"] > 0)), count((x["threat"] > 0) & (lost > 0)),
        count(cap & (x["enemy_open"] > 0)), count(x["counter"]),
        count(cap & (x["intercheck"] > 0)), count(cap & (x["intercapture"] > 0)),
        count((x["immediate"] == 0) & (hidden > 0)), count((appeal >= 3) & ~safe), count(unsafe)/max(1, count(plausible)),
        count(safe & (x["retreat"] > 0)), unique and any(x["retreat"][safe]),
        unique and any(x["quiet"][safe]), unique and any(x["piece"][safe] == 6),
        unique and any(x["defensive"][safe]), count(safe & (mob < 0)), count(safe & (central < 0)),
        count(unsafe) if count(safe) <= 2 else 0,
        count(x["immediate"]), count(hidden), count(hidden)/max(1, count(risk)), max(hidden),
        hidden.mean(), count(x["sequence"]), count(x["check_capture"]), count(x["deflection"]),
        count(x["discovered"]), np.sqrt(np.mean(hidden**2)),
        count(plausible), count(plausible & safe), count(unsafe), -p@np.log(p),
        ranked[0]-ranked[1] if len(ranked)>1 else 0, p@p,
        np.corrcoef(appeal, risk)[0, 1] if np.ptp(appeal) and np.ptp(risk) else 0,
        risk[appeal == appeal.max()].mean(),
    ]
    return dict(zip(HAND, map(float, vals), strict=True)), [m.uci() for m in moves], matrix[:, :-1]
