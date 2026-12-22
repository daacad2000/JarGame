"""Feature extraction, evaluation, and alpha-beta search for JarGame.

Pure Python stdlib so it runs both locally (bundled Python) and in Colab,
and ports cleanly to pure Dart for on-device play with zero ML plugins.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from jar_game_sim import (
    BOARD_SIZE,
    DIRECTIONS,
    EMPTY,
    PHASE_MOVEMENT,
    PHASE_PLACEMENT,
    PIECES_PER_PLAYER,
    PLAYER_O,
    PLAYER_X,
    Action,
    JarGameSim,
    is_valid_pos,
    opponent_of,
)

# 14 compact, high-signal features from `player`'s perspective.
FEATURE_NAMES: Tuple[str, ...] = (
    "material_diff",          # (my_pieces - opp_pieces) / 12
    "mobility_diff",          # (my_legal_moves - opp_legal_moves) / 16
    "my_capture_threats",     # count of legal moves that capture >= 1 now / 6
    "opp_capture_threats",    # count of opponent moves that capture >= 1 now / 6
    "my_liberties_diff",      # (sum my piece empty neighbors - opp) / 24
    "my_zero_lib_pieces",     # my trapped pieces (0 empty neighbors) / 6
    "opp_zero_lib_pieces",    # opp trapped pieces (0 empty neighbors) / 6
    "my_adj_friendly",        # friendly orthogonal pairs / 16
    "opp_adj_friendly",       # enemy orthogonal pairs / 16
    "center_diff",            # (my center (2,2) - opp center)
    "edge_diff",              # (my edge pieces - opp edge pieces) / 12
    "corner_diff",            # (my corner pieces - opp corner pieces) / 4
    "is_movement_phase",      # 1.0 in Phase 2, 0.0 in Phase 1
    "turn_advantage",         # +1.0 if player == current_player else -1.0
)

NUM_FEATURES = len(FEATURE_NAMES)


def _count_captures_at(board: List[int], row: int, col: int, player: int) -> int:
    opp = opponent_of(player)
    caps = 0
    for dr, dc in DIRECTIONS:
        nr, nc = row + dr, col + dc
        fnr, fnc = row + 2 * dr, col + 2 * dc
        if is_valid_pos(nr, nc) and is_valid_pos(fnr, fnc):
            if board[nr * BOARD_SIZE + nc] == opp and board[fnr * BOARD_SIZE + fnc] == player:
                caps += 1
    return caps


def extract_features(sim: JarGameSim, player: int) -> List[float]:
    """Compute the 14 normalized features from `player`'s perspective."""
    opp = opponent_of(player)
    b = sim.board

    my_pieces = 0
    opp_pieces = 0
    my_moves = 0
    opp_moves = 0
    my_cap_threats = 0
    opp_cap_threats = 0
    my_zero_lib = 0
    opp_zero_lib = 0
    my_adj = 0
    opp_adj = 0
    center_diff = 0.0
    edge_diff = 0.0
    corner_diff = 0.0

    for r in range(BOARD_SIZE):
        row_off = r * BOARD_SIZE
        for c in range(BOARD_SIZE):
            p = b[row_off + c]
            if p == EMPTY:
                continue

            is_me = p == player
            sign = 1.0 if is_me else -1.0

            if is_me:
                my_pieces += 1
            else:
                opp_pieces += 1

            # Position geometry
            if r == 2 and c == 2:
                center_diff += sign
            is_edge = r == 0 or r == 4 or c == 0 or c == 4
            if is_edge:
                edge_diff += sign
                if (r == 0 or r == 4) and (c == 0 or c == 4):
                    corner_diff += sign

            # Orthogonal neighbors: liberties, friendly adjacency, capture threats
            libs = 0
            for dr, dc in DIRECTIONS:
                nr, nc = r + dr, c + dc
                if not is_valid_pos(nr, nc):
                    continue
                np = b[nr * BOARD_SIZE + nc]
                if np == EMPTY:
                    libs += 1
                    # Simulate sliding p -> (nr, nc) for capture threat count
                    b[nr * BOARD_SIZE + nc] = p
                    b[row_off + c] = EMPTY
                    if _count_captures_at(b, nr, nc, p) > 0:
                        if is_me:
                            my_cap_threats += 1
                        else:
                            opp_cap_threats += 1
                    b[row_off + c] = p
                    b[nr * BOARD_SIZE + nc] = EMPTY
                elif np == p and (dr > 0 or dc > 0):
                    # Count each friendly edge once
                    if is_me:
                        my_adj += 1
                    else:
                        opp_adj += 1

            if is_me:
                my_moves += libs
                if libs == 0:
                    my_zero_lib += 1
            else:
                opp_moves += libs
                if libs == 0:
                    opp_zero_lib += 1

    # During placement, material difference uses pieces remaining + placed (always 0 initially)
    if sim.phase == PHASE_MOVEMENT:
        my_rem = PIECES_PER_PLAYER - (sim.o_captured_count if player == PLAYER_X else sim.x_captured_count)
        opp_rem = PIECES_PER_PLAYER - (sim.x_captured_count if player == PLAYER_X else sim.o_captured_count)
        mat_diff = (my_rem - opp_rem) / 12.0
    else:
        mat_diff = (my_pieces - opp_pieces) / 12.0

    return [
        mat_diff,
        (my_moves - opp_moves) / 16.0,
        my_cap_threats / 6.0,
        opp_cap_threats / 6.0,
        (my_moves - opp_moves) / 24.0,
        my_zero_lib / 6.0,
        opp_zero_lib / 6.0,
        my_adj / 16.0,
        opp_adj / 16.0,
        center_diff,
        edge_diff / 12.0,
        corner_diff / 4.0,
        1.0 if sim.phase == PHASE_MOVEMENT else 0.0,
        1.0 if sim.current_player == player else -1.0,
    ]


class LinearEvaluator:
    """Simple dot-product evaluator: score = sum(w[i] * feat[i])."""

    def __init__(self, weights: Sequence[float]) -> None:
        if len(weights) != NUM_FEATURES:
            raise ValueError(f"Expected {NUM_FEATURES} weights, got {len(weights)}")
        self.weights: List[float] = [float(w) for w in weights]

    def evaluate(self, sim: JarGameSim, perspective: int) -> float:
        if sim.is_game_over:
            return sim.outcome_for(perspective) * 1000.0
        feats = extract_features(sim, perspective)
        total = 0.0
        for w, f in zip(self.weights, feats):
            total += w * f
        return total

    def to_dict(self) -> Dict:
        return {
            "type": "linear",
            "feature_names": list(FEATURE_NAMES),
            "weights": list(self.weights),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "LinearEvaluator":
        return cls(data["weights"])

    @classmethod
    def default_heuristic(cls) -> "LinearEvaluator":
        return cls([
            6.0,   # material_diff
            1.5,   # mobility_diff
            2.0,   # my_capture_threats
            -2.2,  # opp_capture_threats
            0.6,   # my_liberties_diff
            -1.0,  # my_zero_lib_pieces
            1.0,   # opp_zero_lib_pieces
            0.8,   # my_adj_friendly
            -0.8,  # opp_adj_friendly
            -0.6,  # center_diff (edges > center per original JarGame note)
            0.7,   # edge_diff
            0.4,   # corner_diff
            0.0,   # is_movement_phase
            0.3,   # turn_advantage
        ])

    def mutated(self, rng: random.Random, sigma: float) -> "LinearEvaluator":
        return LinearEvaluator([w + rng.gauss(0.0, sigma) for w in self.weights])


def _move_order_key(sim: JarGameSim, action: Action) -> float:
    """Fast heuristic ordering so alpha-beta prunes aggressively."""
    if len(action) == 2:
        r, c = action
        # Prefer edges/corners and squares adjacent to existing pieces
        score = 0.0
        if r == 0 or r == 4 or c == 0 or c == 4:
            score += 1.0
        if r == 2 and c == 2:
            score -= 1.5
        b = sim.board
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if is_valid_pos(nr, nc) and b[nr * BOARD_SIZE + nc] != EMPTY:
                score += 0.5
        return score

    # Movement: strongly prioritize immediate captures
    fr, fc, tr, tc = action
    if sim._will_move_capture(fr, fc, tr, tc):
        return 100.0
    return 0.0


def alphabeta_score(
    sim: JarGameSim,
    depth: int,
    alpha: float,
    beta: float,
    root_player: int,
    evaluator: LinearEvaluator,
) -> float:
    if sim.is_game_over:
        return sim.outcome_for(root_player) * 1000.0
    if depth <= 0:
        return evaluator.evaluate(sim, root_player)

    legal = sim.get_legal_actions()
    if not legal:
        return evaluator.evaluate(sim, root_player)

    # Order moves descending
    if depth >= 2 and len(legal) > 1:
        legal.sort(key=lambda a: _move_order_key(sim, a), reverse=True)

    maximizing = sim.current_player == root_player
    if maximizing:
        value = -math.inf
        for action in legal:
            child = sim.clone()
            child.step(action)
            # Don't consume full depth during mandatory chain continuation
            next_depth = depth if child.is_chain_capturing else depth - 1
            score = alphabeta_score(child, next_depth, alpha, beta, root_player, evaluator)
            if score > value:
                value = score
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return value

    value = math.inf
    for action in legal:
        child = sim.clone()
        child.step(action)
        next_depth = depth if child.is_chain_capturing else depth - 1
        score = alphabeta_score(child, next_depth, alpha, beta, root_player, evaluator)
        if score < value:
            value = score
        if value < beta:
            beta = value
        if beta <= alpha:
            break
    return value


def choose_best_action(
    sim: JarGameSim,
    evaluator: LinearEvaluator,
    depth: int = 1,
    rng: Optional[random.Random] = None,
    noise_eps: float = 0.0,
) -> Action:
    legal = sim.get_legal_actions()
    if not legal:
        raise ValueError("No legal actions available.")
    if len(legal) == 1:
        return legal[0]

    # Sample up to 10 candidates during placement at depth >= 2 for speed
    if sim.phase == PHASE_PLACEMENT and depth >= 2 and len(legal) > 10:
        legal.sort(key=lambda a: _move_order_key(sim, a), reverse=True)
        candidates = legal[:10]
    else:
        candidates = legal

    root_player = sim.current_player
    best_action = candidates[0]
    best_score = -math.inf

    for action in candidates:
        child = sim.clone()
        child.step(action)
        next_depth = depth if child.is_chain_capturing else depth - 1
        score = alphabeta_score(child, next_depth, -math.inf, math.inf, root_player, evaluator)
        if rng is not None and noise_eps > 0.0:
            score += rng.uniform(-noise_eps, noise_eps)
        if score > best_score:
            best_score = score
            best_action = action

    return best_action


def play_match(
    eval_x: Optional[LinearEvaluator],
    eval_o: Optional[LinearEvaluator],
    depth_x: int = 1,
    depth_o: int = 1,
    max_plies: int = 300,
    seed: int = 0,
    random_opening_plies: int = 4,
    noise_eps: float = 0.05,
) -> Tuple[float, int]:
    """Play one game. Returns (outcome_for_X in {-1, 0, +1}, plies_played)."""
    rng = random.Random(seed)
    sim = JarGameSim()
    plies = 0

    for _ in range(max_plies):
        if sim.is_game_over:
            break
        legal = sim.get_legal_actions()
        if not legal:
            break

        if plies < random_opening_plies:
            action = rng.choice(legal)
        elif sim.current_player == PLAYER_X:
            action = (
                rng.choice(legal)
                if eval_x is None
                else choose_best_action(sim, eval_x, depth=depth_x, rng=rng, noise_eps=noise_eps)
            )
        else:
            action = (
                rng.choice(legal)
                if eval_o is None
                else choose_best_action(sim, eval_o, depth=depth_o, rng=rng, noise_eps=noise_eps)
            )

        sim.step(action)
        plies += 1

    if sim.is_game_over:
        return sim.outcome_for(PLAYER_X), plies

    # Adjudicate max-ply cutoff by material balance
    x_rem = PIECES_PER_PLAYER - sim.o_captured_count
    o_rem = PIECES_PER_PLAYER - sim.x_captured_count
    if x_rem > o_rem:
        return 1.0, plies
    if o_rem > x_rem:
        return -1.0, plies
    return 0.0, plies
