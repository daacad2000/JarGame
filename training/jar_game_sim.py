"""Exact Python simulator for JarGame (mirrors lib/game_logic.dart).

Rules mirrored 1:1 from lib/game_logic.dart:
- 5x5 board.
- Phase 1 (Placement): Each player has 12 pieces and places 2 pieces per turn.
  When both players have placed all 12 pieces, the game transitions to Phase 2
  and switches the turn to the next player (X). Initial movement board state is
  recorded and blockade is checked immediately.
- Phase 2 (Movement): Move one own piece orthogonally 1 step to an empty square.
  Custodian capture: if moving to `to` places an enemy piece directly between
  `to` and another own piece along any orthogonal direction, the enemy piece is
  captured. Multiple simultaneous captures in one move are supported.
- Mandatory Chain Captures: If a move captures >= 1 piece and the moved piece has
  another legal capturing move from its new square, the turn continues and the
  player MUST keep capturing with that same piece (board history is NOT recorded
  until the chain ends).
- End Conditions (checked in this order):
  1. 3-fold repetition draw (key = 25-char board string + '|' + current player)
  2. Material depletion (0 pieces remaining)
  3. Blockade (current player has no legal orthogonal moves)

Zero external dependencies (pure Python stdlib) so it drops directly into Colab,
multiprocessing workers, PyTorch, or JAX pipelines.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

EMPTY = 0
PLAYER_X = 1
PLAYER_O = -1

PHASE_PLACEMENT = 0
PHASE_MOVEMENT = 1

BOARD_SIZE = 5
PIECES_PER_PLAYER = 12

DIRECTIONS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

# Action types:
# - Placement: (row, col)
# - Movement: (from_row, from_col, to_row, to_col)
PlacementAction = Tuple[int, int]
MovementAction = Tuple[int, int, int, int]
Action = Tuple[int, ...]


def opponent_of(player: int) -> int:
    return -player


def piece_to_char(piece: int) -> str:
    if piece == PLAYER_X:
        return "x"
    if piece == PLAYER_O:
        return "o"
    return "."


def is_valid_pos(row: int, col: int) -> bool:
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE


class JarGameSim:
    """Mutable state simulator matching lib/game_logic.dart behavior exactly."""

    __slots__ = (
        "board",
        "current_player",
        "phase",
        "x_pieces_to_place",
        "o_pieces_to_place",
        "moves_made_in_turn",
        "x_captured_count",
        "o_captured_count",
        "is_chain_capturing",
        "chain_pos",
        "is_game_over",
        "is_draw",
        "winner",
        "board_history",
    )

    def __init__(self) -> None:
        self.board: List[int] = [EMPTY] * (BOARD_SIZE * BOARD_SIZE)
        self.current_player: int = PLAYER_X
        self.phase: int = PHASE_PLACEMENT
        self.x_pieces_to_place: int = PIECES_PER_PLAYER
        self.o_pieces_to_place: int = PIECES_PER_PLAYER
        self.moves_made_in_turn: int = 0
        self.x_captured_count: int = 0
        self.o_captured_count: int = 0
        self.is_chain_capturing: bool = False
        self.chain_pos: Optional[Tuple[int, int]] = None
        self.is_game_over: bool = False
        self.is_draw: bool = False
        self.winner: Optional[int] = None
        self.board_history: Dict[str, int] = {}

    def reset(self) -> None:
        self.board = [EMPTY] * (BOARD_SIZE * BOARD_SIZE)
        self.current_player = PLAYER_X
        self.phase = PHASE_PLACEMENT
        self.x_pieces_to_place = PIECES_PER_PLAYER
        self.o_pieces_to_place = PIECES_PER_PLAYER
        self.moves_made_in_turn = 0
        self.x_captured_count = 0
        self.o_captured_count = 0
        self.is_chain_capturing = False
        self.chain_pos = None
        self.is_game_over = False
        self.is_draw = False
        self.winner = None
        self.board_history = {}

    def clone(self) -> "JarGameSim":
        c = JarGameSim.__new__(JarGameSim)
        c.board = self.board.copy()
        c.current_player = self.current_player
        c.phase = self.phase
        c.x_pieces_to_place = self.x_pieces_to_place
        c.o_pieces_to_place = self.o_pieces_to_place
        c.moves_made_in_turn = self.moves_made_in_turn
        c.x_captured_count = self.x_captured_count
        c.o_captured_count = self.o_captured_count
        c.is_chain_capturing = self.is_chain_capturing
        c.chain_pos = self.chain_pos
        c.is_game_over = self.is_game_over
        c.is_draw = self.is_draw
        c.winner = self.winner
        c.board_history = self.board_history.copy()
        return c

    def get_piece(self, row: int, col: int) -> int:
        if not is_valid_pos(row, col):
            return EMPTY
        return self.board[row * BOARD_SIZE + col]

    def get_board_hash(self) -> str:
        """Exact match to JarGame._getBoardHash() in lib/game_logic.dart."""
        chars = [piece_to_char(p) for p in self.board]
        return f"{''.join(chars)}|{piece_to_char(self.current_player)}"

    def get_legal_actions(self) -> List[Action]:
        if self.is_game_over:
            return []

        if self.phase == PHASE_PLACEMENT:
            return [
                (r, c)
                for r in range(BOARD_SIZE)
                for c in range(BOARD_SIZE)
                if self.board[r * BOARD_SIZE + c] == EMPTY
            ]

        # Phase 2: Movement
        if self.is_chain_capturing:
            assert self.chain_pos is not None
            fr, fc = self.chain_pos
            actions: List[Action] = []
            for dr, dc in DIRECTIONS:
                tr, tc = fr + dr, fc + dc
                if (
                    is_valid_pos(tr, tc)
                    and self.board[tr * BOARD_SIZE + tc] == EMPTY
                    and self._will_move_capture(fr, fc, tr, tc)
                ):
                    actions.append((fr, fc, tr, tc))
            return actions

        actions = []
        player = self.current_player
        b = self.board
        for r in range(BOARD_SIZE):
            row_off = r * BOARD_SIZE
            for c in range(BOARD_SIZE):
                if b[row_off + c] == player:
                    for dr, dc in DIRECTIONS:
                        tr, tc = r + dr, c + dc
                        if is_valid_pos(tr, tc) and b[tr * BOARD_SIZE + tc] == EMPTY:
                            actions.append((r, c, tr, tc))
        return actions

    def step(self, action: Action) -> Tuple[bool, int]:
        """Apply a legal action. Returns (game_over, captured_count).

        Raises ValueError if the game is already over or the action is illegal.
        """
        if self.is_game_over:
            raise ValueError("Cannot step: game is already over.")

        if self.phase == PHASE_PLACEMENT:
            if len(action) != 2:
                raise ValueError(f"Expected placement action (r, c), got {action}")
            r, c = action
            self._apply_placement(r, c)
            return self.is_game_over, 0

        if len(action) != 4:
            raise ValueError(
                f"Expected movement action (fr, fc, tr, tc), got {action}"
            )
        fr, fc, tr, tc = action
        captured = self._apply_movement(fr, fc, tr, tc)
        return self.is_game_over, captured

    def _apply_placement(self, row: int, col: int) -> None:
        if not is_valid_pos(row, col) or self.board[row * BOARD_SIZE + col] != EMPTY:
            raise ValueError(f"Illegal placement at ({row}, {col})")

        self.board[row * BOARD_SIZE + col] = self.current_player
        if self.current_player == PLAYER_X:
            self.x_pieces_to_place -= 1
        else:
            self.o_pieces_to_place -= 1

        # Transition to movement phase when both players have placed all pieces
        if self.x_pieces_to_place == 0 and self.o_pieces_to_place == 0:
            self.phase = PHASE_MOVEMENT
            self.moves_made_in_turn = 0
            self.current_player = opponent_of(self.current_player)
            self._record_board_state()
            self._check_game_over()
            return

        # 2 pieces per turn during placement
        self.moves_made_in_turn += 1
        if self.moves_made_in_turn >= 2:
            self.moves_made_in_turn = 0
            self.current_player = opponent_of(self.current_player)

    def _apply_movement(self, fr: int, fc: int, tr: int, tc: int) -> int:
        if not (is_valid_pos(fr, fc) and is_valid_pos(tr, tc)):
            raise ValueError(f"Move out of bounds: ({fr},{fc})->({tr},{tc})")
        if abs(fr - tr) + abs(fc - tc) != 1:
            raise ValueError(f"Move must be orthogonal adjacent: ({fr},{fc})->({tr},{tc})")
        if self.board[fr * BOARD_SIZE + fc] != self.current_player:
            raise ValueError(f"Source ({fr},{fc}) does not hold current player's piece")
        if self.board[tr * BOARD_SIZE + tc] != EMPTY:
            raise ValueError(f"Destination ({tr},{tc}) is not empty")

        if self.is_chain_capturing:
            if self.chain_pos != (fr, fc):
                raise ValueError(
                    f"Must continue chain capture with {self.chain_pos}, got ({fr},{fc})"
                )
            if not self._will_move_capture(fr, fc, tr, tc):
                raise ValueError(
                    f"Chain capture move ({fr},{fc})->({tr},{tc}) must capture"
                )

        # Execute move
        self.board[tr * BOARD_SIZE + tc] = self.current_player
        self.board[fr * BOARD_SIZE + fc] = EMPTY

        captured = self._check_and_apply_captures(tr, tc, simulate=False)

        # Mandatory chain capture continuation (do NOT record state or switch turn)
        if captured > 0 and self._can_capture_from(tr, tc):
            self.is_chain_capturing = True
            self.chain_pos = (tr, tc)
            return captured

        # End turn
        self.is_chain_capturing = False
        self.chain_pos = None
        self.current_player = opponent_of(self.current_player)
        self._record_board_state()
        self._check_game_over()
        return captured

    def _will_move_capture(self, fr: int, fc: int, tr: int, tc: int) -> bool:
        b = self.board
        player = self.current_player
        fi = fr * BOARD_SIZE + fc
        ti = tr * BOARD_SIZE + tc
        b[ti] = player
        b[fi] = EMPTY
        captured = self._check_and_apply_captures(tr, tc, simulate=True)
        b[fi] = player
        b[ti] = EMPTY
        return captured > 0

    def _can_capture_from(self, row: int, col: int) -> bool:
        b = self.board
        for dr, dc in DIRECTIONS:
            tr, tc = row + dr, col + dc
            if is_valid_pos(tr, tc) and b[tr * BOARD_SIZE + tc] == EMPTY:
                if self._will_move_capture(row, col, tr, tc):
                    return True
        return False

    def _check_and_apply_captures(self, row: int, col: int, simulate: bool) -> int:
        captured = 0
        player = self.current_player
        opp = opponent_of(player)
        b = self.board

        for dr, dc in DIRECTIONS:
            nr, nc = row + dr, col + dc
            fnr, fnc = row + 2 * dr, col + 2 * dc
            if is_valid_pos(nr, nc) and is_valid_pos(fnr, fnc):
                ni = nr * BOARD_SIZE + nc
                fni = fnr * BOARD_SIZE + fnc
                if b[ni] == opp and b[fni] == player:
                    if not simulate:
                        b[ni] = EMPTY
                    captured += 1

        if not simulate and captured > 0:
            if player == PLAYER_X:
                self.x_captured_count += captured
            else:
                self.o_captured_count += captured
        return captured

    def _record_board_state(self) -> None:
        h = self.get_board_hash()
        self.board_history[h] = self.board_history.get(h, 0) + 1

    def _has_legal_moves(self, player: int) -> bool:
        b = self.board
        for r in range(BOARD_SIZE):
            row_off = r * BOARD_SIZE
            for c in range(BOARD_SIZE):
                if b[row_off + c] == player:
                    for dr, dc in DIRECTIONS:
                        tr, tc = r + dr, c + dc
                        if is_valid_pos(tr, tc) and b[tr * BOARD_SIZE + tc] == EMPTY:
                            return True
        return False

    def _check_game_over(self) -> None:
        # 1. 3-fold repetition draw
        h = self.get_board_hash()
        if self.board_history.get(h, 0) >= 3:
            self.is_game_over = True
            self.is_draw = True
            self.winner = None
            return

        # 2. Material depletion
        x_remaining = PIECES_PER_PLAYER - self.o_captured_count
        o_remaining = PIECES_PER_PLAYER - self.x_captured_count
        if x_remaining == 0:
            self.is_game_over = True
            self.winner = PLAYER_O
            return
        if o_remaining == 0:
            self.is_game_over = True
            self.winner = PLAYER_X
            return

        # 3. Blockade
        if not self._has_legal_moves(self.current_player):
            self.is_game_over = True
            self.winner = opponent_of(self.current_player)

    def outcome_for(self, player: int) -> float:
        """Return +1.0 (win), -1.0 (loss), or 0.0 (draw) from `player`'s view."""
        if not self.is_game_over:
            raise ValueError("Game is not over yet.")
        if self.is_draw or self.winner is None:
            return 0.0
        return 1.0 if self.winner == player else -1.0

    def encode_observation(self) -> List[List[List[float]]]:
        """Encode state as 6 x 5 x 5 planes from the current player's perspective.

        Planes:
          0: current player's pieces (1.0 where present)
          1: opponent's pieces (1.0 where present)
          2: phase indicator (1.0 during movement, 0.0 during placement)
          3: placement turn slot (1.0 if placing 2nd piece of turn, else 0.0)
          4: chain-capture active piece mask (1.0 at chain_pos if chain capturing)
          5: normalized remaining material advantage (friendly - enemy) / 12
        """
        me = self.current_player
        opp = opponent_of(me)

        p_me = [[0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        p_opp = [[0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        p_phase = [[1.0 if self.phase == PHASE_MOVEMENT else 0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        p_slot = [[1.0 if (self.phase == PHASE_PLACEMENT and self.moves_made_in_turn == 1) else 0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        p_chain = [[0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)]

        if self.is_chain_capturing and self.chain_pos is not None:
            cr, cc = self.chain_pos
            p_chain[cr][cc] = 1.0

        my_rem = PIECES_PER_PLAYER - (self.o_captured_count if me == PLAYER_X else self.x_captured_count)
        opp_rem = PIECES_PER_PLAYER - (self.x_captured_count if me == PLAYER_X else self.o_captured_count)
        adv = (my_rem - opp_rem) / float(PIECES_PER_PLAYER)
        p_adv = [[adv] * BOARD_SIZE for _ in range(BOARD_SIZE)]

        for r in range(BOARD_SIZE):
            row_off = r * BOARD_SIZE
            for c in range(BOARD_SIZE):
                val = self.board[row_off + c]
                if val == me:
                    p_me[r][c] = 1.0
                elif val == opp:
                    p_opp[r][c] = 1.0

        return [p_me, p_opp, p_phase, p_slot, p_chain, p_adv]

    def pretty_print(self) -> str:
        lines = []
        for r in range(BOARD_SIZE):
            row = " ".join(piece_to_char(self.board[r * BOARD_SIZE + c]) for c in range(BOARD_SIZE))
            lines.append(row)
        phase_str = "PLACEMENT" if self.phase == PHASE_PLACEMENT else "MOVEMENT"
        lines.append(
            f"Phase={phase_str} Turn={piece_to_char(self.current_player)} "
            f"ToPlace=(x:{self.x_pieces_to_place},o:{self.o_pieces_to_place}) "
            f"Captured=(x:{self.x_captured_count},o:{self.o_captured_count}) "
            f"Chain={self.chain_pos}"
        )
        return "\n".join(lines)


# --- 8-fold dihedral symmetry helpers (D4) ---

def transform_pos(row: int, col: int, sym: int) -> Tuple[int, int]:
    """Apply symmetry index 0..7 to a (row, col) coordinate on the 5x5 board.

    0..3: rotate 90 deg clockwise `sym` times
    4..7: horizontal flip then rotate 90 deg clockwise `sym - 4` times
    """
    if sym < 0 or sym > 7:
        raise ValueError(f"sym must be in 0..7, got {sym}")
    r, c = row, col
    if sym >= 4:
        c = BOARD_SIZE - 1 - c
    for _ in range(sym % 4):
        r, c = c, BOARD_SIZE - 1 - r
    return r, c


def transform_action(action: Action, sym: int) -> Action:
    """Apply symmetry index 0..7 to a placement or movement action."""
    if len(action) == 2:
        return transform_pos(action[0], action[1], sym)
    if len(action) == 4:
        fr, fc = transform_pos(action[0], action[1], sym)
        tr, tc = transform_pos(action[2], action[3], sym)
        return (fr, fc, tr, tc)
    raise ValueError(f"Unsupported action tuple: {action}")


def transform_board(board: List[int], sym: int) -> List[int]:
    """Apply symmetry index 0..7 to a flat 25-element board list."""
    out = [EMPTY] * (BOARD_SIZE * BOARD_SIZE)
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            nr, nc = transform_pos(r, c, sym)
            out[nr * BOARD_SIZE + nc] = board[r * BOARD_SIZE + c]
    return out
