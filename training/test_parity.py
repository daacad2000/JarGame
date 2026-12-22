"""Unit & parity tests for training/jar_game_sim.py against lib/game_logic.dart rules."""

from __future__ import annotations

import random
import unittest

from jar_game_sim import (
    BOARD_SIZE,
    EMPTY,
    PHASE_MOVEMENT,
    PHASE_PLACEMENT,
    PLAYER_O,
    PLAYER_X,
    JarGameSim,
    transform_action,
    transform_board,
    transform_pos,
)


def _set_movement_state(
    sim: JarGameSim,
    rows: list[str],
    current_player: int = PLAYER_X,
    x_captured: int = 0,
    o_captured: int = 0,
) -> None:
    """Helper to load a 5x5 ASCII board directly into Phase 2 (movement)."""
    assert len(rows) == 5
    mapping = {"x": PLAYER_X, "o": PLAYER_O, ".": EMPTY}
    sim.reset()
    for r, row in enumerate(rows):
        assert len(row) == 5
        for c, ch in enumerate(row):
            sim.board[r * BOARD_SIZE + c] = mapping[ch]
    sim.phase = PHASE_MOVEMENT
    sim.x_pieces_to_place = 0
    sim.o_pieces_to_place = 0
    sim.current_player = current_player
    sim.x_captured_count = x_captured
    sim.o_captured_count = o_captured
    sim.board_history = {}
    sim._record_board_state()


class TestPlacementPhase(unittest.TestCase):
    def test_two_pieces_per_turn_and_phase_transition(self) -> None:
        sim = JarGameSim()
        self.assertEqual(sim.phase, PHASE_PLACEMENT)
        self.assertEqual(sim.current_player, PLAYER_X)

        # Turn 1: X places 2 pieces
        sim.step((0, 0))
        self.assertEqual(sim.current_player, PLAYER_X)
        self.assertEqual(sim.moves_made_in_turn, 1)
        self.assertEqual(sim.x_pieces_to_place, 11)

        sim.step((0, 1))
        self.assertEqual(sim.current_player, PLAYER_O)
        self.assertEqual(sim.moves_made_in_turn, 0)
        self.assertEqual(sim.x_pieces_to_place, 10)

        # Fill remaining 22 pieces leaving (4, 4) empty
        coords = [
            (r, c)
            for r in range(5)
            for c in range(5)
            if (r, c) not in {(0, 0), (0, 1), (4, 4)}
        ]
        for idx, pos in enumerate(coords):
            self.assertEqual(sim.phase, PHASE_PLACEMENT)
            sim.step(pos)
            if idx < len(coords) - 1:
                self.assertEqual(sim.phase, PHASE_PLACEMENT)

        # After 24 pieces placed: Phase 2 begins, turn switches to X, history initialized
        self.assertEqual(sim.phase, PHASE_MOVEMENT)
        self.assertEqual(sim.x_pieces_to_place, 0)
        self.assertEqual(sim.o_pieces_to_place, 0)
        self.assertEqual(sim.current_player, PLAYER_X)
        self.assertEqual(sim.board_history[sim.get_board_hash()], 1)
        self.assertEqual(sim.get_piece(4, 4), EMPTY)

    def test_cannot_place_on_occupied_square(self) -> None:
        sim = JarGameSim()
        sim.step((2, 2))
        with self.assertRaises(ValueError):
            sim.step((2, 2))


class TestMovementAndCaptures(unittest.TestCase):
    def test_single_and_double_custodian_capture(self) -> None:
        sim = JarGameSim()
        # X moves (1, 2) -> (2, 2) sandwiching O at (2, 1) and O at (2, 3)
        _set_movement_state(
            sim,
            [
                ".....",
                "..x..",
                "xo.ox",
                ".....",
                ".....",
            ],
            current_player=PLAYER_X,
            x_captured=9,  # 3 O pieces left on board? No, 2 on board -> x_captured=10
        )
        sim.x_captured_count = 10  # O has 2 pieces left -> double capture wins!

        over, captured = sim.step((1, 2, 2, 2))
        self.assertEqual(captured, 2)
        self.assertEqual(sim.get_piece(2, 1), EMPTY)
        self.assertEqual(sim.get_piece(2, 3), EMPTY)
        self.assertEqual(sim.x_captured_count, 12)
        self.assertTrue(over)
        self.assertEqual(sim.winner, PLAYER_X)

    def test_mandatory_chain_capture(self) -> None:
        sim = JarGameSim()
        # Step 1: X moves (0, 2) -> (1, 2), capturing O at (1, 1) with anchor X at (1, 0).
        # Step 2: From (1, 2), X MUST continue capturing by moving (1, 2) -> (2, 2),
        #         capturing O at (2, 1) with anchor X at (2, 0).
        _set_movement_state(
            sim,
            [
                "..x..",
                "xo...",
                "xo...",
                ".....",
                "....o",
            ],
            current_player=PLAYER_X,
            x_captured=9,  # 3 O pieces on board; 1 remains after double chain capture
            o_captured=8,
        )
        history_before = dict(sim.board_history)

        over, captured = sim.step((0, 2, 1, 2))
        self.assertFalse(over)
        self.assertEqual(captured, 1)
        self.assertTrue(sim.is_chain_capturing)
        self.assertEqual(sim.chain_pos, (1, 2))
        self.assertEqual(sim.current_player, PLAYER_X)
        # History must NOT be updated mid-chain (matches Dart game_logic.dart)
        self.assertEqual(sim.board_history, history_before)

        legal = sim.get_legal_actions()
        self.assertEqual(legal, [(1, 2, 2, 2)])

        # Attempting a non-capturing move or wrong piece must raise
        with self.assertRaises(ValueError):
            sim.step((1, 2, 1, 3))
        with self.assertRaises(ValueError):
            sim.step((2, 0, 3, 0))

        # Complete the chain capture
        over, captured2 = sim.step((1, 2, 2, 2))
        self.assertFalse(over)
        self.assertEqual(captured2, 1)
        self.assertFalse(sim.is_chain_capturing)
        self.assertIsNone(sim.chain_pos)
        self.assertEqual(sim.current_player, PLAYER_O)
        self.assertEqual(sim.x_captured_count, 11)
        self.assertEqual(sim.board_history[sim.get_board_hash()], 1)

    def test_blockade_win(self) -> None:
        sim = JarGameSim()
        # O is trapped in (0, 0) surrounded by X at (0, 1) and (1, 0)
        # X moves (2, 1) -> (1, 1) just to hand turn to O
        _set_movement_state(
            sim,
            [
                "ox...",
                "x....",
                ".x...",
                ".....",
                ".....",
            ],
            current_player=PLAYER_X,
            x_captured=11,
            o_captured=9,
        )
        over, _ = sim.step((2, 1, 1, 1))
        self.assertTrue(over)
        self.assertFalse(sim.is_draw)
        self.assertEqual(sim.winner, PLAYER_X)

    def test_threefold_repetition_draw(self) -> None:
        sim = JarGameSim()
        _set_movement_state(
            sim,
            [
                "x....",
                ".....",
                ".....",
                ".....",
                "....o",
            ],
            current_player=PLAYER_X,
            x_captured=11,
            o_captured=11,
        )
        # Initial state seen 1 time
        # Cycle 1 -> seen 2 times
        sim.step((0, 0, 0, 1))
        sim.step((4, 4, 4, 3))
        sim.step((0, 1, 0, 0))
        over, _ = sim.step((4, 3, 4, 4))
        self.assertFalse(over)
        self.assertEqual(sim.board_history[sim.get_board_hash()], 2)

        # Cycle 2 -> seen 3 times -> draw
        sim.step((0, 0, 0, 1))
        sim.step((4, 4, 4, 3))
        sim.step((0, 1, 0, 0))
        over, _ = sim.step((4, 3, 4, 4))
        self.assertTrue(over)
        self.assertTrue(sim.is_draw)
        self.assertIsNone(sim.winner)
        self.assertEqual(sim.outcome_for(PLAYER_X), 0.0)


class TestHelpersAndRandomPlayouts(unittest.TestCase):
    def test_board_symmetries_preserve_actions(self) -> None:
        sim = JarGameSim()
        _set_movement_state(
            sim,
            [
                "x.o..",
                "..x..",
                ".....",
                ".o...",
                "....x",
            ],
            current_player=PLAYER_X,
        )
        for sym in range(8):
            tb = transform_board(sim.board, sym)
            self.assertEqual(len(tb), 25)
            # Every transformed piece lands in the transformed position
            for r in range(5):
                for c in range(5):
                    nr, nc = transform_pos(r, c, sym)
                    self.assertEqual(tb[nr * 5 + nc], sim.board[r * 5 + c])
            for act in sim.get_legal_actions():
                tact = transform_action(act, sym)
                fr, fc, tr, tc = tact
                self.assertEqual(tb[fr * 5 + fc], PLAYER_X)
                self.assertEqual(tb[tr * 5 + tc], EMPTY)

    def test_observation_shape_and_random_rollouts(self) -> None:
        rng = random.Random(42)
        completed = 0
        for _ in range(25):
            sim = JarGameSim()
            obs = sim.encode_observation()
            self.assertEqual(len(obs), 6)
            self.assertEqual(len(obs[0]), 5)
            self.assertEqual(len(obs[0][0]), 5)

            for _step in range(3000):
                if sim.is_game_over:
                    completed += 1
                    break
                legal = sim.get_legal_actions()
                self.assertTrue(legal)
                action = rng.choice(legal)
                sim.step(action)
            self.assertTrue(sim.is_game_over, f"Did not finish in 3000 steps:\n{sim.pretty_print()}")
        self.assertEqual(completed, 25)

    def test_clone_independence(self) -> None:
        sim = JarGameSim()
        sim.step((0, 0))
        clone = sim.clone()
        clone.step((1, 1))
        self.assertEqual(sim.get_piece(1, 1), EMPTY)
        self.assertEqual(clone.get_piece(1, 1), PLAYER_X)
        self.assertNotEqual(sim.moves_made_in_turn, clone.moves_made_in_turn)


if __name__ == "__main__":
    unittest.main()
