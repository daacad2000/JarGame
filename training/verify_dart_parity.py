"""Replays Dart-generated game traces (training/dart_traces.json) through
training/jar_game_sim.py and asserts 100% step-by-step parity.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from jar_game_sim import (
    PHASE_MOVEMENT,
    PHASE_PLACEMENT,
    JarGameSim,
    piece_to_char,
)


def snapshot(sim: JarGameSim) -> dict:
    return {
        "hash": sim.get_board_hash(),
        "phase": "placement" if sim.phase == PHASE_PLACEMENT else "movement",
        "current_player": piece_to_char(sim.current_player),
        "x_to_place": sim.x_pieces_to_place,
        "o_to_place": sim.o_pieces_to_place,
        "moves_in_turn": sim.moves_made_in_turn,
        "x_captured": sim.x_captured_count,
        "o_captured": sim.o_captured_count,
        "is_chain_capturing": sim.is_chain_capturing,
        "chain_pos": list(sim.chain_pos) if sim.chain_pos is not None else None,
        "is_game_over": sim.is_game_over,
        "is_draw": sim.is_draw,
        "winner": piece_to_char(sim.winner) if sim.winner is not None else None,
    }


def main() -> int:
    trace_path = Path(__file__).with_name("dart_traces.json")
    if not trace_path.exists():
        print(f"ERROR: {trace_path} not found. Run dart_trace_gen.dart first.")
        return 1

    data = json.loads(trace_path.read_text(encoding="utf-8"))
    games = data["games"]
    total_plies = 0
    chain_captures_seen = 0
    games_completed = 0
    draws = 0
    x_wins = 0
    o_wins = 0

    for game in games:
        gid = game["game_id"]
        sim = JarGameSim()
        init_got = snapshot(sim)
        init_exp = game["initial_state"]
        if init_got != init_exp:
            print(f"MISMATCH in initial state of game {gid}:\n  got={init_got}\n  exp={init_exp}")
            return 1

        for ply, step in enumerate(game["steps"]):
            action = tuple(step["action"])
            legal = sim.get_legal_actions()
            if action not in legal:
                print(
                    f"LEGALITY MISMATCH game={gid} ply={ply}: action={action} not in Python legal moves ({len(legal)})"
                )
                print(sim.pretty_print())
                return 1

            sim.step(action)
            got = snapshot(sim)
            exp = step["state"]
            if got != exp:
                print(f"STATE MISMATCH game={gid} ply={ply} action={action}:")
                for k in exp:
                    if got[k] != exp[k]:
                        print(f"  {k}: got={got[k]!r} != exp={exp[k]!r}")
                print(sim.pretty_print())
                return 1

            if got["is_chain_capturing"]:
                chain_captures_seen += 1
            total_plies += 1

        if sim.is_game_over:
            games_completed += 1
            if sim.is_draw:
                draws += 1
            elif sim.winner == 1:
                x_wins += 1
            elif sim.winner == -1:
                o_wins += 1

    print(
        f"PARITY PASSED: {len(games)} games, {total_plies} plies verified with 0 mismatches."
    )
    print(
        f"  Completed: {games_completed}/{len(games)} "
        f"(X wins={x_wins}, O wins={o_wins}, Draws={draws}), "
        f"chain-capture plies seen={chain_captures_seen}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
