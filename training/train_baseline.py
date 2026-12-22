"""Baseline self-play trainer & throughput benchmark for JarGame.

Runs locally in pure Python (no external dependencies) and scales directly
to Google Colab. Exports best weights as JSON for Dart integration.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

from features_and_search import (
    FEATURE_NAMES,
    LinearEvaluator,
    play_match,
)


def evaluate_paired(
    candidate: LinearEvaluator,
    opponent: LinearEvaluator | None,
    pairs: int,
    depth_cand: int = 1,
    depth_opp: int = 1,
    max_plies: int = 240,
    seed_base: int = 1000,
) -> Tuple[float, int, int, int, int]:
    """Evaluate candidate vs opponent playing BOTH X and O for each opening seed.

    Returns (score_rate, wins, draws, losses, total_plies).
    """
    wins = 0
    draws = 0
    losses = 0
    total_plies = 0

    for i in range(pairs):
        s = seed_base + i
        # Game A: candidate as X
        out_x, plies_x = play_match(
            candidate, opponent, depth_cand, depth_opp, max_plies=max_plies, seed=s
        )
        total_plies += plies_x
        if out_x > 0:
            wins += 1
        elif out_x < 0:
            losses += 1
        else:
            draws += 1

        # Game B: candidate as O
        out_o, plies_o = play_match(
            opponent, candidate, depth_opp, depth_cand, max_plies=max_plies, seed=s
        )
        total_plies += plies_o
        if out_o < 0:
            wins += 1
        elif out_o > 0:
            losses += 1
        else:
            draws += 1

    total = max(1, wins + draws + losses)
    score_rate = (wins + 0.5 * draws) / total
    return score_rate, wins, draws, losses, total_plies


def benchmark(pairs: int = 5, depth: int = 1, max_plies: int = 200) -> None:
    print(f"Benchmarking {pairs * 2} paired games (depth={depth}, max_plies={max_plies})...")
    heuristic = LinearEvaluator.default_heuristic()

    t0 = time.perf_counter()
    rate, w, d, l, plies = evaluate_paired(
        heuristic, None, pairs=pairs, depth_cand=depth, depth_opp=0, max_plies=max_plies, seed_base=42
    )
    dt = time.perf_counter() - t0
    print(
        f"  Heuristic(d={depth}) vs Random: score={rate:.3f} (W={w} D={d} L={l}) | "
        f"{plies} plies in {dt:.2f}s ({(pairs * 2) / dt:.2f} games/s, {plies / dt:.1f} plies/s)"
    )


def train_evolutionary(
    generations: int,
    pop_size: int,
    eval_pairs: int,
    depth: int,
    max_plies: int,
    sigma: float,
    out_path: Path,
    seed: int = 2026,
) -> LinearEvaluator:
    rng = random.Random(seed)
    champion = LinearEvaluator.default_heuristic()
    hall_of_fame: List[LinearEvaluator] = [champion]

    print(
        f"Training: generations={generations}, pop={pop_size}, "
        f"eval_pairs={eval_pairs}, depth={depth}, max_plies={max_plies}, sigma={sigma}"
    )
    t_start = time.perf_counter()

    # Baseline check vs random
    r_rate, rw, rd, rl, _ = evaluate_paired(
        champion, None, pairs=max(4, eval_pairs), depth_cand=depth, depth_opp=0, max_plies=max_plies, seed_base=9000
    )
    print(f"[Init] Heuristic vs Random: {r_rate:.3f} (W={rw} D={rd} L={rl})")

    for gen in range(1, generations + 1):
        t_gen = time.perf_counter()
        cur_sigma = sigma * (0.92 ** (gen - 1))
        candidates = [champion] + [
            champion.mutated(rng, cur_sigma) for _ in range(pop_size - 1)
        ]

        # Score each candidate against current champion + random Hall-of-Fame member
        scores: List[Tuple[float, LinearEvaluator]] = []
        hof_opp = rng.choice(hall_of_fame)
        for idx, cand in enumerate(candidates):
            s_champ, *_ = evaluate_paired(
                cand, champion, pairs=eval_pairs, depth_cand=depth, depth_opp=depth,
                max_plies=max_plies, seed_base=gen * 1000 + idx * 10,
            )
            s_hof, *_ = evaluate_paired(
                cand, hof_opp, pairs=max(1, eval_pairs // 2), depth_cand=depth, depth_opp=depth,
                max_plies=max_plies, seed_base=gen * 2000 + idx * 10,
            )
            scores.append((0.6 * s_champ + 0.4 * s_hof, cand))

        scores.sort(key=lambda pair: pair[0], reverse=True)
        best_score, best_cand = scores[0]

        promoted = False
        if best_cand is not champion:
            verify_rate, vw, vd, vl, _ = evaluate_paired(
                best_cand, champion, pairs=max(4, eval_pairs * 2),
                depth_cand=depth, depth_opp=depth, max_plies=max_plies,
                seed_base=gen * 5000,
            )
            if verify_rate > 0.55:
                champion = best_cand
                hall_of_fame.append(champion)
                if len(hall_of_fame) > 6:
                    hall_of_fame.pop(0)
                promoted = True
                status = f"PROMOTED (verify vs prev={verify_rate:.3f}, W={vw} D={vd} L={vl})"
            else:
                status = f"kept champion (verify={verify_rate:.3f})"
        else:
            status = "kept champion (best was incumbent)"

        dt_gen = time.perf_counter() - t_gen
        print(f"[Gen {gen:02d}/{generations}] best={best_score:.3f} sigma={cur_sigma:.3f} ({dt_gen:.2f}s) -> {status}")

        # Checkpoint every generation
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = champion.to_dict()
        payload["meta"] = {
            "generation": gen,
            "promoted": promoted,
            "depth_trained": depth,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Final validation vs random & initial heuristic
    init_h = LinearEvaluator.default_heuristic()
    r_rate, rw, rd, rl, _ = evaluate_paired(
        champion, None, pairs=6, depth_cand=depth, depth_opp=0, max_plies=max_plies, seed_base=9000
    )
    h_rate, hw, hd, hl, _ = evaluate_paired(
        champion, init_h, pairs=6, depth_cand=depth, depth_opp=depth, max_plies=max_plies, seed_base=9500
    )
    print(f"\nDone in {time.perf_counter() - t_start:.2f}s -> saved {out_path}")
    print(f"Final vs Random:    {r_rate:.3f} (W={rw} D={rd} L={rl})")
    print(f"Final vs Heuristic: {h_rate:.3f} (W={hw} D={hd} L={hl})")
    print("Weights:")
    for name, w in zip(FEATURE_NAMES, champion.weights):
        print(f"  {name:22s}: {w:+.4f}")
    return champion


def main() -> None:
    parser = argparse.ArgumentParser(description="JarGame baseline trainer & benchmark")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--eval-pairs", type=int, default=2)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=180)
    parser.add_argument("--sigma", type=float, default=0.45)
    parser.add_argument("--out", type=Path, default=Path("training/models/baseline_weights.json"))
    args = parser.parse_args()

    benchmark(pairs=3, depth=args.depth, max_plies=args.max_plies)
    if not args.benchmark_only:
        train_evolutionary(
            generations=args.generations,
            pop_size=args.pop_size,
            eval_pairs=args.eval_pairs,
            depth=args.depth,
            max_plies=args.max_plies,
            sigma=args.sigma,
            out_path=args.out,
        )


if __name__ == "__main__":
    main()
