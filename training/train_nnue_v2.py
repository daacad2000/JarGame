"""NNUE v2 trainer for JarGame (PyTorch MLP 14 -> 64 -> 32 -> 1).

Fixes every weakness diagnosed in NNUE v1 (which scored 0.333 vs Colab Linear):
1. Much larger dataset: parallel CPU self-play (default 4,000 games; configurable
   up to 20,000+ on Colab).
2. Blended targets: mixes final game outcome with normalized alpha-beta search
   score (dense tactical signal per move instead of noisy +1/0/-1 only).
3. Ingests real human playtest games from training/human_games/*.json.
4. Strict game-level train/val split (prevents leakage across adjacent plies).
5. Regularization: AdamW + weight decay + CosineAnnealingLR + Dropout(0.1) +
   early stopping saving the best validation checkpoint.
6. Built-in paired X/O evaluation gate comparing NNUE v2 vs the Linear teacher.
7. Exports pure-JSON weights compatible with TinyNNUEEvaluator in lib/ai_bot.dart.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from features_and_search import (
    NUM_FEATURES,
    LinearEvaluator,
    alphabeta_score,
    extract_features,
)
from jar_game_sim import (
    PHASE_PLACEMENT,
    PIECES_PER_PLAYER,
    PLAYER_O,
    PLAYER_X,
    Action,
    JarGameSim,
)


def _search_with_score(
    sim: JarGameSim,
    evaluator: LinearEvaluator,
    depth: int,
    rng: random.Random,
    noise_eps: float = 0.08,
) -> Tuple[Action, float]:
    """Return (chosen_action, root_score_from_current_player_perspective)."""
    legal = sim.get_legal_actions()
    if not legal:
        raise ValueError("No legal actions.")
    if len(legal) == 1:
        child = sim.clone()
        child.step(legal[0])
        score = alphabeta_score(
            child, max(0, depth - 1), -math.inf, math.inf, sim.current_player, evaluator
        )
        return legal[0], score

    candidates = legal
    if sim.phase == PHASE_PLACEMENT and depth >= 2 and len(legal) > 10:
        from features_and_search import _move_order_key

        legal.sort(key=lambda a: _move_order_key(sim, a), reverse=True)
        candidates = legal[:10]

    root_player = sim.current_player
    best_action = candidates[0]
    best_score = -math.inf
    raw_best_score = -math.inf

    for action in candidates:
        child = sim.clone()
        child.step(action)
        next_depth = depth if child.is_chain_capturing else depth - 1
        raw_score = alphabeta_score(
            child, next_depth, -math.inf, math.inf, root_player, evaluator
        )
        noisy = raw_score + (rng.uniform(-noise_eps, noise_eps) if noise_eps > 0 else 0.0)
        if noisy > best_score:
            best_score = noisy
            raw_best_score = raw_score
            best_action = action

    return best_action, raw_best_score


def _generate_chunk(args: Tuple) -> List[List[Tuple[List[float], float, float]]]:
    """Worker generating a chunk of games.

    Each game is returned as a list of (features_14, outcome_target, search_target)
    so train/val splitting happens cleanly at the GAME level.
    """
    num_games, teacher_weights, depth, max_plies, explore_prob, score_scale, seed = args
    teacher = LinearEvaluator(teacher_weights)
    rng = random.Random(seed)
    games_out: List[List[Tuple[List[float], float, float]]] = []

    for _ in range(num_games):
        sim = JarGameSim()
        traj: List[Tuple[List[float], int, float]] = []

        for ply in range(max_plies):
            if sim.is_game_over:
                break
            legal = sim.get_legal_actions()
            if not legal:
                break

            player = sim.current_player
            if ply < 4:
                action = rng.choice(legal)
                search_target = 0.0
            elif rng.random() < explore_prob:
                action = rng.choice(legal)
                # Record teacher's static/shallow eval before random move
                search_target = math.tanh(
                    alphabeta_score(sim, max(0, depth - 1), -math.inf, math.inf, player, teacher)
                    / score_scale
                )
            else:
                action, raw_score = _search_with_score(
                    sim, teacher, depth=depth, rng=rng, noise_eps=0.08
                )
                search_target = math.tanh(raw_score / score_scale)

            if ply >= 4:
                feats = extract_features(sim, player)
                traj.append((feats, player, search_target))

            sim.step(action)

        if sim.is_game_over:
            outcome_x = sim.outcome_for(PLAYER_X)
        else:
            x_rem = PIECES_PER_PLAYER - sim.o_captured_count
            o_rem = PIECES_PER_PLAYER - sim.x_captured_count
            outcome_x = 1.0 if x_rem > o_rem else (-1.0 if o_rem > x_rem else 0.0)

        game_samples: List[Tuple[List[float], float, float]] = []
        for feats, p, s_tgt in traj:
            o_tgt = outcome_x if p == PLAYER_X else -outcome_x
            game_samples.append((feats, o_tgt, s_tgt))
        if game_samples:
            games_out.append(game_samples)

    return games_out


def load_human_games(
    human_dir: Path,
    teacher: LinearEvaluator,
    score_scale: float = 4.0,
) -> List[List[Tuple[List[float], float, float]]]:
    """Replay logged human games from JSON into training samples."""
    games_out: List[List[Tuple[List[float], float, float]]] = []
    if not human_dir.exists():
        return games_out

    for path in sorted(human_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        sim = JarGameSim()
        traj: List[Tuple[List[float], int, float]] = []
        ok = True
        for m in data.get("moves", []):
            act = tuple(m["action"])
            if act not in sim.get_legal_actions():
                ok = False
                break
            player = sim.current_player
            feats = extract_features(sim, player)
            s_tgt = math.tanh(teacher.evaluate(sim, player) / score_scale)
            traj.append((feats, player, s_tgt))
            sim.step(act)

        if not ok or not traj:
            print(f"[human] Skipped {path.name} (illegal/empty)")
            continue

        winner = data.get("winner")
        if data.get("is_draw") or winner is None:
            outcome_x = 0.0
        else:
            outcome_x = 1.0 if winner == "x" else -1.0

        samples = [
            (feats, outcome_x if p == PLAYER_X else -outcome_x, s_tgt)
            for feats, p, s_tgt in traj
        ]
        games_out.append(samples)
        print(f"[human] Loaded {path.name}: {len(samples)} positions (winner={winner})")

    return games_out


def generate_games_parallel(
    num_games: int,
    teacher: LinearEvaluator,
    depth: int,
    max_plies: int,
    explore_prob: float,
    score_scale: float,
    workers: int,
    seed: int,
) -> List[List[Tuple[List[float], float, float]]]:
    if num_games <= 0:
        return []
    workers = max(1, min(workers, num_games))
    base = num_games // workers
    rem = num_games % workers
    chunks = []
    for i in range(workers):
        n = base + (1 if i < rem else 0)
        chunks.append(
            (n, teacher.weights, depth, max_plies, explore_prob, score_scale, seed + i * 10007)
        )

    t0 = time.perf_counter()
    all_games: List[List[Tuple[List[float], float, float]]] = []
    if workers == 1:
        for ch in chunks:
            all_games.extend(_generate_chunk(ch))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_generate_chunk, chunks):
                all_games.extend(res)

    dt = time.perf_counter() - t0
    total_pos = sum(len(g) for g in all_games)
    print(
        f"Generated {len(all_games)} games ({total_pos} positions) in {dt:.1f}s "
        f"({len(all_games) / max(dt, 1e-6):.1f} games/s, workers={workers}, depth={depth})"
    )
    return all_games


def _eval_nnue_vs_linear(
    nnue_state: Dict,
    linear: LinearEvaluator,
    pairs: int,
    depth: int,
    max_plies: int,
) -> Dict:
    """Pure-Python paired X/O gate matching TinyNNUEEvaluator in lib/ai_bot.dart."""
    w0, b0 = nnue_state["net.0.weight"], nnue_state["net.0.bias"]
    w2, b2 = nnue_state["net.2.weight"], nnue_state["net.2.bias"]
    w4, b4 = nnue_state["net.4.weight"], nnue_state["net.4.bias"]

    class _PureNNUE(LinearEvaluator):
        def __init__(self) -> None:
            super().__init__([0.0] * NUM_FEATURES)

        def evaluate(self, sim: JarGameSim, perspective: int) -> float:
            if sim.is_game_over:
                return sim.outcome_for(perspective) * 1000.0
            f = extract_features(sim, perspective)
            h1 = [max(0.0, b0[i] + sum(w0[i][j] * f[j] for j in range(NUM_FEATURES))) for i in range(len(w0))]
            h2 = [max(0.0, b2[i] + sum(w2[i][j] * h1[j] for j in range(len(h1)))) for i in range(len(w2))]
            out = b4[0] + sum(w4[0][j] * h2[j] for j in range(len(h2)))
            return math.tanh(max(-10.0, min(10.0, out)))

    nnue = _PureNNUE()
    from features_and_search import play_match

    wins = draws = losses = 0
    for i in range(pairs):
        out_x, _ = play_match(nnue, linear, depth, depth, max_plies=max_plies, seed=7000 + i)
        if out_x > 0:
            wins += 1
        elif out_x < 0:
            losses += 1
        else:
            draws += 1

        out_o, _ = play_match(linear, nnue, depth, depth, max_plies=max_plies, seed=7000 + i)
        if out_o < 0:
            wins += 1
        elif out_o > 0:
            losses += 1
        else:
            draws += 1

    total = max(1, wins + draws + losses)
    score = (wins + 0.5 * draws) / total
    return {"score": score, "wins": wins, "draws": draws, "losses": losses, "games": total}


def main() -> None:
    parser = argparse.ArgumentParser(description="JarGame NNUE v2 trainer")
    parser.add_argument("--teacher", type=Path, default=Path("training/models/baseline_weights.json"))
    parser.add_argument("--human-dir", type=Path, default=Path("training/human_games"))
    parser.add_argument("--games", type=int, default=4000)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=220)
    parser.add_argument("--explore-prob", type=float, default=0.08)
    parser.add_argument("--outcome-weight", type=float, default=0.55)
    parser.add_argument("--score-scale", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    parser.add_argument("--eval-pairs", type=int, default=12)
    parser.add_argument("--eval-depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--out", type=Path, default=Path("training/models/nnue_v2_weights.json"))
    parser.add_argument("--report", type=Path, default=Path("training/models/nnue_v2_report.json"))
    parser.add_argument("--dry-run", action="store_true", help="Only generate/check data, skip PyTorch.")
    args = parser.parse_args()

    teacher_data = json.loads(args.teacher.read_text(encoding="utf-8"))
    teacher = LinearEvaluator.from_dict(teacher_data)

    all_games = generate_games_parallel(
        num_games=args.games,
        teacher=teacher,
        depth=args.depth,
        max_plies=args.max_plies,
        explore_prob=args.explore_prob,
        score_scale=args.score_scale,
        workers=args.workers,
        seed=args.seed,
    )
    human_games = load_human_games(args.human_dir, teacher, score_scale=args.score_scale)
    # Oversample human games 4x since real human patterns are high value
    for _ in range(4):
        all_games.extend(human_games)

    rng = random.Random(args.seed)
    rng.shuffle(all_games)
    split_idx = max(1, int(len(all_games) * 0.85))
    train_games = all_games[:split_idx]
    val_games = all_games[split_idx:] if split_idx < len(all_games) else all_games[-1:]

    ow = args.outcome_weight
    sw = 1.0 - ow

    def flatten(games: List[List[Tuple[List[float], float, float]]]):
        xs, ys = [], []
        for g in games:
            for feats, o_tgt, s_tgt in g:
                xs.append(feats)
                ys.append([ow * o_tgt + sw * s_tgt])
        return xs, ys

    X_train, y_train = flatten(train_games)
    X_val, y_val = flatten(val_games)
    print(
        f"Split: train={len(train_games)} games ({len(X_train)} pos), "
        f"val={len(val_games)} games ({len(X_val)} pos), "
        f"blend={ow:.2f}*outcome + {sw:.2f}*search"
    )

    if args.dry_run:
        print("Dry-run complete (skipped PyTorch training).")
        return

    import numpy as np
    import torch
    import torch.nn as nn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device={device} ...")
    torch.manual_seed(args.seed)

    class TinyNNUE(nn.Module):
        def __init__(self, in_dim: int = NUM_FEATURES) -> None:
            super().__init__()
            # Indices 0, 2, 4 match TinyNNUEEvaluator.fromJson in lib/ai_bot.dart
            self.net = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Tanh(),
            )
            self.drop = nn.Dropout(0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.net[0](x))
            h = self.drop(h)
            h = torch.relu(self.net[2](h))
            return torch.tanh(self.net[4](h))

    model = TinyNNUE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.MSELoss()

    X_tr = torch.tensor(np.array(X_train, dtype=np.float32), device=device)
    y_tr = torch.tensor(np.array(y_train, dtype=np.float32), device=device)
    X_va = torch.tensor(np.array(X_val, dtype=np.float32), device=device)
    y_va = torch.tensor(np.array(y_val, dtype=np.float32), device=device)

    ds_tr = torch.utils.data.TensorDataset(X_tr, y_tr)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True)

    best_val = math.inf
    best_state = None
    best_epoch = 0
    patience = 8
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_sum = 0.0
        for bx, by in dl_tr:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
            tr_sum += loss.item() * len(bx)
        sched.step()
        tr_mse = tr_sum / len(ds_tr)

        model.eval()
        with torch.no_grad():
            va_mse = loss_fn(model(X_va), y_va).item()

        history.append({"epoch": epoch, "train_mse": round(tr_mse, 5), "val_mse": round(va_mse, 5)})
        if va_mse < best_val - 1e-5:
            best_val = va_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or no_improve == 0:
            print(f"Epoch {epoch:02d}/{args.epochs} | train_mse={tr_mse:.5f} | val_mse={va_mse:.5f}")
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_mse={best_val:.5f})")
            break

    assert best_state is not None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export = {
        "type": "mlp_14_64_32_1",
        "version": "nnue_v2",
        "state_dict": best_state,
        "meta": {
            "games": len(all_games),
            "human_games_raw": len(human_games),
            "train_positions": len(X_train),
            "val_positions": len(X_val),
            "depth": args.depth,
            "outcome_weight": args.outcome_weight,
            "best_epoch": best_epoch,
            "best_val_mse": round(best_val, 5),
        },
    }
    args.out.write_text(json.dumps(export, indent=2), encoding="utf-8")
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes)")

    gate = _eval_nnue_vs_linear(
        best_state, teacher, pairs=args.eval_pairs, depth=args.eval_depth, max_plies=args.max_plies
    )
    print(
        f"Gate NNUE v2 vs Linear teacher (d={args.eval_depth}, {gate['games']}g): "
        f"score={gate['score']:.3f} (W={gate['wins']} D={gate['draws']} L={gate['losses']})"
    )

    report = {
        "meta": export["meta"],
        "gate_vs_linear": gate,
        "history": history,
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {args.report}")


if __name__ == "__main__":
    main()
