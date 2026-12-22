# JarGame AI Development & Training Log

Ongoing record of architecture decisions, rule-parity checks, training runs, benchmarks, and future steps for the **JarGame** Flutter AI.

> **Note**: Local Git repository initialized on branch `main`. Whenever committing or pushing to GitHub, append a dated entry here before every commit/push (see `.agents/rules/documentation-on-commit.md`).

---

## 2026-12-22 — Initial AI Pipeline, Colab Training & Pure-Dart Integration

### 1. Codebase Audit (Starting State)
Inspected the 4 Dart files in `lib/`:
- `lib/game_logic.dart`: 5×5 board game with two phases:
  - **Phase 1 (Placement)**: 12 pieces each, **2 pieces per turn**, transitioning to Phase 2 when both reach 0.
  - **Phase 2 (Movement)**: Orthogonal 1-step moves, custodian sandwich captures (including simultaneous multi-capture), and **mandatory chain captures**.
  - **End conditions**: 3-fold repetition draw (`board|player` hash), material depletion, and blockade.
- Gaps found in the original AI (`lib/ai_bot.dart`, `lib/ai_trainer.dart`):
  1. `TrainingGame` only placed 1 piece/turn and skipped all of Phase 2 (movement, captures, blockades).
  2. `BotDNA.centerControlWeight` was unused; center/edge scores were hardcoded.
  3. `getBestMovementMove()` was 1-ply greedy with no lookahead or chain-capture awareness.

### 2. Google AI Ultra Strategy
- **Antigravity / Gemini**: Port exact game rules, build parity tests, integrate pure-Dart search/inference, analyze results.
- **Google Colab (T4 GPU / CPU)**: Run offline self-play and PyTorch training without touching the separate `somalipolls-34548` GCP project.
- **Architecture chosen**: Pure-Dart **Alpha-Beta search + compact feature evaluator** (zero native ML plugins, tiny APK footprint, runs off the UI thread via `Isolate.run`).

### 3. Exact Python Simulator & 100% Rule-Parity Verification
Created:
- `training/jar_game_sim.py` — zero-dependency 5×5 simulator mirroring `lib/game_logic.dart`, plus 8-fold dihedral symmetry helpers (`transform_pos`, `transform_action`, `transform_board`) and 6×5×5 observation encoding.
- `training/test_parity.py` — unit tests covering placement, double captures, mandatory chain captures, blockade, 3-fold repetition, symmetries, clone independence, and 25 random rollouts (**9/9 passed in 0.094s**).
- `training/dart_trace_gen.dart` — generated **50 full reference games (11,508 plies)** directly against `lib/game_logic.dart` into `training/dart_traces.json`.
- `training/verify_dart_parity.py` — replayed all traces through `jar_game_sim.py`:
  - **Result**: `PARITY PASSED: 50 games, 11508 plies verified with 0 mismatches.`
  - `Completed: 50/50 (X wins=26, O wins=21, Draws=3), chain-capture plies seen=89`

### 4. Training Runs
- **Shared evaluator & search**: `training/features_and_search.py` (14 normalized features, `LinearEvaluator`, alpha-beta search with move ordering & chain-capture continuation).
- **Local evolutionary trainer**: `training/train_baseline.py` (paired X/O games, Hall-of-Fame verification, JSON checkpointing).
  - Throughput: `148.64 games/s` (`4,186.8 plies/s`) at `depth=1`.
  - 10-gen local run (37.25s, 4 promotions): `1.000` vs Random (`W=12 D=0 L=0`). Saved as `training/models/baseline_weightsORGINAL.json`.
- **Google Colab Pro+ run** (`training/JarGame_Colab_Trainer.ipynb` on Tesla T4):
  - Parity re-verified inside Colab (`50 games, 11508 plies, 0 mismatches`).
  - **Stage A (20-gen evolutionary)** → `training/models/baseline_weights.json` (841 bytes):
    - vs Random: `1.000` (`W=12 D=0 L=0`)
    - vs initial heuristic: **`0.708`** (`W=7 D=3 L=2`)
  - **Stage B (PyTorch `TinyNNUE` MLP `14 → 64 → 32 → 1`)** → `training/models/nnue_weights.json` (91,936 bytes):
    - Trained on 400 depth-1 self-play games, 25 epochs.

### 5. Head-to-Head Dart Benchmark (`training/bench_models.dart`)
Paired X/O games directly inside the Dart engine (`lib/ai_bot.dart` + `lib/game_logic.dart`):

| Matchup | Depth | Games | Score | W / D / L |
|---|---:|---:|---:|---|
| **Colab Linear** vs Local Linear | 2 | 60 | **`0.558`** | 32 / 3 / 25 |
| **Colab Linear** vs Local Linear | 3 | 40 | **`0.700`** | 27 / 2 / 11 |
| Colab NNUE vs **Colab Linear** | 2 | 24 | `0.333` | 7 / 2 / 15 |

**Conclusion**: Selected **Colab Linear (`baseline_weights.json`)** for production—it dominated the local run **70.0% at depth 3** and ran **~4–5× faster** than the NNUE. The 400-game MLP overfit; a larger dataset (~5,000–20,000 depth-2+ games) is needed before NNUE beats linear.

### 6. App Integration & Verification
- `lib/ai_bot.dart`:
  - Added `JarEvaluator`, `LinearJarEvaluator` (loaded with winning Colab 20-gen weights), and `TinyNNUEEvaluator` (ready for future larger NNUE drops).
  - Added alpha-beta search (`searchDepth = 3`, placement capped at `2`) with move ordering, chain-capture continuation, and `Isolate.run` async execution.
  - Preserved legacy `BotDNA` / `Move` APIs for `lib/main.dart` and `lib/ai_trainer.dart`.
- `lib/game_logic.dart`: Upgraded `makeComputerMove()` to use `findBestActionAsync()`.
- **Verification**:
  - `dart analyze lib/ai_bot.dart lib/game_logic.dart`: **No issues found.**
  - `dart run training/test_dart_ai.dart`: `W=6 D=0 L=0` vs Random, async `Isolate` search OK (first O move: `[0, 4]`).
- **APK build**: Not yet run (awaiting explicit user confirmation).

### Winning Weights (`LinearJarEvaluator.defaultWeights`)
```text
material_diff       : +6.3617
mobility_diff       : +1.0953
my_capture_threats  : +1.5287
opp_capture_threats : -2.7336
my_liberties_diff   : +0.2576
my_zero_lib_pieces  : -1.3549
opp_zero_lib_pieces : +0.5260
my_adj_friendly     : +1.0225
opp_adj_friendly    : -1.5349
center_diff         : -0.1151
edge_diff           : +1.9879
corner_diff         : +1.1087
is_movement_phase   : -0.0282
turn_advantage      : +0.5254
```

---

## Future Steps (Roadmap)
- [ ] **APK Build & Playtest**: Confirm and run `flutter build apk` to test the depth-3 Colab Linear AI on device.
- [x] **Initialize Git Repo**: Created `.gitignore`, initialized local Git repository on `main`, and made initial commit.
- [ ] **Push to GitHub**: Create an empty GitHub repository, add `origin`, and run `git push -u origin main`.
- [ ] **Difficulty Levels in UI**: Expose Easy / Medium / Hard in `lib/main.dart` by varying `searchDepth` (1 / 2 / 3) and optional noise.
- [ ] **Fix `lib/ai_bot.dart` UI Wiring / Cleanup**: Decide whether to keep or remove the legacy in-app `ai_trainer.dart` button.
- [ ] **Larger Colab Training (Tier 1+)**:
  - Generate 5,000–20,000 **depth-2+** games on Colab using 8-fold dihedral symmetry augmentation (`transform_board`).
  - Re-train `TinyNNUE` (`14 → 64 → 32 → 1`) and/or expand features (chain-capture setups, safe vs hanging pieces, phase-specific weights).
  - Benchmark in `training/bench_models.dart` before replacing `LinearJarEvaluator.defaultWeights`.
- [ ] **Optional Tier 2**: AlphaZero-style policy+value ResNet with MCTS on Colab L4/T4 if pushing beyond alpha-beta.
