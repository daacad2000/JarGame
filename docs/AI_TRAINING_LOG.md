# JarGame AI — Development, Training & Benchmark Report

> **Purpose**: PDF-ready living documentation of how the **JarGame** AI is designed, trained, tested, and integrated into the Flutter app.  
> **Repository**: https://github.com/daacad2000/JarGame (branch `main`).  
> **Last Updated**: 2026-12-22

---

## 1. Executive Summary

We audited the original JarGame Flutter AI, built an exact Python mirror of the real game rules (verified **100% identical** across **50 full games / 11,508 moves**), trained evaluators locally and on **Google Colab Pro+ (Tesla T4 High-RAM)**, benchmarked every candidate head-to-head inside the real Dart engine, and promoted **`TinyNNUE v2`** (trained on **4,000 depth-2 games + human `game_001.json`**, beating NNUE v1 **81.3%** and Colab Linear **66.7%** at depth 2) into `lib/ai_bot.dart` as a pure-Dart `const` model (`lib/nnue_v2_weights.dart`, 33.6 KB, zero native plugins).

- **APK Build**: Not started yet (awaiting explicit confirmation to batch changes cleanly).
- **Cloud Separation**: Google Colab runs independently via Google AI Ultra; the `somalipolls-34548` GCP project was never touched.

---

## 2. Machines & Capabilities Used

| Environment | Operating System / Runtime | CPU / GPU | Memory | Key Tools & Versions | Role in Project |
|---|---|---|---|---|---|
| **Local Workstation** (`d:\dev\JarGame`) | Microsoft Windows 11 Pro (`10.0.26300`) | Intel Core i5-1035G4 @ 1.10 GHz (4 cores / 8 threads) | 7.6 GB RAM | Dart SDK `3.13.7` (stable, `windows_x64`), Google Cloud SDK `596.0.0` (bundled Python 3), Git | Code editing, Dart reference traces, rule-parity verification, quick local training, head-to-head Dart benchmarks, static analysis |
| **Google Colab Pro+** (Google AI Ultra) | Linux runtime, Python `3.13.18` (GCC `13.3.0`) | 2 vCPUs + **NVIDIA Tesla T4 GPU** (`CUDA available: True`) | Standard Colab T4 runtime | PyTorch (CUDA), NumPy, `JarGame_Colab_Trainer.ipynb` | Longer 20-generation evolutionary training (Stage A) and PyTorch neural network training (Stage B) |
| **Flutter Web Release Build** (`http://127.0.0.1:8080`) | Browser release bundle (`flutter build web --release`, Wasm dry-run OK) | Runs on client browser main JS thread (8,000-node alpha-beta budget) | Served via Python `http.server` (~15 MB RAM) | Flutter Web + `dart2js` release | Human playtesting, difficulty toggling, move tracking, and JSON match export without building an APK |

---

## 3. Technical Specifications

### 3.1 Game Rules Mirrored (`lib/game_logic.dart` ↔ `training/jar_game_sim.py`)
- **Board**: 5 × 5 grid (25 squares).
- **Phase 1 (Placement)**: 12 pieces per player (`X` and `O`), **2 pieces placed per turn**. Transitions to Phase 2 when both players reach 0 pieces to place; turn switches to `X`, initial movement board state is recorded, and blockade is checked immediately.
- **Phase 2 (Movement)**: Move 1 own piece orthogonally (up/down/left/right) to an adjacent empty square.
- **Custodian Capture**: Sandwiching an opponent piece between the moved piece and another friendly piece captures it (supports simultaneous multi-captures in one move).
- **Mandatory Chain Captures**: If a move captures ≥ 1 piece and the moved piece can capture again, the turn continues and the player must keep capturing with that same piece. Board history is **not** recorded mid-chain.
- **End Conditions (checked in order)**:
  1. 3-fold repetition draw (hash format: 25-char board string + `|x` or `|o`).
  2. Material depletion (0 pieces remaining).
  3. Blockade (current player has no legal orthogonal moves).

### 3.2 Issues Found in Original AI (Fixed)
1. Original `TrainingGame` (`lib/ai_trainer.dart`) placed only 1 piece/turn and skipped **all** of Phase 2 (movement, captures, chain captures, blockades).
2. Original `BotDNA.centerControlWeight` (`lib/ai_bot.dart`) was unused; center/edge scores were hardcoded.
3. Original `getBestMovementMove()` was strictly 1-ply greedy with no lookahead or chain-capture awareness.

### 3.3 AI Models & Search Engine Specifications
| Component | Specification |
|---|---|
| **Feature Vector** (`14` inputs, normalized) | `material_diff`, `mobility_diff`, `my_capture_threats`, `opp_capture_threats`, `my_liberties_diff`, `my_zero_lib_pieces`, `opp_zero_lib_pieces`, `my_adj_friendly`, `opp_adj_friendly`, `center_diff`, `edge_diff`, `corner_diff`, `is_movement_phase`, `turn_advantage` |
| **Production Model (`TinyNNUEEvaluator.v2`)** | PyTorch MLP `14 → 64 → 32 → 1` (`ReLU`, `ReLU`, `Tanh`, **3,073 params**), compiled to pure-Dart `lib/nnue_v2_weights.dart` (`33,599 bytes`), zero native ML plugins |
| **Previous Baseline (`LinearJarEvaluator`)** | 14-weight dot product retained as fallback (`training/models/baseline_weights.json`, `841 bytes`) |
| **Search Algorithm** | Alpha-Beta search with move ordering (captures first, edges/corners during placement) and chain-capture continuation (does not decrement depth mid-chain) |
| **5-Level Difficulty Ladder** | **Lv 1 Beginner** (`d=1`, `45%`) · **Lv 2 Easy** (`d=1`, `25%`) · **Lv 3 Medium** (`d=2`, `10%`) · **Lv 4 Hard** (`d=2`, `0%`) · **Lv 5 Master** (`d=3`, `0%`, placement capped at `2` — **boosted to `depth=4` on final 2 placement turns `<= 4` pieces left, with randomness disabled**) |
| **Concurrency** | Executed off the UI thread via Dart `Isolate.run` (`40,000`-node budget) on native platforms; synchronous with `8,000`-node budget on Flutter Web (`identical(0, 0.0)`) |
| **UI & Playtesting Features** | Easy (`depth=1`) / Medium (`depth=2`) / Hard (`depth=3`) toggle, scrollable live Move History strip (amber-coded chains), Export Game JSON button (clipboard + fallback dialog), **last-turn board path highlights** (numbered `1, 2, 3...` badges + red `×` capture markers), **step-by-step AI playback** (`520ms`/step), **Single vs `CHAIN ×N` summary pill**, and **Replay Last Turn** button |
| **Safety Guards** | `makeComputerMove()` stops immediately on `!moved`, caps loop iterations at `12`, and yields `50ms` between multi-step AI moves so Web never freezes |
| **Symmetry Helpers** | 8-fold dihedral symmetry (`D4`: 4 rotations × 2 flips) implemented in `jar_game_sim.py` for future dataset augmentation |

### 3.4 Colab Stage B (`TinyNNUE`) Exact Training Configuration
| Parameter | Value |
|---|---|
| **Teacher Model** | Stage A champion (`baseline_weights.json`) at `depth = 1`, `noise_eps = 0.1` |
| **Dataset Generation** | `num_games = 400`, `max_plies = 220`, `seed = 123` |
| **Exploration & Opening** | First `4` plies fully random; `8%` random move rate thereafter (`rng.random() < 0.08`) |
| **Labeling** | Final outcome from moving player's perspective (`+1.0` win, `0.0` draw, `-1.0` loss); max-ply cutoff adjudicated by remaining pieces (`12 - captured`) |
| **Network Architecture** | `Linear(14→64) → ReLU → Linear(64→32) → ReLU → Linear(32→1) → Tanh` |
| **Trainable Parameters** | **3,073** (`960 + 2,080 + 33`) |
| **Optimizer / Loss** | `AdamW` (`lr = 3e-3`, `weight_decay = 1e-4`), `MSELoss` |
| **Batch Size / Epochs** | `256` (shuffled) / `25` epochs |
| **Export Format** | Pure JSON `{"type": "mlp_14_64_32_1", "state_dict": ...}` (`91,936 bytes`) |
| **Key Diagnostic** | No train/validation split or search-score targets yet; 400 noisy depth-1 outcome games are insufficient for 3,073 parameters — explaining the `0.333` score vs the 14-weight linear model. |

### 3.5 Production Weights (`LinearJarEvaluator.defaultWeights`)
| Feature | Weight | Meaning |
|---|---:|---|
| `material_diff` | `+6.3617` | Having more pieces than the opponent is the dominant factor |
| `mobility_diff` | `+1.0953` | Prefers having more legal moves than the opponent |
| `my_capture_threats` | `+1.5287` | Rewards creating immediate capture opportunities |
| `opp_capture_threats` | `-2.7336` | Strongly avoids leaving pieces vulnerable to capture |
| `my_liberties_diff` | `+0.2576` | Slight bonus for open adjacent squares |
| `my_zero_lib_pieces` | `-1.3549` | Penalizes own pieces that are trapped/blocked |
| `opp_zero_lib_pieces` | `+0.5260` | Rewards trapping opponent pieces |
| `my_adj_friendly` | `+1.0225` | Rewards keeping friendly pieces connected/supported |
| `opp_adj_friendly` | `-1.5349` | Penalizes letting the opponent build strong formations |
| `center_diff` | `-0.1151` | Slight penalty for the center square `(2,2)` |
| `edge_diff` | `+1.9879` | Strong preference for edge squares |
| `corner_diff` | `+1.1087` | Extra preference for corner squares |
| `is_movement_phase` | `-0.0282` | Minor phase offset |
| `turn_advantage` | `+0.5254` | Slight bonus for having the move |

### 3.6 Key Files & Sizes
| Path | Size / Role |
|---|---|
| `lib/game_logic.dart` | Main Flutter game engine (updated `makeComputerMove()` to use async `Isolate` search) |
| `lib/ai_bot.dart` | `LinearJarEvaluator`, `TinyNNUEEvaluator`, Alpha-Beta search, `Isolate.run`, legacy `BotDNA` compatibility |
| `training/jar_game_sim.py` | Pure-stdlib Python rule simulator (exact 1:1 mirror of `lib/game_logic.dart`) |
| `training/test_parity.py` | Unit tests for placement, captures, chains, blockade, repetition, symmetries, rollouts |
| `training/dart_trace_gen.dart` & `verify_dart_parity.py` | Cross-language Dart → Python trace generator & verifier |
| `training/dart_traces.json` | 50 completed reference games (11,508 plies) used for parity checks |
| `training/features_and_search.py` | Shared Python 14-feature extractor, `LinearEvaluator`, alpha-beta search |
| `training/train_baseline.py` | Paired X/O evolutionary self-play trainer & throughput benchmark |
| `training/JarGame_Colab_Trainer.ipynb` | Ready-to-run Google Colab Pro+ notebook (Stage A Linear + Stage B PyTorch NNUE v1) |
| `training/train_nnue_v2.py` | NNUE v2 trainer: parallel depth-2 self-play, blended outcome+search targets, human game ingestion, game-level train/val split, Dropout/CosineLR/early stopping, paired X/O gate vs Linear |
| `training/JarGame_NNUE_v2_Colab.ipynb` | Dedicated Colab Pro+ notebook for NNUE v2 with auto-download of weights + training report |
| `training/bench_models.dart` | Dart head-to-head paired X/O benchmark comparing models |
| `training/test_dart_ai.dart` | Dart legality, strength vs Random, and async `Isolate` smoke test |
| `training/models/baseline_weights.json` | Winning Colab 20-gen Linear weights (`841 bytes`) — **currently active** |
| `training/models/baseline_weightsORGINAL.json` | Earlier local 10-gen Linear weights (`877 bytes`) |
| `training/models/nnue_weights.json` | Colab PyTorch MLP weights (`91,936 bytes`) — retained for future scaling |

---

## 4. All Test, Training & Benchmark Results (Win / Loss / Draw)

### 4.1 Rule-Parity Verification
| Test | Machine | Games / Plies | Result | Breakdown |
|---|---|---:|---|---|
| Python unit tests (`test_parity.py`) | Local | 9 test cases | **9/9 Passed** (`0.094s`) | Covers 2-piece placement, double captures, chain captures, blockade, 3-fold draw, D4 symmetries, clone independence, 25 random rollouts |
| Dart ↔ Python trace parity (`verify_dart_parity.py`) | Local & Colab | 50 games / 11,508 plies | **0 Mismatches** | 50/50 completed: `X wins = 26`, `O wins = 21`, `Draws = 3`, `chain-capture plies = 89` |

### 4.2 Training Runs
| Run | Machine | Settings | Throughput / Time | Score vs Random | Score vs Initial Heuristic |
|---|---|---|---|---|---|
| **Local Baseline (10-gen)** | Local CPU | `pop=10`, `eval_pairs=3`, `depth=1`, `max_plies=220` | `148.64 games/s` (`4,186.8 plies/s`), `37.25s`, 4 promotions | `1.000` (`W=12 D=0 L=0`) | `0.500` (`W=4 D=4 L=4`) |
| **Colab Stage A (20-gen)** | Colab Pro+ | `pop=16`, `eval_pairs=4`, `depth=1`, `max_plies=220` | `136.52s` | `1.000` (`W=12 D=0 L=0`) | **`0.708`** (`W=7 D=3 L=2`) |
| **Colab Stage B (`TinyNNUE` v1)** | Colab Tesla T4 | 400 depth-1 self-play games, 25 epochs, AdamW `lr=3e-3` | ~14.5s data gen + GPU training | Benchmarked below | Benchmarked below |
| **Colab `NNUE v2`** | Colab T4 High-RAM (`8` CPU workers + CUDA) | `4,000` depth-2 games (`221,604` pos) + `game_001.json` (4× oversampled), `0.55*outcome + 0.45*search`, `Dropout(0.1)`, Cosine LR, `85/15` game split, best epoch `32/40` (`val_mse = 0.15063`) | `270.9s` (`14.8 games/s`) | Colab gate vs Linear: **`0.594`** (`W=18 D=2 L=12`) | **0.813** vs v1 (Dart d=2) |

### 4.3 Head-to-Head Dart Engine Benchmarks (Paired X/O Games)
| Matchup | Search Depth | Total Games | Time | Score | Wins | Draws | Losses | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **NNUE v2** vs NNUE v1 | 2 | 40 | `4.49s` | **`0.813`** | 32 | 1 | 7 | **Huge jump over v1** |
| **NNUE v2** vs Colab Linear | 2 | 60 | `2.77s` | **`0.667`** | 38 | 4 | 18 | **NNUE v2 promoted to production** |
| **NNUE v2** vs Colab Linear | 3 | 40 | `6.40s` | `0.500` | 17 | 6 | 17 | Tied at depth 3 (fast in Dart: `0.16s/game`) |
| **Colab Linear** vs Local Linear | 2 | 60 | `1.43s` | **`0.558`** | 32 | 3 | 25 | Colab Linear ahead |
| **Colab Linear** vs Local Linear | 3 | 40 | `6.23s` | **`0.700`** | 27 | 2 | 11 | **Colab Linear selected** |
| Colab NNUE vs **Colab Linear** | 2 | 24 | `1.64s` | `0.333` | 7 | 2 | 15 | NNUE underfit (needs more data) |
| Colab NNUE vs Local Linear | 2 | 12 | `0.67s` | `0.292` | 3 | 1 | 8 | NNUE underfit |
| **Dart Production AI** (`AIBot`, O) vs Random (X) | 2 | 6 | — | **`1.000`** | 6 | 0 | 0 | Verified (`dart analyze`: 0 issues; async `Isolate` OK) |

### 4.4 Live Human vs AI Playtest Matches (`training/human_games/`)
| Game File | Mode / Depth | Total Plies | Winner | Captures (X / O) | End Condition | Parity Check & Highlights |
|---|---|---:|---|---|---|---|
| `game_001.json` | Hard (`depth = 3`, Colab Linear, AI = `O`, Human = `X`) | 43 | **AI (`O`)** | 2 / 10 | Blockade (double capture) | **100% live parity OK**; AI grabbed all 4 corners, executed a **2-hit chain** (plies 32–33), a **3-hit chain** (plies 37–39), and a **double-capture blockade win** (ply 43) |
| `game_002.json` | Hard (`depth = 3`, **NNUE v2**, AI = `O`, Human = `X`) | 50 | **AI (`O`)** | 2 / 11 | Blockade (1 `X` left at `(4,4)`) | **100% live parity OK**; AI hit a **3-hop / 4-piece chain** (plies 26–28) including a double capture, countered Human's 2-hit chain (31–32) with its own 2-hit chain (33–34) |
| `game_003.json` | Easy (`depth = 1`, **NNUE v2**, AI = `O`, Human = `X`) | 85 | **AI (`O`)** | 4 / 12 | Total depletion (0 `X` left) | **100% live parity OK**; even at depth 1, NNUE v2 won 12–4 (notable back-and-forth shuffling at plies 43–63 suggesting Easy could benefit from randomness/softmax) |
| `game_004.json` | Easy (`depth = 1`, `28%` variety, **NNUE v2**, AI = `O`, Human = `X`) | 48 | **Human (`X`)** | 10 / 3 | Blockade (2 `O` cornered) | **100% live parity OK**; first human victory! Calibrated Easy felt lively with zero shuffling; Human landed **4 separate 2-hit chains** |
| `game_005.json` | **Lv 3 Medium** (`depth = 2`, `10%` variety, **NNUE v2**, AI = `O`, Human = `X`) | 26 | **Human (`X`)** | 4 / 0 | Blockade (1-turn KO!) | **100% live parity OK**; AI blundered its final placement (`(1,2)`/`(4,2)`) leaving `(2,2)` open, allowing a **2-hop / 4-piece double-double chain blockade** |
| `game_006.json` | **Lv 4 Hard** (`depth = 2`, `0%` variety, **NNUE v2**, AI = `O`, Human = `X`) | 25 | **Human (`X`)** | 1 / 0 | Blockade (1-move KO!) | **100% live parity OK**; exposed final-placement horizon blindness (`depth=2` stopped before Phase 2 ply 25!). **Fixed** via `_effectiveDepth` (`depth=4` when `<=4` pieces left) |
| `game_007.json` | **Lv 4 Hard** (`depth = 2`, `horizon_fix=true`, **NNUE v2**, AI = `O`, Human = `X`) | 61 | **AI (`O`)** | 4 / 12 | Total depletion (0 `X` left) | **100% live parity OK**; night-and-day turnaround after fix! AI opened Phase 2 with a **3-hop / 4-piece chain** (plies 26–28) and won 12–4 |

*Note on speed*: The linear evaluator ran **~4–5× faster** than the NNUE in Dart (`0.17s` vs `0.67s–0.86s` per 12 games at depth 2), allowing deeper lookahead on mobile devices.

---

## 5. Plain-Language Activity Log (Non-Technical Summary)

| Date | Activity | What It Means in Plain English | Result |
|---|---|---|---|
| 2026-12-22 | Inspected the existing Jar Game app | Checked how the game rules and old computer opponent actually worked before trying to improve them. | Found that the old training code wasn't playing the real second half of the game and the bot only looked 1 move ahead. |
| 2026-12-22 | Built a practice copy of the game in Python | Created a fast, exact copy of the game rules so a computer can practice thousands of matches quickly outside the phone app. | Verified 9/9 rule tests pass. |
| 2026-12-22 | Double-checked the copy against the real app | Had the real app play 50 random games and replayed every single move in the practice copy to make sure there were zero rule mistakes. | **100% match** across all 11,508 moves (including multi-capture chains). |
| 2026-12-22 | Confirmed cloud accounts stay separate | Verified that Jar Game does not touch the `somalipolls` cloud project. | Completely separate; Colab uses Google AI Ultra only. |
| 2026-12-22 | Ran first quick training on the laptop | Let the AI play against slightly mutated versions of itself on this laptop to learn basic strategy. | Beat a random player 12 out of 12 times. |
| 2026-12-22 | Trained stronger models on Google Colab | Used Google's faster cloud computer (with a T4 graphics card) to run a longer training session and also test a small neural network. | Both trained models saved and downloaded back to the project. |
| 2026-12-22 | Held a tournament inside the real game | Made the laptop-trained bot, the Colab-trained bot, and the neural network play fair home-and-away matches (playing both sides) to see which was actually best. | The **Colab strategy bot** won clearly (**70% win/draw rate** against the laptop bot). The neural network needed way more practice games to catch up. |
| 2026-12-22 | Put the winning AI into the Jar Game app | Replaced the old weak bot with the winning Colab AI, added multi-move planning (thinking ahead), and made it think in the background so the screen stays smooth. | Clean checks, 6–0 vs random, ready to build onto a phone whenever approved. |
| 2026-12-22 | Started Git history & living documentation | Created a local Git repository and wrote this report so every future change and test result is tracked and ready to export as a PDF. | Initial commit `a471015` saved on `main`. |
| 2026-12-22 | Enriched report with Colab neural net recipe | Added exact neural network settings (3,073 parameters, training settings, and why 400 games wasn't enough yet) so future runs can improve on it systematically. | Documentation updated and committed. |
| 2026-12-22 | Connected & pushed to GitHub | Linked the local repository to `https://github.com/daacad2000/JarGame` and pushed the full project, trained weights, and this report. | Pushed to `origin/main`. |
| 2026-12-22 | Added Web playtesting, difficulty toggle & JSON export | Enabled a lightweight web version of Jar Game so we can test in the browser instead of building APKs, added Easy/Medium/Hard buttons, a live move list, a Copy JSON button, and crash/hang safety guards. | Release web build succeeded (`52.6s`) and runs smoothly on `127.0.0.1:8080`. |
| 2026-12-22 | First live Human vs Hard AI match | Played the first full match in the browser against the Hard AI and saved the exact move log for future training. | **AI won 10–2 captures** by blockade in 43 moves (2-hit & 3-hit chains + double-capture finish). |
| 2026-12-26 | Built NNUE v2 training pipeline | Upgraded the neural net trainer so it learns from thousands of smarter depth-2 games plus our real human match, uses both move-by-move scores and final winners, checks itself on held-out games, and auto-tests against the current Linear AI before saving. | Local dry-run passed (`4.5 games/s` at depth 2, 2 workers; `game_001.json` ingested cleanly). Ready to run on Colab. |
| 2026-12-26 | Trained, benchmarked & promoted NNUE v2 | Ran 4,000 games on Colab T4 High-RAM, downloaded the new neural network, tested it head-to-head inside the real game, and switched the app over to use it by default. | Beat NNUE v1 **81.3%** and Colab Linear **66.7%** (depth 2), tied at depth 3; `dart analyze` clean, `6–0` vs Random. |
| 2026-12-26 | Added move visibility & chain replay UI | Highlighted the last turn on the board with numbered path badges and red `×` capture markers, slowed AI multi-step moves to `520ms` per hop, added a single-vs-chain summary pill, amber chain chips in Move History, and a **Replay** button. | `dart analyze`: **No issues found**; `test_dart_ai.dart`: `6–0` vs Random. |
| 2026-12-26 | Second live Human vs Hard AI match (`NNUE v2`) | Played a full match against the new **NNUE v2** AI in the browser with the new move highlights and saved the JSON log (`game_002.json`). | **NNUE v2 won 11–2** by blockade in 50 moves (4-piece chain capture); 100% parity OK. |
| 2026-12-26 | Third live Human vs Easy AI match (`NNUE v2`) | Tested **Easy** mode (`depth=1`) and saved `game_003.json`. Learned that even depth 1 is still strong because of NNUE v2's smart board sense, and sometimes shuffles back-and-forth when idle. | **NNUE v2 won 12–4** (cleared all `X` pieces) in 85 moves; 100% parity OK. |
| 2026-12-26 | Calibrated Easy / Medium / Hard difficulty | Added controlled randomness and tie-break jitter (`Easy`: 28%, `Medium`: 8%, `Hard`: 0%) so Easy feels fair and stops repeating idle moves, and shut down the local web server. | `dart analyze`: **No issues found**; `test_dart_ai.dart`: `6–0` vs Random. |
| 2026-12-26 | Classic Crafted Wood board redesign | Redesigned the board with a deep walnut frame, alternating warm maple/sand squares, larger responsive 3D pawns (Obsidian vs Ivory, 78% of square with radial gradients and shadows), green valid-move dots in Phase 2, and `N left • M cap` status pills. | `dart analyze`: **No issues found**. |
| 2026-12-26 | Fourth live match — first human win! (`game_004.json`) | Tested the redesigned board and calibrated Easy mode (`depth=1`, `28%` variety). | **Human won 10–3** by trapping both `O` corners in 48 moves; 100% parity OK. |
| 2026-12-26 | Upgraded to 5-level difficulty ladder | Replaced the 3-button toggle with a compact `1 | 2 | 3 | 4 | 5` selector (**Beginner, Easy, Medium, Hard, Master**) backed by real search depth + variety settings. | `dart analyze`: **No issues found**; rebuilt release Web app. |
| 2026-12-26 | Fifth live match — 26-move Human KO (`game_005.json`) | Beat **Lv 3 Medium** in a single Phase 2 turn by exploiting a final-placement blunder at `(1,2)`/`(4,2)` with two back-to-back double captures. | **Human won 4–0** by blockade in 26 moves; 100% parity OK. Key training lesson for NNUE v3! |
| 2026-12-26 | Sixth live match (`game_006.json`) + Horizon Fix | Beat **Lv 4 Hard** in 25 moves by exposing a real blind spot: the AI stopped thinking 1 move before Phase 2 started on its final placement turn. Fixed it to look 4 moves ahead when `≤ 4` pieces remain (and skip randomness there). | **Verified fixed on both games**: now blocks `(2,2)` in `game_005` and leaves safe `(0,2)` empty in `game_006`. |
| 2026-12-26 | Seventh live match — post-fix rematch (`game_007.json`) | Rematched **Lv 4 Hard** immediately after the horizon fix. | **AI won `12–4`** (cleared all `X` pieces) in 61 moves, including a 4-piece chain capture; 100% parity OK. |

---

## 6. Future Steps (Roadmap)
- [x] Audit existing JarGame AI and rules
- [x] Build exact Python simulator and verify 100% parity (50 games / 11,508 plies)
- [x] Train baseline locally and on Google Colab Pro+ (Tesla T4)
- [x] Benchmark all models head-to-head inside Dart and integrate the winner
- [x] Initialize local Git repository on `main`
- [x] **Push to GitHub**: Added `origin` (`https://github.com/daacad2000/JarGame.git`) and pushed `main`.
- [x] **Add Difficulty Levels in UI**: Added Easy / Medium / Hard (`depth 1 / 2 / 3`) `SegmentedButton` in `lib/main.dart`, plus live Move History tracker and Export Game JSON button.
- [x] **Browser Playtest (Game 1)**: Built Flutter Web release bundle, played Human vs Hard AI (`game_001.json`: AI won 10–2 by blockade), and verified 100% live parity.
- [x] **Classic Crafted Wood Board Redesign**: Deep walnut frame, alternating maple/sand squares, responsive 3D Obsidian vs Ivory pawns (`78%` of square), emerald valid-move dots, and `left • cap` counter pills (`dart analyze`: 0 issues).
- [ ] **Build & Playtest APK**: Confirm and run `flutter build apk` once ready for Android testing.
- [x] **Build NNUE v2 Pipeline**: Created `training/train_nnue_v2.py` and `training/JarGame_NNUE_v2_Colab.ipynb` (parallel depth-2 self-play, blended targets, human game ingestion, game-level train/val split, early stopping, paired X/O gate). Local dry-run passed (`4.5 games/s`, 2 workers, depth 2).
- [x] **Run NNUE v2 on Colab & Integrate**: Trained 4,000 depth-2 games + `game_001.json` (`best_val_mse = 0.15063`), benchmarked in Dart (`0.813` vs v1, `0.667` vs Linear d=2, `0.500` vs Linear d=3), and promoted `TinyNNUEEvaluator.v2()` (`lib/nnue_v2_weights.dart`) into `lib/ai_bot.dart`.
- [ ] **Optional Tier 2**: AlphaZero-style policy+value ResNet with MCTS on Colab if pushing beyond alpha-beta.
- [ ] **PDF Export**: Convert this document (`docs/AI_TRAINING_LOG.md`) into a formatted PDF milestone report once the next phase is complete.
