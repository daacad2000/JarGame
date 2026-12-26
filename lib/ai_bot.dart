import 'dart:isolate';
import 'dart:math';

import 'game_logic.dart';
import 'nnue_v2_weights.dart';

/// Represents the "DNA" of a legacy AI bot (kept for backwards compatibility
/// with existing UI / trainer code).
class BotDNA {
  double centerControlWeight;
  double adjacencyWeight;
  double blockingWeight;
  double randomness;

  BotDNA({
    required this.centerControlWeight,
    required this.adjacencyWeight,
    required this.blockingWeight,
    required this.randomness,
  });

  factory BotDNA.random() {
    final rng = Random();
    return BotDNA(
      centerControlWeight: rng.nextDouble() * 10.0,
      adjacencyWeight: rng.nextDouble() * 10.0,
      blockingWeight: rng.nextDouble() * 10.0,
      randomness: rng.nextDouble() * 5.0,
    );
  }

  factory BotDNA.crossover(BotDNA parentA, BotDNA parentB) {
    final rng = Random();
    return BotDNA(
      centerControlWeight: rng.nextBool()
          ? parentA.centerControlWeight
          : parentB.centerControlWeight,
      adjacencyWeight:
          rng.nextBool() ? parentA.adjacencyWeight : parentB.adjacencyWeight,
      blockingWeight:
          rng.nextBool() ? parentA.blockingWeight : parentB.blockingWeight,
      randomness: rng.nextBool() ? parentA.randomness : parentB.randomness,
    );
  }

  void mutate() {
    final rng = Random();
    if (rng.nextDouble() < 0.1) centerControlWeight += (rng.nextDouble() - 0.5);
    if (rng.nextDouble() < 0.1) adjacencyWeight += (rng.nextDouble() - 0.5);
    if (rng.nextDouble() < 0.1) blockingWeight += (rng.nextDouble() - 0.5);
    if (rng.nextDouble() < 0.1) randomness += (rng.nextDouble() - 0.5);
  }

  @override
  String toString() {
    return 'Center: ${centerControlWeight.toStringAsFixed(2)}, '
        'Adj: ${adjacencyWeight.toStringAsFixed(2)}, '
        'Block: ${blockingWeight.toStringAsFixed(2)}, '
        'Rand: ${randomness.toStringAsFixed(2)}';
  }
}

/// Pure-Dart evaluator interface (matches training/features_and_search.py).
abstract class JarEvaluator {
  double evaluateFeatures(List<double> features);
}

/// 14-feature linear evaluator matching training/models/baseline_weights.json.
class LinearJarEvaluator implements JarEvaluator {
  final List<double> weights;

  const LinearJarEvaluator(this.weights);

  /// Winning weights from Colab 20-gen run (training/models/baseline_weights.json).
  /// Beat 10-gen local linear 70.0% (27W-2D-11L) at depth=3.
  static const List<double> defaultWeights = [
    6.361737523460051, // material_diff
    1.0952886425287869, // mobility_diff
    1.5287030583172845, // my_capture_threats
    -2.7335895601044604, // opp_capture_threats
    0.25764109149409936, // my_liberties_diff
    -1.3549135840921338, // my_zero_lib_pieces
    0.5260066768888056, // opp_zero_lib_pieces
    1.0224956714149767, // my_adj_friendly
    -1.534869258902618, // opp_adj_friendly
    -0.1151066395419562, // center_diff
    1.987893980218031, // edge_diff
    1.1086882084576943, // corner_diff
    -0.028209983775750333, // is_movement_phase
    0.5253681385245823, // turn_advantage
  ];

  factory LinearJarEvaluator.fromJson(Map<String, dynamic> json) {
    final raw = (json['weights'] as List).map((e) => (e as num).toDouble()).toList();
    if (raw.length != 14) {
      throw ArgumentError('Expected 14 linear weights, got ${raw.length}');
    }
    return LinearJarEvaluator(raw);
  }

  @override
  double evaluateFeatures(List<double> features) {
    double total = 0.0;
    for (int i = 0; i < weights.length; i++) {
      total += weights[i] * features[i];
    }
    return total;
  }
}

/// Pure-Dart forward pass for Colab's exported PyTorch MLP (14 -> 64 -> 32 -> 1).
/// Drop in `nnue_weights.json` from JarGame_Colab_Trainer.ipynb with zero ML plugins.
class TinyNNUEEvaluator implements JarEvaluator {
  final List<List<double>> w0;
  final List<double> b0;
  final List<List<double>> w2;
  final List<double> b2;
  final List<List<double>> w4;
  final List<double> b4;

  const TinyNNUEEvaluator({
    required this.w0,
    required this.b0,
    required this.w2,
    required this.b2,
    required this.w4,
    required this.b4,
  });

  /// Production NNUE v2 model trained on 4,000 depth-2 games + game_001.json.
  factory TinyNNUEEvaluator.v2() => const TinyNNUEEvaluator(
        w0: NNUEv2Weights.w0,
        b0: NNUEv2Weights.b0,
        w2: NNUEv2Weights.w2,
        b2: NNUEv2Weights.b2,
        w4: NNUEv2Weights.w4,
        b4: NNUEv2Weights.b4,
      );

  factory TinyNNUEEvaluator.fromJson(Map<String, dynamic> json) {
    final sd = json['state_dict'] as Map<String, dynamic>;
    List<List<double>> mat(String k) => (sd[k] as List)
        .map((r) => (r as List).map((e) => (e as num).toDouble()).toList())
        .toList();
    List<double> vec(String k) =>
        (sd[k] as List).map((e) => (e as num).toDouble()).toList();

    return TinyNNUEEvaluator(
      w0: mat('net.0.weight'),
      b0: vec('net.0.bias'),
      w2: mat('net.2.weight'),
      b2: vec('net.2.bias'),
      w4: mat('net.4.weight'),
      b4: vec('net.4.bias'),
    );
  }

  @override
  double evaluateFeatures(List<double> features) {
    // Layer 0: Linear(14 -> 64) + ReLU
    final h1 = List<double>.filled(w0.length, 0.0);
    for (int i = 0; i < w0.length; i++) {
      double s = b0[i];
      final row = w0[i];
      for (int j = 0; j < row.length; j++) {
        s += row[j] * features[j];
      }
      h1[i] = s > 0.0 ? s : 0.0;
    }

    // Layer 2: Linear(64 -> 32) + ReLU
    final h2 = List<double>.filled(w2.length, 0.0);
    for (int i = 0; i < w2.length; i++) {
      double s = b2[i];
      final row = w2[i];
      for (int j = 0; j < row.length; j++) {
        s += row[j] * h1[j];
      }
      h2[i] = s > 0.0 ? s : 0.0;
    }

    // Layer 4: Linear(32 -> 1) + Tanh
    double out = b4[0];
    final row = w4[0];
    for (int j = 0; j < row.length; j++) {
      out += row[j] * h2[j];
    }
    // Numerical tanh
    if (out > 10.0) return 1.0;
    if (out < -10.0) return -1.0;
    final e2x = exp(2.0 * out);
    return (e2x - 1.0) / (e2x + 1.0);
  }
}

class Move {
  final Position from;
  final Position to;
  Move(this.from, this.to);
}

/// Lightweight snapshot passed across Dart isolates for non-blocking AI search.
class _SearchState {
  static const List<List<int>> _dirs = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ];

  // 0 = empty, 1 = x, -1 = o
  final List<int> board;
  int currentPlayer;
  int phase; // 0 = placement, 1 = movement
  int xToPlace;
  int oToPlace;
  int movesInTurn;
  int xCaptured;
  int oCaptured;
  bool isChainCapturing;
  int chainRow;
  int chainCol;
  bool isGameOver;
  bool isDraw;
  int winner; // 0 = none, 1 = x, -1 = o
  final Map<String, int> history;

  _SearchState({
    required this.board,
    required this.currentPlayer,
    required this.phase,
    required this.xToPlace,
    required this.oToPlace,
    required this.movesInTurn,
    required this.xCaptured,
    required this.oCaptured,
    required this.isChainCapturing,
    required this.chainRow,
    required this.chainCol,
    required this.isGameOver,
    required this.isDraw,
    required this.winner,
    required this.history,
  });

  factory _SearchState.fromGame(JarGame game) {
    final flat = List<int>.filled(25, 0);
    for (int r = 0; r < 5; r++) {
      for (int c = 0; c < 5; c++) {
        final p = game.board[r][c];
        flat[r * 5 + c] = p == PieceType.x ? 1 : (p == PieceType.o ? -1 : 0);
      }
    }
    return _SearchState(
      board: flat,
      currentPlayer: game.currentPlayer == PieceType.x ? 1 : -1,
      phase: game.currentPhase == GamePhase.placement ? 0 : 1,
      xToPlace: game.xPiecesToPlace,
      oToPlace: game.oPiecesToPlace,
      movesInTurn: game.movesMadeInCurrentTurn,
      xCaptured: game.xCapturedCount,
      oCaptured: game.oCapturedCount,
      isChainCapturing: game.isChainCapturing,
      chainRow: game.isChainCapturing && game.selectedPosition != null
          ? game.selectedPosition!.row
          : -1,
      chainCol: game.isChainCapturing && game.selectedPosition != null
          ? game.selectedPosition!.col
          : -1,
      isGameOver: game.isGameOver,
      isDraw: game.isDraw,
      winner: game.winner == null ? 0 : (game.winner == PieceType.x ? 1 : -1),
      history: Map<String, int>.from(game.boardHistory),
    );
  }

  _SearchState clone() {
    return _SearchState(
      board: List<int>.from(board),
      currentPlayer: currentPlayer,
      phase: phase,
      xToPlace: xToPlace,
      oToPlace: oToPlace,
      movesInTurn: movesInTurn,
      xCaptured: xCaptured,
      oCaptured: oCaptured,
      isChainCapturing: isChainCapturing,
      chainRow: chainRow,
      chainCol: chainCol,
      isGameOver: isGameOver,
      isDraw: isDraw,
      winner: winner,
      history: Map<String, int>.from(history),
    );
  }

  static bool _inBounds(int r, int c) => r >= 0 && r < 5 && c >= 0 && c < 5;

  String _boardHash() {
    final sb = StringBuffer();
    for (int i = 0; i < 25; i++) {
      final v = board[i];
      sb.write(v == 1 ? 'x' : (v == -1 ? 'o' : '.'));
    }
    sb.write(currentPlayer == 1 ? '|x' : '|o');
    return sb.toString();
  }

  void _recordState() {
    final h = _boardHash();
    history[h] = (history[h] ?? 0) + 1;
  }

  int _countCapturesAt(int row, int col, int player, {bool apply = false}) {
    final opp = -player;
    int caps = 0;
    for (final d in _dirs) {
      final nr = row + d[0];
      final nc = col + d[1];
      final fnr = row + 2 * d[0];
      final fnc = col + 2 * d[1];
      if (_inBounds(nr, nc) && _inBounds(fnr, fnc)) {
        final ni = nr * 5 + nc;
        final fni = fnr * 5 + fnc;
        if (board[ni] == opp && board[fni] == player) {
          if (apply) {
            board[ni] = 0;
          }
          caps++;
        }
      }
    }
    return caps;
  }

  bool _willMoveCapture(int fr, int fc, int tr, int tc) {
    final fi = fr * 5 + fc;
    final ti = tr * 5 + tc;
    final p = currentPlayer;
    board[ti] = p;
    board[fi] = 0;
    final caps = _countCapturesAt(tr, tc, p, apply: false);
    board[fi] = p;
    board[ti] = 0;
    return caps > 0;
  }

  bool _canCaptureFrom(int r, int c) {
    for (final d in _dirs) {
      final tr = r + d[0];
      final tc = c + d[1];
      if (_inBounds(tr, tc) && board[tr * 5 + tc] == 0) {
        if (_willMoveCapture(r, c, tr, tc)) return true;
      }
    }
    return false;
  }

  bool _hasLegalMoves(int player) {
    for (int r = 0; r < 5; r++) {
      for (int c = 0; c < 5; c++) {
        if (board[r * 5 + c] == player) {
          for (final d in _dirs) {
            final tr = r + d[0];
            final tc = c + d[1];
            if (_inBounds(tr, tc) && board[tr * 5 + tc] == 0) {
              return true;
            }
          }
        }
      }
    }
    return false;
  }

  void _checkGameOver() {
    final h = _boardHash();
    if ((history[h] ?? 0) >= 3) {
      isGameOver = true;
      isDraw = true;
      winner = 0;
      return;
    }
    final xRem = 12 - oCaptured;
    final oRem = 12 - xCaptured;
    if (xRem == 0) {
      isGameOver = true;
      winner = -1;
      return;
    }
    if (oRem == 0) {
      isGameOver = true;
      winner = 1;
      return;
    }
    if (!_hasLegalMoves(currentPlayer)) {
      isGameOver = true;
      winner = -currentPlayer;
    }
  }

  List<List<int>> getLegalActions() {
    if (isGameOver) return const [];
    final out = <List<int>>[];
    if (phase == 0) {
      for (int r = 0; r < 5; r++) {
        for (int c = 0; c < 5; c++) {
          if (board[r * 5 + c] == 0) out.add([r, c]);
        }
      }
      return out;
    }

    if (isChainCapturing && chainRow >= 0) {
      for (final d in _dirs) {
        final tr = chainRow + d[0];
        final tc = chainCol + d[1];
        if (_inBounds(tr, tc) &&
            board[tr * 5 + tc] == 0 &&
            _willMoveCapture(chainRow, chainCol, tr, tc)) {
          out.add([chainRow, chainCol, tr, tc]);
        }
      }
      return out;
    }

    for (int r = 0; r < 5; r++) {
      for (int c = 0; c < 5; c++) {
        if (board[r * 5 + c] == currentPlayer) {
          for (final d in _dirs) {
            final tr = r + d[0];
            final tc = c + d[1];
            if (_inBounds(tr, tc) && board[tr * 5 + tc] == 0) {
              out.add([r, c, tr, tc]);
            }
          }
        }
      }
    }
    return out;
  }

  void applyAction(List<int> action) {
    if (phase == 0) {
      final r = action[0];
      final c = action[1];
      board[r * 5 + c] = currentPlayer;
      if (currentPlayer == 1) {
        xToPlace--;
      } else {
        oToPlace--;
      }
      if (xToPlace == 0 && oToPlace == 0) {
        phase = 1;
        movesInTurn = 0;
        currentPlayer = -currentPlayer;
        _recordState();
        _checkGameOver();
        return;
      }
      movesInTurn++;
      if (movesInTurn >= 2) {
        movesInTurn = 0;
        currentPlayer = -currentPlayer;
      }
      return;
    }

    final fr = action[0];
    final fc = action[1];
    final tr = action[2];
    final tc = action[3];
    board[tr * 5 + tc] = currentPlayer;
    board[fr * 5 + fc] = 0;
    final caps = _countCapturesAt(tr, tc, currentPlayer, apply: true);
    if (caps > 0) {
      if (currentPlayer == 1) {
        xCaptured += caps;
      } else {
        oCaptured += caps;
      }
    }
    if (caps > 0 && _canCaptureFrom(tr, tc)) {
      isChainCapturing = true;
      chainRow = tr;
      chainCol = tc;
      return;
    }
    isChainCapturing = false;
    chainRow = -1;
    chainCol = -1;
    currentPlayer = -currentPlayer;
    _recordState();
    _checkGameOver();
  }

  double outcomeFor(int player) {
    if (isDraw || winner == 0) return 0.0;
    return winner == player ? 1.0 : -1.0;
  }

  List<double> extractFeatures(int player) {
    int myPieces = 0;
    int oppPieces = 0;
    int myMoves = 0;
    int oppMoves = 0;
    int myCapThreats = 0;
    int oppCapThreats = 0;
    int myZeroLib = 0;
    int oppZeroLib = 0;
    int myAdj = 0;
    int oppAdj = 0;
    double centerDiff = 0.0;
    double edgeDiff = 0.0;
    double cornerDiff = 0.0;

    for (int r = 0; r < 5; r++) {
      for (int c = 0; c < 5; c++) {
        final p = board[r * 5 + c];
        if (p == 0) continue;
        final isMe = p == player;
        final sign = isMe ? 1.0 : -1.0;

        if (isMe) {
          myPieces++;
        } else {
          oppPieces++;
        }

        if (r == 2 && c == 2) centerDiff += sign;
        final isEdge = r == 0 || r == 4 || c == 0 || c == 4;
        if (isEdge) {
          edgeDiff += sign;
          if ((r == 0 || r == 4) && (c == 0 || c == 4)) {
            cornerDiff += sign;
          }
        }

        int libs = 0;
        for (final d in _dirs) {
          final nr = r + d[0];
          final nc = c + d[1];
          if (!_inBounds(nr, nc)) continue;
          final ni = nr * 5 + nc;
          final np = board[ni];
          if (np == 0) {
            libs++;
            board[ni] = p;
            board[r * 5 + c] = 0;
            if (_countCapturesAt(nr, nc, p, apply: false) > 0) {
              if (isMe) {
                myCapThreats++;
              } else {
                oppCapThreats++;
              }
            }
            board[r * 5 + c] = p;
            board[ni] = 0;
          } else if (np == p && (d[0] > 0 || d[1] > 0)) {
            if (isMe) {
              myAdj++;
            } else {
              oppAdj++;
            }
          }
        }

        if (isMe) {
          myMoves += libs;
          if (libs == 0) myZeroLib++;
        } else {
          oppMoves += libs;
          if (libs == 0) oppZeroLib++;
        }
      }
    }

    final double matDiff;
    if (phase == 1) {
      final myRem = 12 - (player == 1 ? oCaptured : xCaptured);
      final oppRem = 12 - (player == 1 ? xCaptured : oCaptured);
      matDiff = (myRem - oppRem) / 12.0;
    } else {
      matDiff = (myPieces - oppPieces) / 12.0;
    }

    return [
      matDiff,
      (myMoves - oppMoves) / 16.0,
      myCapThreats / 6.0,
      oppCapThreats / 6.0,
      (myMoves - oppMoves) / 24.0,
      myZeroLib / 6.0,
      oppZeroLib / 6.0,
      myAdj / 16.0,
      oppAdj / 16.0,
      centerDiff,
      edgeDiff / 12.0,
      cornerDiff / 4.0,
      phase == 1 ? 1.0 : 0.0,
      currentPlayer == player ? 1.0 : -1.0,
    ];
  }

  double moveOrderKey(List<int> action) {
    if (action.length == 2) {
      final r = action[0];
      final c = action[1];
      double score = 0.0;
      if (r == 0 || r == 4 || c == 0 || c == 4) score += 1.0;
      if (r == 2 && c == 2) score -= 1.5;
      for (final d in _dirs) {
        final nr = r + d[0];
        final nc = c + d[1];
        if (_inBounds(nr, nc) && board[nr * 5 + nc] != 0) score += 0.5;
      }
      return score;
    }
    return _willMoveCapture(action[0], action[1], action[2], action[3])
        ? 100.0
        : 0.0;
  }
}

class _NodeBudget {
  int remaining;
  _NodeBudget(this.remaining);
}

double _alphabeta(
  _SearchState state,
  int depth,
  double alpha,
  double beta,
  int rootPlayer,
  JarEvaluator evaluator,
  _NodeBudget budget,
) {
  budget.remaining--;
  if (state.isGameOver) return state.outcomeFor(rootPlayer) * 1000.0;
  if (depth <= 0 || budget.remaining <= 0) {
    return evaluator.evaluateFeatures(state.extractFeatures(rootPlayer));
  }
  final legal = state.getLegalActions();
  if (legal.isEmpty) {
    return evaluator.evaluateFeatures(state.extractFeatures(rootPlayer));
  }

  if (depth >= 2 && legal.length > 1) {
    legal.sort((a, b) => state.moveOrderKey(b).compareTo(state.moveOrderKey(a)));
  }

  final maximizing = state.currentPlayer == rootPlayer;
  if (maximizing) {
    double value = -1e18;
    for (final act in legal) {
      final child = state.clone();
      child.applyAction(act);
      final nextDepth = child.isChainCapturing && budget.remaining > 100
          ? depth
          : depth - 1;
      final score = _alphabeta(
          child, nextDepth, alpha, beta, rootPlayer, evaluator, budget);
      if (score > value) value = score;
      if (value > alpha) alpha = value;
      if (alpha >= beta || budget.remaining <= 0) break;
    }
    return value;
  }

  double value = 1e18;
  for (final act in legal) {
    final child = state.clone();
    child.applyAction(act);
    final nextDepth = child.isChainCapturing && budget.remaining > 100
        ? depth
        : depth - 1;
    final score = _alphabeta(
        child, nextDepth, alpha, beta, rootPlayer, evaluator, budget);
    if (score < value) value = score;
    if (value < beta) beta = value;
    if (beta <= alpha || budget.remaining <= 0) break;
  }
  return value;
}

List<int>? _searchBestAction(
  _SearchState state,
  JarEvaluator evaluator,
  int depth, {
  int maxNodes = 25000,
  double randomMoveProb = 0.0,
}) {
  final legal = state.getLegalActions();
  if (legal.isEmpty) return null;
  if (legal.length == 1) return legal.first;

  final rng = randomMoveProb > 0.0 ? Random() : null;
  final inEndPlacement =
      state.phase == 0 && (state.xToPlace + state.oToPlace) <= 4;
  if (rng != null && !inEndPlacement && rng.nextDouble() < randomMoveProb) {
    return legal[rng.nextInt(legal.length)];
  }

  List<List<int>> candidates = legal;
  if (state.phase == 0 && depth >= 2 && legal.length > 10) {
    legal.sort((a, b) => state.moveOrderKey(b).compareTo(state.moveOrderKey(a)));
    candidates = legal.sublist(0, 10);
  }

  final rootPlayer = state.currentPlayer;
  final budget = _NodeBudget(maxNodes);
  List<int> bestAct = candidates.first;
  double bestScore = -1e18;

  for (final act in candidates) {
    if (budget.remaining <= 0) break;
    final child = state.clone();
    child.applyAction(act);
    final nextDepth = child.isChainCapturing ? depth : depth - 1;
    double score = _alphabeta(
        child, nextDepth, -1e18, 1e18, rootPlayer, evaluator, budget);
    if (rng != null) {
      // Slight tie-break jitter prevents repetitive back-and-forth shuffling
      score += rng.nextDouble() * 0.08;
    }
    if (score > bestScore) {
      bestScore = score;
      bestAct = act;
    }
  }
  return bestAct;
}

/// Main AI bot used by JarGame. Supports both legacy calls (for ai_trainer.dart)
/// and the new alpha-beta + pure-Dart evaluator (non-blocking via Isolate.run).
class AIBot {
  final BotDNA dna;
  final PieceType myPieceType;
  final JarEvaluator evaluator;
  final int searchDepth;
  final double randomMoveProb;

  AIBot(
    this.dna,
    this.myPieceType, {
    JarEvaluator? evaluator,
    this.searchDepth = 3,
    this.randomMoveProb = 0.0,
  }) : evaluator = evaluator ?? TinyNNUEEvaluator.v2();

  int _effectiveDepth(_SearchState state) {
    if (state.phase == 0) {
      final empties = state.xToPlace + state.oToPlace;
      // On the last 2 placement turns (<= 4 pieces left), search through the
      // Phase 2 transition so the AI never hands over a 1-move blockade win.
      if (empties <= 4 && searchDepth >= 2) {
        return max(searchDepth, 4);
      }
      return min(searchDepth, 2);
    }
    return searchDepth;
  }

  /// Compute the best placement or movement action off the UI thread on native
  /// platforms, and synchronously on Web where Isolate.run is unsupported.
  Future<List<int>?> findBestActionAsync(JarGame game) async {
    final state = _SearchState.fromGame(game);
    final eval = evaluator;
    final depth = _effectiveDepth(state);
    final rProb = randomMoveProb;
    if (identical(0, 0.0)) {
      return _searchBestAction(
        state,
        eval,
        depth,
        maxNodes: 8000,
        randomMoveProb: rProb,
      );
    }
    return Isolate.run(
      () => _searchBestAction(
        state,
        eval,
        depth,
        maxNodes: 40000,
        randomMoveProb: rProb,
      ),
    );
  }

  /// Synchronous search helper (used by CLI tests and fallback paths).
  List<int>? findBestActionSync(JarGame game) {
    final state = _SearchState.fromGame(game);
    final depth = _effectiveDepth(state);
    return _searchBestAction(state, evaluator, depth);
  }

  /// Legacy placement evaluation kept for ai_trainer.dart compatibility.
  double evaluatePlacement(List<List<PieceType>> board, Position pos) {
    double score = 0.0;
    if (pos.row == 2 && pos.col == 2) score -= dna.centerControlWeight * 2.0;
    if (pos.row == 0 || pos.row == 4 || pos.col == 0 || pos.col == 4) {
      score += 5.0;
    }

    final neighbors = [
      Position(pos.row - 1, pos.col),
      Position(pos.row + 1, pos.col),
      Position(pos.row, pos.col - 1),
      Position(pos.row, pos.col + 1),
    ];

    int emptyNeighbors = 0;
    for (final n in neighbors) {
      if (_isValid(n)) {
        final p = board[n.row][n.col];
        if (p == myPieceType) {
          score += dna.adjacencyWeight;
        } else if (p == PieceType.empty) {
          emptyNeighbors++;
        } else {
          score += dna.blockingWeight;
        }
      }
    }

    if (emptyNeighbors == 0) score -= 50.0;
    if (emptyNeighbors == 1) score -= 20.0;
    score += emptyNeighbors * 2.0;
    score += Random().nextDouble() * dna.randomness;
    return score;
  }

  /// Legacy 1-ply movement API upgraded to use the new alpha-beta evaluator
  /// when no full JarGame context is provided.
  Move? getBestMovementMove(List<List<PieceType>> board) {
    final game = JarGame();
    game.board = board.map((r) => List<PieceType>.from(r)).toList();
    game.currentPhase = GamePhase.movement;
    game.currentPlayer = myPieceType;
    game.xPiecesToPlace = 0;
    game.oPiecesToPlace = 0;
    final act = _searchBestAction(
      _SearchState.fromGame(game),
      evaluator,
      min(searchDepth, 2),
    );
    if (act == null || act.length != 4) return null;
    return Move(Position(act[0], act[1]), Position(act[2], act[3]));
  }

  bool _isValid(Position p) {
    return p.row >= 0 && p.row < 5 && p.col >= 0 && p.col < 5;
  }
}
