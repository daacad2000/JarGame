import 'dart:convert';
import 'dart:io';
import 'dart:math';

import '../lib/ai_bot.dart';
import '../lib/game_logic.dart';

/// Head-to-head paired X/O benchmark comparing Colab-trained weights directly
/// inside the Dart engine (lib/ai_bot.dart + lib/game_logic.dart).
///
/// Run with: dart run training/bench_models.dart
void main() {
  final oldJson = jsonDecode(
      File('training/models/baseline_weightsORGINAL.json').readAsStringSync());
  final colabLinJson = jsonDecode(
      File('training/models/baseline_weights.json').readAsStringSync());
  final colabNnueJson =
      jsonDecode(File('training/models/nnue_weights.json').readAsStringSync());

  final oldLin = LinearJarEvaluator.fromJson(oldJson);
  final colabLin = LinearJarEvaluator.fromJson(colabLinJson);
  final colabNnue = TinyNNUEEvaluator.fromJson(colabNnueJson);

  _runMatchup('Colab Linear vs Local Linear', colabLin, oldLin,
      pairs: 30, depth: 2);
  _runMatchup('Colab Linear vs Local Linear', colabLin, oldLin,
      pairs: 20, depth: 3);
  _runMatchup('Colab NNUE vs Colab Linear', colabNnue, colabLin,
      pairs: 12, depth: 2);
}

void _runMatchup(
  String name,
  JarEvaluator cand,
  JarEvaluator opp, {
  required int pairs,
  required int depth,
}) {
  final sw = Stopwatch()..start();
  int wins = 0;
  int draws = 0;
  int losses = 0;

  for (int i = 0; i < pairs; i++) {
    // Pair game A: cand as X
    final outA = _playGame(cand, opp, depth: depth, seed: 500 + i);
    if (outA > 0) {
      wins++;
    } else if (outA < 0) {
      losses++;
    } else {
      draws++;
    }

    // Pair game B: cand as O
    final outB = _playGame(opp, cand, depth: depth, seed: 500 + i);
    if (outB < 0) {
      wins++;
    } else if (outB > 0) {
      losses++;
    } else {
      draws++;
    }
  }

  sw.stop();
  final total = wins + draws + losses;
  final score = (wins + 0.5 * draws) / total;
  stdout.writeln(
    '$name (d=$depth, ${total}g, ${(sw.elapsedMilliseconds / 1000).toStringAsFixed(2)}s): '
    'score=${score.toStringAsFixed(3)} (W=$wins D=$draws L=$losses)',
  );
}

int _playGame(
  JarEvaluator evalX,
  JarEvaluator evalO, {
  required int depth,
  required int seed,
  int maxPlies = 220,
}) {
  final rng = Random(seed);
  final dna = BotDNA(
    centerControlWeight: 2.0,
    adjacencyWeight: 12.0,
    blockingWeight: 10.0,
    randomness: 0.0,
  );
  final botX = AIBot(dna, PieceType.x, evaluator: evalX, searchDepth: depth);
  final botO = AIBot(dna, PieceType.o, evaluator: evalO, searchDepth: depth);
  final game = JarGame();

  for (int ply = 0; ply < maxPlies && !game.isGameOver; ply++) {
    if (ply < 4) {
      // Paired random opening plies
      final legal = game.getLegalMoves();
      game.makeMove(legal[rng.nextInt(legal.length)]);
      continue;
    }

    final bot = game.currentPlayer == PieceType.x ? botX : botO;
    final act = bot.findBestActionSync(game);
    if (act == null) break;

    if (game.currentPhase == GamePhase.placement) {
      game.makeMove(Position(act[0], act[1]));
    } else {
      if (!game.isChainCapturing) {
        game.makeMove(Position(act[0], act[1]));
      }
      game.makeMove(Position(act[2], act[3]));
    }
  }

  if (game.isGameOver) {
    if (game.isDraw || game.winner == null) return 0;
    return game.winner == PieceType.x ? 1 : -1;
  }

  final xRem = 12 - game.oCapturedCount;
  final oRem = 12 - game.xCapturedCount;
  if (xRem > oRem) return 1;
  if (oRem > xRem) return -1;
  return 0;
}
