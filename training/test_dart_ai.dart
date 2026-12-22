import 'dart:io';
import 'dart:math';

import '../lib/ai_bot.dart';
import '../lib/game_logic.dart';

/// Quick Dart verification test for the upgraded alpha-beta AIBot.
/// Run with: dart run training/test_dart_ai.dart
void main() async {
  final rng = Random(777);
  final dna = BotDNA(
    centerControlWeight: 2.0,
    adjacencyWeight: 12.0,
    blockingWeight: 10.0,
    randomness: 2.0,
  );

  int wins = 0;
  int draws = 0;
  int losses = 0;
  const int numGames = 6;

  for (int g = 0; g < numGames; g++) {
    final game = JarGame();
    final bot = AIBot(dna, PieceType.o, searchDepth: 2);
    game.aiPlayer = bot;

    for (int ply = 0; ply < 300 && !game.isGameOver; ply++) {
      if (game.currentPlayer == PieceType.o) {
        final act = bot.findBestActionSync(game);
        if (act == null) {
          stderr.writeln('ERROR: AI returned null while game active (g=$g, ply=$ply)');
          exit(1);
        }
        if (game.currentPhase == GamePhase.placement) {
          if (!game.makeMove(Position(act[0], act[1]))) {
            // Note: makeMove blocks AI player directly; test via direct search + check
          }
          // Actually apply AI move via same path as game engine:
          game.aiPlayer = null;
          final ok = game.makeMove(Position(act[0], act[1]));
          game.aiPlayer = bot;
          if (!ok) {
            stderr.writeln('ERROR: AI placement $act rejected (g=$g, ply=$ply)');
            exit(1);
          }
        } else {
          game.aiPlayer = null;
          if (!game.isChainCapturing) {
            if (!game.makeMove(Position(act[0], act[1]))) {
              stderr.writeln('ERROR: AI selection $act rejected (g=$g, ply=$ply)');
              exit(1);
            }
          }
          final ok = game.makeMove(Position(act[2], act[3]));
          game.aiPlayer = bot;
          if (!ok) {
            stderr.writeln('ERROR: AI movement $act rejected (g=$g, ply=$ply)');
            exit(1);
          }
        }
      } else {
        // Random X player
        if (game.currentPhase == GamePhase.placement) {
          final legal = game.getLegalMoves();
          if (legal.isEmpty) break;
          game.makeMove(legal[rng.nextInt(legal.length)]);
        } else {
          final moves = _getLegalMoves(game);
          if (moves.isEmpty) break;
          final mv = moves[rng.nextInt(moves.length)];
          if (!game.isChainCapturing) {
            game.makeMove(Position(mv[0], mv[1]));
          }
          game.makeMove(Position(mv[2], mv[3]));
        }
      }
    }

    if (game.isGameOver) {
      if (game.isDraw) {
        draws++;
      } else if (game.winner == PieceType.o) {
        wins++;
      } else {
        losses++;
      }
    } else {
      final xRem = 12 - game.oCapturedCount;
      final oRem = 12 - game.xCapturedCount;
      if (oRem > xRem) {
        wins++;
      } else if (xRem > oRem) {
        losses++;
      } else {
        draws++;
      }
    }
  }

  stdout.writeln('Dart AIBot(d=2, O) vs Random(X): W=$wins D=$draws L=$losses ($numGames games)');

  // Also test Isolate-backed async move generation once on a fresh game.
  final asyncGame = JarGame();
  asyncGame.makeMove(Position(0, 0));
  asyncGame.makeMove(Position(0, 1));
  final bot = AIBot(dna, PieceType.o, searchDepth: 2);
  asyncGame.aiPlayer = bot;
  final asyncAct = await bot.findBestActionAsync(asyncGame);
  if (asyncAct == null || asyncAct.length != 2) {
    stderr.writeln('ERROR: async Isolate search returned invalid action: $asyncAct');
    exit(1);
  }
  stdout.writeln('Async Isolate search OK -> first O placement: $asyncAct');
}

List<List<int>> _getLegalMoves(JarGame game) {
  final out = <List<int>>[];
  const dirs = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ];
  bool willCap(int fr, int fc, int tr, int tc) {
    final opp = game.currentPlayer == PieceType.x ? PieceType.o : PieceType.x;
    game.board[tr][tc] = game.currentPlayer;
    game.board[fr][fc] = PieceType.empty;
    bool hit = false;
    for (final d in dirs) {
      final nr = tr + d[0];
      final nc = tc + d[1];
      final fnr = tr + 2 * d[0];
      final fnc = tc + 2 * d[1];
      if (nr >= 0 && nr < 5 && nc >= 0 && nc < 5 &&
          fnr >= 0 && fnr < 5 && fnc >= 0 && fnc < 5) {
        if (game.board[nr][nc] == opp && game.board[fnr][fnc] == game.currentPlayer) {
          hit = true;
          break;
        }
      }
    }
    game.board[fr][fc] = game.currentPlayer;
    game.board[tr][tc] = PieceType.empty;
    return hit;
  }

  if (game.isChainCapturing && game.selectedPosition != null) {
    final fr = game.selectedPosition!.row;
    final fc = game.selectedPosition!.col;
    for (final d in dirs) {
      final tr = fr + d[0];
      final tc = fc + d[1];
      if (tr >= 0 && tr < 5 && tc >= 0 && tc < 5 &&
          game.board[tr][tc] == PieceType.empty &&
          willCap(fr, fc, tr, tc)) {
        out.add([fr, fc, tr, tc]);
      }
    }
    return out;
  }

  for (int r = 0; r < 5; r++) {
    for (int c = 0; c < 5; c++) {
      if (game.board[r][c] == game.currentPlayer) {
        for (final d in dirs) {
          final tr = r + d[0];
          final tc = c + d[1];
          if (tr >= 0 && tr < 5 && tc >= 0 && tc < 5 &&
              game.board[tr][tc] == PieceType.empty) {
            out.add([r, c, tr, tc]);
          }
        }
      }
    }
  }
  return out;
}
