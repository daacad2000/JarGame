import 'dart:convert';
import 'dart:io';
import 'dart:math';

import '../lib/game_logic.dart';

/// Generates deterministic random game traces directly against lib/game_logic.dart
/// so training/jar_game_sim.py can be verified step-by-step for 100% parity.
///
/// Run with:
///   dart run training/dart_trace_gen.dart
void main(List<String> args) {
  final int numGames = args.isNotEmpty ? int.parse(args[0]) : 50;
  final int maxPlies = args.length > 1 ? int.parse(args[1]) : 600;
  final Random rng = Random(20261222);

  final List<Map<String, dynamic>> games = [];

  for (int g = 0; g < numGames; g++) {
    final game = JarGame();
    final List<Map<String, dynamic>> steps = [];

    for (int ply = 0; ply < maxPlies && !game.isGameOver; ply++) {
      if (game.currentPhase == GamePhase.placement) {
        final legal = game.getLegalMoves();
        if (legal.isEmpty) break;
        final pos = legal[rng.nextInt(legal.length)];
        final ok = game.makeMove(pos);
        if (!ok) {
          stderr.writeln('ERROR: Dart rejected legal placement $pos at game $g ply $ply');
          exit(1);
        }
        steps.add({
          'phase_before': 'placement',
          'action': [pos.row, pos.col],
          'state': _snapshot(game),
        });
      } else {
        final moves = _getLegalMovementMoves(game);
        if (moves.isEmpty) break;
        final mv = moves[rng.nextInt(moves.length)];
        final from = Position(mv[0], mv[1]);
        final to = Position(mv[2], mv[3]);

        // If already chain capturing, from == selectedPosition already; otherwise select it first.
        if (!game.isChainCapturing) {
          final selOk = game.makeMove(from);
          if (!selOk) {
            stderr.writeln('ERROR: Dart rejected selection $from at game $g ply $ply');
            exit(1);
          }
        }
        final moveOk = game.makeMove(to);
        if (!moveOk) {
          stderr.writeln('ERROR: Dart rejected movement $from->$to at game $g ply $ply');
          exit(1);
        }
        steps.add({
          'phase_before': 'movement',
          'action': mv,
          'state': _snapshot(game),
        });
      }
    }

    games.add({
      'game_id': g,
      'initial_state': _snapshot(JarGame()),
      'steps': steps,
      'completed': game.isGameOver,
    });
  }

  final outFile = File('training/dart_traces.json');
  outFile.writeAsStringSync(jsonEncode({'num_games': numGames, 'games': games}));

  int totalSteps = 0;
  int completed = 0;
  for (final g in games) {
    totalSteps += (g['steps'] as List).length;
    if (g['completed'] == true) completed++;
  }
  stdout.writeln(
    'Generated $numGames games ($completed completed, $totalSteps total plies) -> ${outFile.path}',
  );
}

Map<String, dynamic> _snapshot(JarGame game) {
  final sb = StringBuffer();
  for (final row in game.board) {
    for (final p in row) {
      sb.write(game.pieceTypeToString(p));
    }
  }
  final playerStr = game.pieceTypeToString(game.currentPlayer);
  return {
    'hash': '${sb.toString()}|$playerStr',
    'phase': game.currentPhase == GamePhase.placement ? 'placement' : 'movement',
    'current_player': playerStr,
    'x_to_place': game.xPiecesToPlace,
    'o_to_place': game.oPiecesToPlace,
    'moves_in_turn': game.movesMadeInCurrentTurn,
    'x_captured': game.xCapturedCount,
    'o_captured': game.oCapturedCount,
    'is_chain_capturing': game.isChainCapturing,
    'chain_pos': game.isChainCapturing && game.selectedPosition != null
        ? [game.selectedPosition!.row, game.selectedPosition!.col]
        : null,
    'is_game_over': game.isGameOver,
    'is_draw': game.isDraw,
    'winner': game.winner == null ? null : game.pieceTypeToString(game.winner!),
  };
}

List<List<int>> _getLegalMovementMoves(JarGame game) {
  final List<List<int>> moves = [];
  const dirs = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ];

  bool willCapture(int fr, int fc, int tr, int tc) {
    final opp = game.currentPlayer == PieceType.x ? PieceType.o : PieceType.x;
    game.board[tr][tc] = game.currentPlayer;
    game.board[fr][fc] = PieceType.empty;
    bool found = false;
    for (final d in dirs) {
      final nr = tr + d[0];
      final nc = tc + d[1];
      final fnr = tr + 2 * d[0];
      final fnc = tc + 2 * d[1];
      if (nr >= 0 && nr < 5 && nc >= 0 && nc < 5 &&
          fnr >= 0 && fnr < 5 && fnc >= 0 && fnc < 5) {
        if (game.board[nr][nc] == opp && game.board[fnr][fnc] == game.currentPlayer) {
          found = true;
          break;
        }
      }
    }
    game.board[fr][fc] = game.currentPlayer;
    game.board[tr][tc] = PieceType.empty;
    return found;
  }

  if (game.isChainCapturing && game.selectedPosition != null) {
    final fr = game.selectedPosition!.row;
    final fc = game.selectedPosition!.col;
    for (final d in dirs) {
      final tr = fr + d[0];
      final tc = fc + d[1];
      if (tr >= 0 && tr < 5 && tc >= 0 && tc < 5 &&
          game.board[tr][tc] == PieceType.empty &&
          willCapture(fr, fc, tr, tc)) {
        moves.add([fr, fc, tr, tc]);
      }
    }
    return moves;
  }

  for (int r = 0; r < 5; r++) {
    for (int c = 0; c < 5; c++) {
      if (game.board[r][c] == game.currentPlayer) {
        for (final d in dirs) {
          final tr = r + d[0];
          final tc = c + d[1];
          if (tr >= 0 && tr < 5 && tc >= 0 && tc < 5 &&
              game.board[tr][tc] == PieceType.empty) {
            moves.add([r, c, tr, tc]);
          }
        }
      }
    }
  }
  return moves;
}
