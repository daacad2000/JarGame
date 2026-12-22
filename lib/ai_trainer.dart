import 'dart:math';
import 'game_logic.dart';
import 'ai_bot.dart';

// --- Simplified Game Engine for Training ---
class TrainingGame {
  List<List<PieceType>> board;
  PieceType currentPlayer = PieceType.x;
  int xPiecesToPlace = 12;
  int oPiecesToPlace = 12;
  bool isGameOver = false;
  PieceType? winner;

  TrainingGame()
      : board = List.generate(5, (_) => List.filled(5, PieceType.empty));

  void play(AIBot botX, AIBot botO) {
    // Phase 1: Placement
    while (xPiecesToPlace > 0 || oPiecesToPlace > 0) {
      AIBot currentBot = (currentPlayer == PieceType.x) ? botX : botO;
      Position? bestMove = getBestPlacement(currentBot);

      if (bestMove != null) {
        board[bestMove.row][bestMove.col] = currentPlayer;
        if (currentPlayer == PieceType.x) {
          xPiecesToPlace--;
        } else {
          oPiecesToPlace--;
        }
      } else {
        break;
      }

      currentPlayer =
          (currentPlayer == PieceType.x) ? PieceType.o : PieceType.x;
    }

    // Phase 2: Movement (Simplified Random Resolution)
    double scoreX = evaluateBoard(botX);
    double scoreO = evaluateBoard(botO);

    if (scoreX > scoreO) {
      winner = PieceType.x;
    } else if (scoreO > scoreX)
      winner = PieceType.o;
    else
      winner = null; // Draw
  }

  Position? getBestPlacement(AIBot bot) {
    List<Position> legalMoves = [];
    for (int r = 0; r < 5; r++) {
      for (int c = 0; c < 5; c++) {
        if (board[r][c] == PieceType.empty) legalMoves.add(Position(r, c));
      }
    }

    if (legalMoves.isEmpty) return null;

    Position? bestPos;
    double bestScore = -99999.0;

    for (var pos in legalMoves) {
      double score = bot.evaluatePlacement(board, pos);
      if (score > bestScore) {
        bestScore = score;
        bestPos = pos;
      }
    }
    return bestPos;
  }

  double evaluateBoard(AIBot bot) {
    double total = 0.0;
    for (int r = 0; r < 5; r++) {
      for (int c = 0; c < 5; c++) {
        if (board[r][c] == bot.myPieceType) {
          total += bot.evaluatePlacement(board, Position(r, c));
        }
      }
    }
    return total;
  }
}

// --- Genetic Algorithm ---

Future<String> runTraining(Function(String) onProgress) async {
  const int populationSize = 50;
  const int GENERATIONS = 50;
  const int gamesPerBot = 5;

  List<BotDNA> population =
      List.generate(populationSize, (_) => BotDNA.random());
  Random rng = Random();

  onProgress(
      "Starting Training: $GENERATIONS Generations, $populationSize Bots...");

  for (int gen = 0; gen < GENERATIONS; gen++) {
    await Future.delayed(const Duration(milliseconds: 10));

    Map<BotDNA, int> wins = {};
    for (var dna in population) {
      wins[dna] = 0;
    }

    // Tournament
    for (int i = 0; i < populationSize; i++) {
      BotDNA dnaA = population[i];
      for (int g = 0; g < gamesPerBot; g++) {
        BotDNA dnaB = population[rng.nextInt(populationSize)];

        TrainingGame game = TrainingGame();
        AIBot botX = AIBot(dnaA, PieceType.x);
        AIBot botO = AIBot(dnaB, PieceType.o);

        game.play(botX, botO);

        if (game.winner == PieceType.x) {
          wins[dnaA] = wins[dnaA]! + 1;
        } else if (game.winner == PieceType.o) wins[dnaB] = wins[dnaB]! + 1;
      }
    }

    // Selection
    population.sort((a, b) => (wins[b] ?? 0).compareTo(wins[a] ?? 0));

    BotDNA best = population.first;
    onProgress("Gen $gen Best: ${wins[best]} wins. DNA: $best");

    // Evolution
    List<BotDNA> nextGen = population.sublist(0, populationSize ~/ 2);

    while (nextGen.length < populationSize) {
      BotDNA parentA = nextGen[rng.nextInt(nextGen.length)];
      BotDNA parentB = nextGen[rng.nextInt(nextGen.length)];
      BotDNA child = BotDNA.crossover(parentA, parentB);
      child.mutate();
      nextGen.add(child);
    }
    population = nextGen;
  }

  return population.first.toString();
}
