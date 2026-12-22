import 'package:flutter/material.dart';
import 'game_logic.dart';
import 'ai_trainer.dart';
import 'ai_bot.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Jar Game',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.brown),
        useMaterial3: true,
      ),
      home: const JarGamePage(),
    );
  }
}

class JarGamePage extends StatefulWidget {
  const JarGamePage({super.key});

  @override
  State<JarGamePage> createState() => _JarGamePageState();
}

class _JarGamePageState extends State<JarGamePage> {
  late JarGame game;
  String _trainingStatus = "Initializing...";
  bool isVsComputer = false;

  // DNA Adjusted for "Don't get blocked" strategy
  final BotDNA trainedDNA = BotDNA(
    centerControlWeight: 2.0, // Reduced from 9.23
    adjacencyWeight: 12.0, // Increased to prioritize fortresses
    blockingWeight: 10.0,
    randomness: 2.0,
  );

  @override
  void initState() {
    super.initState();
    game = JarGame();
  }

  void _handleTap(int row, int col) async {
    if (game.isGameOver) return;

    // Human Move
    bool moveMade = false;
    setState(() {
      moveMade = game.makeMove(Position(row, col));
    });

    // AI Move (if enabled and it's AI's turn)
    if (moveMade && isVsComputer && !game.isGameOver) {
      // Wait a bit for UI to update
      await Future.delayed(const Duration(milliseconds: 100));

      await game.makeComputerMove();
      setState(() {
        // Update UI after AI moves
      });
    }
  }

  void _toggleAI() {
    setState(() {
      isVsComputer = !isVsComputer;
      game.resetGame();
      if (isVsComputer) {
        game.enableAI(trainedDNA);
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text("AI Opponent Enabled (Playing as 'O')")),
        );
      } else {
        game.aiPlayer = null;
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text("2-Player Mode Enabled")),
        );
      }
    });
  }

  void _runAITraining() async {
    showDialog(
      context: context,
      barrierDismissible: false,
      builder: (context) {
        return StatefulBuilder(
          builder: (context, setState) {
            return AlertDialog(
              title: const Text("Training AI..."),
              content: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const CircularProgressIndicator(),
                  const SizedBox(height: 20),
                  Text(_trainingStatus),
                ],
              ),
            );
          },
        );
      },
    );

    String result = await runTraining((status) {
      setState(() {
        _trainingStatus = status;
      });
      // Close and reopen dialog to update text (simple hack)
      Navigator.of(context).pop();
      showDialog(
        context: context,
        barrierDismissible: false,
        builder: (context) => AlertDialog(
          title: const Text("Training AI..."),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const CircularProgressIndicator(),
              const SizedBox(height: 20),
              Text(status),
            ],
          ),
        ),
      );
    });

    if (!mounted) return;
    Navigator.of(context).pop(); // Close progress dialog

    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text("Training Complete!"),
        content: SelectableText("Best DNA Found:\n$result"),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text("OK"),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
        title: const Text('Jar Game'),
        actions: [
          IconButton(
            icon: Icon(isVsComputer ? Icons.computer : Icons.person),
            onPressed: _toggleAI,
            tooltip: isVsComputer ? 'Switch to 2-Player' : 'Play vs Computer',
          ),
          IconButton(
            icon: const Icon(Icons.psychology),
            onPressed: _runAITraining,
            tooltip: 'Train AI',
          ),
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: () {
              setState(() {
                game.resetGame();
                if (isVsComputer) {
                  game.enableAI(trainedDNA);
                }
              });
            },
            tooltip: 'Reset Game',
          ),
        ],
      ),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.all(16.0),
            child: Column(
              children: [
                Text(
                  game.gameMessage,
                  style: Theme.of(context).textTheme.titleMedium?.copyWith(
                        color: game.isGameOver
                            ? (game.isDraw ? Colors.orange : Colors.red)
                            : null,
                        fontWeight: game.isGameOver ? FontWeight.bold : null,
                      ),
                  textAlign: TextAlign.center,
                ),
                const SizedBox(height: 10),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                  children: [
                    _buildCaptureInfo(PieceType.x, game.xCapturedCount),
                    _buildCaptureInfo(PieceType.o, game.oCapturedCount),
                  ],
                ),
              ],
            ),
          ),
          Expanded(
            child: Center(
              child: AspectRatio(
                aspectRatio: 1.0,
                child: GridView.builder(
                  physics: const NeverScrollableScrollPhysics(),
                  gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
                    crossAxisCount: 5,
                  ),
                  itemCount: 25,
                  itemBuilder: (context, index) {
                    int row = index ~/ 5;
                    int col = index % 5;
                    PieceType piece = game.board[row][col];

                    return GestureDetector(
                      onTap: () => _handleTap(row, col),
                      child: Container(
                        margin: const EdgeInsets.all(2.0),
                        decoration: BoxDecoration(
                          color: Colors.brown[100],
                          border: Border.all(
                            color: (game.selectedPosition != null &&
                                    game.selectedPosition!.row == row &&
                                    game.selectedPosition!.col == col)
                                ? Colors.green
                                : Colors.brown,
                            width: (game.selectedPosition != null &&
                                    game.selectedPosition!.row == row &&
                                    game.selectedPosition!.col == col)
                                ? 3.0
                                : 1.0,
                          ),
                        ),
                        child: Center(
                          child: _buildPieceWidget(piece),
                        ),
                      ),
                    );
                  },
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPieceWidget(PieceType piece) {
    if (piece == PieceType.empty) return const SizedBox();

    return Container(
      width: 40,
      height: 40,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        color: piece == PieceType.x ? Colors.black : Colors.white,
        border: Border.all(color: Colors.black),
      ),
      child: Center(
        child: Text(
          piece == PieceType.x ? 'X' : 'O',
          style: TextStyle(
            color: piece == PieceType.x ? Colors.white : Colors.black,
            fontWeight: FontWeight.bold,
          ),
        ),
      ),
    );
  }

  Widget _buildCaptureInfo(PieceType player, int count) {
    return Row(
      children: [
        Text(
          "Captured by ${player == PieceType.x ? 'X' : 'O'}: ",
          style: const TextStyle(fontWeight: FontWeight.bold),
        ),
        // Simple visual representation: row of small circles
        Row(
          children: List.generate(
            count,
            (index) => Container(
              margin: const EdgeInsets.symmetric(horizontal: 2),
              width: 15,
              height: 15,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: player == PieceType.x
                    ? Colors.white
                    : Colors.black, // Shows what they captured (opposite color)
                border: Border.all(color: Colors.black),
              ),
            ),
          ),
        ),
      ],
    );
  }
}
