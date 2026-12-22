import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'ai_bot.dart';
import 'ai_trainer.dart';
import 'game_logic.dart';

void main() {
  runApp(const MyApp());
}

enum AIDifficulty {
  easy('Easy', 1),
  medium('Medium', 2),
  hard('Hard', 3);

  final String label;
  final int searchDepth;
  const AIDifficulty(this.label, this.searchDepth);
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
  final ScrollController _moveScrollController = ScrollController();
  String _trainingStatus = "Initializing...";
  bool isVsComputer = false;
  AIDifficulty _difficulty = AIDifficulty.hard;

  // Legacy DNA kept for ai_trainer.dart compatibility
  final BotDNA trainedDNA = BotDNA(
    centerControlWeight: 2.0,
    adjacencyWeight: 12.0,
    blockingWeight: 10.0,
    randomness: 2.0,
  );

  @override
  void initState() {
    super.initState();
    game = JarGame();
  }

  @override
  void dispose() {
    _moveScrollController.dispose();
    super.dispose();
  }

  void _scrollMovesToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_moveScrollController.hasClients) {
        _moveScrollController.animateTo(
          _moveScrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _handleTap(int row, int col) async {
    if (game.isGameOver) return;

    bool moveMade = false;
    setState(() {
      moveMade = game.makeMove(Position(row, col));
    });
    if (moveMade) _scrollMovesToBottom();

    if (moveMade && isVsComputer && !game.isGameOver) {
      await Future.delayed(const Duration(milliseconds: 100));
      await game.makeComputerMove();
      if (!mounted) return;
      setState(() {});
      _scrollMovesToBottom();
    }
  }

  void _toggleAI() {
    setState(() {
      isVsComputer = !isVsComputer;
      game.resetGame();
      if (isVsComputer) {
        game.enableAI(trainedDNA, searchDepth: _difficulty.searchDepth);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              "AI Enabled ('O', ${_difficulty.label} - depth ${_difficulty.searchDepth})",
            ),
          ),
        );
      } else {
        game.aiPlayer = null;
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text("2-Player Mode Enabled")),
        );
      }
    });
  }

  void _setDifficulty(AIDifficulty diff) {
    setState(() {
      _difficulty = diff;
      if (isVsComputer) {
        game.enableAI(trainedDNA, searchDepth: diff.searchDepth);
      }
    });
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text("Difficulty: ${diff.label} (depth ${diff.searchDepth})"),
        duration: const Duration(seconds: 1),
      ),
    );
  }

  Future<void> _exportGameJson() async {
    final data = game.exportGameLog(
      vsComputer: isVsComputer,
      difficulty: _difficulty.name,
    );
    final pretty = const JsonEncoder.withIndent('  ').convert(data);
    await Clipboard.setData(ClipboardData(text: pretty));
    if (!mounted) return;

    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Game Log Exported (JSON)'),
        content: SizedBox(
          width: 480,
          height: 320,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                'Copied to clipboard. You can also select and copy it below:',
                style: TextStyle(fontSize: 12, color: Colors.black54),
              ),
              const SizedBox(height: 8),
              Expanded(
                child: Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(
                    color: Colors.grey.shade100,
                    border: Border.all(color: Colors.grey.shade300),
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: SingleChildScrollView(
                    child: SelectableText(
                      pretty,
                      style: const TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11,
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
        actions: [
          TextButton(
            onPressed: () async {
              await Clipboard.setData(ClipboardData(text: pretty));
              if (!context.mounted) return;
              ScaffoldMessenger.of(context).showSnackBar(
                const SnackBar(
                  content: Text('Copied JSON to clipboard!'),
                  duration: Duration(seconds: 1),
                ),
              );
            },
            child: const Text('Copy Again'),
          ),
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('Close'),
          ),
        ],
      ),
    );
  }

  void _runAITraining() async {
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
            Text(_trainingStatus),
          ],
        ),
      ),
    );

    String result = await runTraining((status) {
      setState(() {
        _trainingStatus = status;
      });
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
    Navigator.of(context).pop();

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
            icon: const Icon(Icons.download),
            onPressed: _exportGameJson,
            tooltip: 'Export Game JSON',
          ),
          IconButton(
            icon: const Icon(Icons.psychology),
            onPressed: _runAITraining,
            tooltip: 'Train AI (Legacy)',
          ),
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: () {
              setState(() {
                game.resetGame();
                if (isVsComputer) {
                  game.enableAI(
                    trainedDNA,
                    searchDepth: _difficulty.searchDepth,
                  );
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
            padding: const EdgeInsets.fromLTRB(16, 12, 16, 8),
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
                const SizedBox(height: 8),
                if (isVsComputer)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 8),
                    child: SegmentedButton<AIDifficulty>(
                      segments: AIDifficulty.values
                          .map(
                            (d) => ButtonSegment<AIDifficulty>(
                              value: d,
                              label: Text(d.label),
                            ),
                          )
                          .toList(),
                      selected: {_difficulty},
                      onSelectionChanged: (sel) => _setDifficulty(sel.first),
                    ),
                  ),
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
                    final isSelected = game.selectedPosition != null &&
                        game.selectedPosition!.row == row &&
                        game.selectedPosition!.col == col;

                    return GestureDetector(
                      onTap: () => _handleTap(row, col),
                      child: Container(
                        margin: const EdgeInsets.all(2.0),
                        decoration: BoxDecoration(
                          color: Colors.brown[100],
                          border: Border.all(
                            color: isSelected ? Colors.green : Colors.brown,
                            width: isSelected ? 3.0 : 1.0,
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
          _buildMoveTracker(),
        ],
      ),
    );
  }

  Widget _buildMoveTracker() {
    final moves = game.moveLog;
    return Container(
      height: 110,
      width: double.infinity,
      margin: const EdgeInsets.fromLTRB(12, 4, 12, 10),
      padding: const EdgeInsets.all(8),
      decoration: BoxDecoration(
        color: Colors.brown.shade50,
        border: Border.all(color: Colors.brown.shade200),
        borderRadius: BorderRadius.circular(8),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Move History (${moves.length})',
                style: const TextStyle(
                  fontWeight: FontWeight.bold,
                  fontSize: 12,
                ),
              ),
              if (moves.isNotEmpty)
                TextButton.icon(
                  onPressed: _exportGameJson,
                  icon: const Icon(Icons.copy, size: 14),
                  label: const Text('Copy JSON', style: TextStyle(fontSize: 11)),
                  style: TextButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(horizontal: 6),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 4),
          Expanded(
            child: moves.isEmpty
                ? const Text(
                    'No moves yet.',
                    style: TextStyle(fontSize: 12, color: Colors.black54),
                  )
                : ListView.builder(
                    controller: _moveScrollController,
                    scrollDirection: Axis.horizontal,
                    itemCount: moves.length,
                    itemBuilder: (context, index) {
                      final m = moves[index];
                      final isLast = index == moves.length - 1;
                      final isX = m['player'] == 'x';
                      return Container(
                        margin: const EdgeInsets.only(right: 6),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 4,
                        ),
                        decoration: BoxDecoration(
                          color: isLast
                              ? Colors.brown.shade200
                              : (isX ? Colors.white : Colors.grey.shade200),
                          border: Border.all(
                            color: isLast ? Colors.brown : Colors.brown.shade300,
                          ),
                          borderRadius: BorderRadius.circular(6),
                        ),
                        child: Center(
                          child: Text(
                            '#${m['ply']} ${m['label']}',
                            style: TextStyle(
                              fontSize: 11,
                              fontWeight:
                                  isLast ? FontWeight.bold : FontWeight.normal,
                            ),
                          ),
                        ),
                      );
                    },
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
        Row(
          children: List.generate(
            count,
            (index) => Container(
              margin: const EdgeInsets.symmetric(horizontal: 2),
              width: 15,
              height: 15,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: player == PieceType.x ? Colors.white : Colors.black,
                border: Border.all(color: Colors.black),
              ),
            ),
          ),
        ),
      ],
    );
  }
}
