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
  easy('Easy', 1, 0.28),
  medium('Medium', 2, 0.08),
  hard('Hard', 3, 0.0);

  final String label;
  final int searchDepth;
  final double randomMoveProb;
  const AIDifficulty(this.label, this.searchDepth, this.randomMoveProb);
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
  bool _isReplaying = false;
  int? _replayStepCount; // null = show full last turn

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
    if (game.isGameOver || _isReplaying) return;

    setState(() {
      _replayStepCount = null;
    });

    bool moveMade = false;
    setState(() {
      moveMade = game.makeMove(Position(row, col));
    });
    if (moveMade) _scrollMovesToBottom();

    if (moveMade && isVsComputer && !game.isGameOver) {
      await Future.delayed(const Duration(milliseconds: 100));
      await game.makeComputerMove(
        onStep: () {
          if (!mounted) return;
          setState(() {});
          _scrollMovesToBottom();
        },
        stepDelay: const Duration(milliseconds: 520),
      );
      if (!mounted) return;
      setState(() {});
      _scrollMovesToBottom();
    }
  }

  Future<void> _replayLastTurn() async {
    if (_isReplaying || game.lastTurnMoves.isEmpty) return;
    setState(() {
      _isReplaying = true;
      _replayStepCount = 0;
    });
    for (int i = 1; i <= game.lastTurnMoves.length; i++) {
      await Future.delayed(const Duration(milliseconds: 520));
      if (!mounted) return;
      setState(() {
        _replayStepCount = i;
      });
    }
    await Future.delayed(const Duration(milliseconds: 700));
    if (!mounted) return;
    setState(() {
      _isReplaying = false;
      _replayStepCount = null;
    });
  }

  _CellHighlight _cellHighlight(int row, int col) {
    final allMoves = game.lastTurnMoves;
    if (allMoves.isEmpty) return const _CellHighlight();

    final limit = _replayStepCount == null
        ? allMoves.length
        : _replayStepCount!.clamp(0, allMoves.length);
    if (limit == 0) return const _CellHighlight();

    final visible = allMoves.sublist(0, limit);
    final bool isChain = game.lastTurnWasChain;
    bool isOrigin = false;
    bool isFinal = false;
    int? stepBadge;
    bool isCaptured = false;

    for (int i = 0; i < visible.length; i++) {
      final m = visible[i];
      final act = m['action'] as List;
      if (m['phase'] == 'placement') {
        if (act[0] == row && act[1] == col) {
          stepBadge = i + 1;
          if (i == visible.length - 1) isFinal = true;
        }
      } else {
        if (i == 0 && act[0] == row && act[1] == col) {
          isOrigin = true;
        }
        if (act[2] == row && act[3] == col) {
          stepBadge = i + 1;
          if (i == visible.length - 1) isFinal = true;
        }
        final capPos = m['captured_positions'] as List?;
        if (capPos != null) {
          for (final cp in capPos) {
            if (cp[0] == row && cp[1] == col) {
              isCaptured = true;
            }
          }
        }
      }
    }

    return _CellHighlight(
      isOrigin: isOrigin,
      isFinal: isFinal,
      isChain: isChain,
      stepBadge: stepBadge,
      isCaptured: isCaptured,
    );
  }

  void _toggleAI() {
    setState(() {
      isVsComputer = !isVsComputer;
      game.resetGame();
      if (isVsComputer) {
        game.enableAI(
          trainedDNA,
          searchDepth: _difficulty.searchDepth,
          randomMoveProb: _difficulty.randomMoveProb,
        );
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
        game.enableAI(
          trainedDNA,
          searchDepth: diff.searchDepth,
          randomMoveProb: diff.randomMoveProb,
        );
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
                    randomMoveProb: _difficulty.randomMoveProb,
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
                if (game.lastTurnSummary.isNotEmpty)
                  Container(
                    margin: const EdgeInsets.only(bottom: 8),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 5,
                    ),
                    decoration: BoxDecoration(
                      color: game.lastTurnWasChain
                          ? Colors.amber.shade100
                          : Colors.blueGrey.shade50,
                      border: Border.all(
                        color: game.lastTurnWasChain
                            ? Colors.orange.shade700
                            : Colors.blueGrey.shade300,
                      ),
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: Text(
                      game.lastTurnSummary,
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: game.lastTurnWasChain
                            ? FontWeight.bold
                            : FontWeight.w500,
                        color: game.lastTurnWasChain
                            ? Colors.deepOrange.shade900
                            : Colors.blueGrey.shade900,
                      ),
                      textAlign: TextAlign.center,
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
                    final hl = _cellHighlight(row, col);

                    final Color accent =
                        hl.isChain ? Colors.deepOrange : Colors.blue.shade700;
                    Color bgColor = Colors.brown[100]!;
                    if (hl.isCaptured) {
                      bgColor = Colors.red.shade100;
                    } else if (hl.isFinal) {
                      bgColor = hl.isChain
                          ? Colors.amber.shade200
                          : Colors.blue.shade100;
                    } else if (hl.isOrigin || hl.stepBadge != null) {
                      bgColor = hl.isChain
                          ? Colors.amber.shade50
                          : Colors.blue.shade50;
                    }

                    Color borderColor = Colors.brown;
                    double borderWidth = 1.0;
                    if (isSelected) {
                      borderColor = Colors.green;
                      borderWidth = 3.0;
                    } else if (hl.isFinal) {
                      borderColor = accent;
                      borderWidth = 3.0;
                    } else if (hl.isCaptured) {
                      borderColor = Colors.red.shade400;
                      borderWidth = 2.0;
                    } else if (hl.isOrigin || hl.stepBadge != null) {
                      borderColor = accent.withValues(alpha: 0.65);
                      borderWidth = 2.0;
                    }

                    return GestureDetector(
                      onTap: () => _handleTap(row, col),
                      child: Container(
                        margin: const EdgeInsets.all(2.0),
                        decoration: BoxDecoration(
                          color: bgColor,
                          border: Border.all(
                            color: borderColor,
                            width: borderWidth,
                          ),
                        ),
                        child: Stack(
                          children: [
                            Center(
                              child: _buildPieceWidget(piece),
                            ),
                            if (hl.isCaptured && piece == PieceType.empty)
                              Center(
                                child: Text(
                                  '×',
                                  style: TextStyle(
                                    color: Colors.red.shade600,
                                    fontSize: 28,
                                    fontWeight: FontWeight.bold,
                                    height: 1.0,
                                  ),
                                ),
                              ),
                            if (hl.stepBadge != null)
                              Positioned(
                                top: 2,
                                right: 2,
                                child: Container(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 4,
                                    vertical: 1,
                                  ),
                                  decoration: BoxDecoration(
                                    color: accent,
                                    borderRadius: BorderRadius.circular(8),
                                  ),
                                  child: Text(
                                    '${hl.stepBadge}',
                                    style: const TextStyle(
                                      color: Colors.white,
                                      fontSize: 10,
                                      fontWeight: FontWeight.bold,
                                    ),
                                  ),
                                ),
                              ),
                          ],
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
              Row(
                children: [
                  if (game.lastTurnMoves.isNotEmpty)
                    TextButton.icon(
                      onPressed: _isReplaying ? null : _replayLastTurn,
                      icon: const Icon(Icons.replay, size: 14),
                      label: Text(
                        _isReplaying ? 'Playing...' : 'Replay',
                        style: const TextStyle(fontSize: 11),
                      ),
                      style: TextButton.styleFrom(
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.symmetric(horizontal: 6),
                      ),
                    ),
                  if (moves.isNotEmpty)
                    TextButton.icon(
                      onPressed: _exportGameJson,
                      icon: const Icon(Icons.copy, size: 14),
                      label: const Text('Copy JSON',
                          style: TextStyle(fontSize: 11)),
                      style: TextButton.styleFrom(
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.symmetric(horizontal: 6),
                      ),
                    ),
                ],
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
                      final isChain = m['chain'] == true;
                      return Container(
                        margin: const EdgeInsets.only(right: 6),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 4,
                        ),
                        decoration: BoxDecoration(
                          color: isChain
                              ? Colors.amber.shade100
                              : (isLast
                                  ? Colors.brown.shade200
                                  : (isX
                                      ? Colors.white
                                      : Colors.grey.shade200)),
                          border: Border.all(
                            color: isChain
                                ? Colors.deepOrange
                                : (isLast
                                    ? Colors.brown
                                    : Colors.brown.shade300),
                            width: isChain ? 1.5 : 1.0,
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

class _CellHighlight {
  final bool isOrigin;
  final bool isFinal;
  final bool isChain;
  final int? stepBadge;
  final bool isCaptured;

  const _CellHighlight({
    this.isOrigin = false,
    this.isFinal = false,
    this.isChain = false,
    this.stepBadge,
    this.isCaptured = false,
  });
}
