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
  beginner(1, 'Beginner', 1, 0.45),
  easy(2, 'Easy', 1, 0.25),
  medium(3, 'Medium', 2, 0.10),
  hard(4, 'Hard', 2, 0.0),
  master(5, 'Master', 3, 0.0);

  final int level;
  final String label;
  final int searchDepth;
  final double randomMoveProb;
  const AIDifficulty(
    this.level,
    this.label,
    this.searchDepth,
    this.randomMoveProb,
  );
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
  AIDifficulty _difficulty = AIDifficulty.master;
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

  /// Compute legal destination squares for the currently selected piece.
  Set<Position> _validTargetsForSelection() {
    final sel = game.selectedPosition;
    if (game.isGameOver ||
        game.currentPhase != GamePhase.movement ||
        sel == null) {
      return const {};
    }
    if (game.aiPlayer != null && game.currentPlayer == game.aiPlayer!.myPieceType) {
      return const {};
    }

    const dirs = [
      [-1, 0],
      [1, 0],
      [0, -1],
      [0, 1],
    ];
    final targets = <Position>{};
    for (final d in dirs) {
      final nr = sel.row + d[0];
      final nc = sel.col + d[1];
      if (nr < 0 || nr >= 5 || nc < 0 || nc >= 5) continue;
      if (game.board[nr][nc] != PieceType.empty) continue;
      if (game.isChainCapturing) {
        // Simulate move to check if it yields a capture
        final p = game.currentPlayer;
        final opp = p == PieceType.x ? PieceType.o : PieceType.x;
        game.board[nr][nc] = p;
        game.board[sel.row][sel.col] = PieceType.empty;
        bool caps = false;
        for (final cd in dirs) {
          final cr = nr + cd[0];
          final cc = nc + cd[1];
          final fr = nr + 2 * cd[0];
          final fc = nc + 2 * cd[1];
          if (cr >= 0 && cr < 5 && cc >= 0 && cc < 5 &&
              fr >= 0 && fr < 5 && fc >= 0 && fc < 5 &&
              game.board[cr][cc] == opp &&
              game.board[fr][fc] == p) {
            caps = true;
            break;
          }
        }
        game.board[sel.row][sel.col] = p;
        game.board[nr][nc] = PieceType.empty;
        if (!caps) continue;
      }
      targets.add(Position(nr, nc));
    }
    return targets;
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
              "AI Enabled ('O', Level ${_difficulty.level} • ${_difficulty.label})",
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
        content: Text("Level ${diff.level} • ${diff.label} (depth ${diff.searchDepth})"),
        duration: const Duration(seconds: 1),
      ),
    );
  }

  Future<void> _exportGameJson() async {
    final data = game.exportGameLog(
      vsComputer: isVsComputer,
      difficulty: 'lv${_difficulty.level}_${_difficulty.name}',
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
                    child: Column(
                      children: [
                        SegmentedButton<AIDifficulty>(
                          segments: AIDifficulty.values
                              .map(
                                (d) => ButtonSegment<AIDifficulty>(
                                  value: d,
                                  label: Text('${d.level}'),
                                ),
                              )
                              .toList(),
                          selected: {_difficulty},
                          onSelectionChanged: (sel) => _setDifficulty(sel.first),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          'Level ${_difficulty.level} • ${_difficulty.label}',
                          style: TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.w600,
                            color: Colors.brown.shade700,
                          ),
                        ),
                      ],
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
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                child: AspectRatio(
                  aspectRatio: 1.0,
                  child: Container(
                    padding: const EdgeInsets.all(10),
                    decoration: BoxDecoration(
                      color: const Color(0xFF4E342E), // Deep walnut frame
                      borderRadius: BorderRadius.circular(16),
                      boxShadow: const [
                        BoxShadow(
                          color: Color(0x55000000),
                          blurRadius: 14,
                          offset: Offset(0, 6),
                        ),
                      ],
                    ),
                    child: Builder(
                      builder: (context) {
                        final validTargets = _validTargetsForSelection();
                        return GridView.builder(
                          physics: const NeverScrollableScrollPhysics(),
                          gridDelegate:
                              const SliverGridDelegateWithFixedCrossAxisCount(
                            crossAxisCount: 5,
                            mainAxisSpacing: 4,
                            crossAxisSpacing: 4,
                          ),
                          itemCount: 25,
                          itemBuilder: (context, index) {
                            final row = index ~/ 5;
                            final col = index % 5;
                            final piece = game.board[row][col];
                            final isSelected = game.selectedPosition != null &&
                                game.selectedPosition!.row == row &&
                                game.selectedPosition!.col == col;
                            final isValidTarget =
                                validTargets.contains(Position(row, col));
                            final hl = _cellHighlight(row, col);

                            final isLight = (row + col).isEven;
                            final baseSquare = isLight
                                ? const Color(0xFFE6CFA8) // Warm maple
                                : const Color(0xFFD8BA8B); // Warm sand

                            final Color accent = hl.isChain
                                ? const Color(0xFFE65100)
                                : const Color(0xFF1D4ED8);

                            Color bgColor = baseSquare;
                            if (hl.isCaptured) {
                              bgColor = const Color(0xFFF6C7C7);
                            } else if (hl.isFinal) {
                              bgColor = hl.isChain
                                  ? const Color(0xFFFDE0A6)
                                  : const Color(0xFFCDE0FB);
                            } else if (hl.isOrigin || hl.stepBadge != null) {
                              bgColor = hl.isChain
                                  ? const Color(0xFFFBEBD0)
                                  : const Color(0xFFDFEAFB);
                            }

                            Color borderColor = const Color(0x405D4037);
                            double borderWidth = 1.0;
                            if (isSelected) {
                              borderColor = const Color(0xFF10B981);
                              borderWidth = 3.0;
                            } else if (hl.isFinal) {
                              borderColor = accent;
                              borderWidth = 3.0;
                            } else if (hl.isCaptured) {
                              borderColor = const Color(0xFFDC2626);
                              borderWidth = 2.0;
                            } else if (hl.isOrigin || hl.stepBadge != null) {
                              borderColor = accent.withValues(alpha: 0.7);
                              borderWidth = 2.0;
                            }

                            return GestureDetector(
                              onTap: () => _handleTap(row, col),
                              child: AnimatedContainer(
                                duration: const Duration(milliseconds: 160),
                                decoration: BoxDecoration(
                                  color: bgColor,
                                  borderRadius: BorderRadius.circular(6),
                                  border: Border.all(
                                    color: borderColor,
                                    width: borderWidth,
                                  ),
                                ),
                                child: Stack(
                                  children: [
                                    // Subtle center mark on (2,2)
                                    if (row == 2 &&
                                        col == 2 &&
                                        piece == PieceType.empty &&
                                        !isValidTarget &&
                                        !hl.isCaptured)
                                      Center(
                                        child: Container(
                                          width: 10,
                                          height: 10,
                                          decoration: const BoxDecoration(
                                            shape: BoxShape.circle,
                                            color: Color(0x445D4037),
                                          ),
                                        ),
                                      ),
                                    // Pawn widget (responsive 78% of square)
                                    Center(
                                      child: _buildPieceWidget(
                                        piece,
                                        isSelected: isSelected,
                                      ),
                                    ),
                                    // Subtle green dot for valid movement targets
                                    if (isValidTarget &&
                                        piece == PieceType.empty)
                                      Center(
                                        child: Container(
                                          width: 18,
                                          height: 18,
                                          decoration: BoxDecoration(
                                            shape: BoxShape.circle,
                                            color: const Color(0xFF10B981)
                                                .withValues(alpha: 0.75),
                                            border: Border.all(
                                              color: Colors.white,
                                              width: 2,
                                            ),
                                          ),
                                        ),
                                      ),
                                    // Red X marker on captured squares
                                    if (hl.isCaptured &&
                                        piece == PieceType.empty)
                                      Center(
                                        child: Text(
                                          '×',
                                          style: TextStyle(
                                            color: Colors.red.shade700,
                                            fontSize: 32,
                                            fontWeight: FontWeight.bold,
                                            height: 1.0,
                                          ),
                                        ),
                                      ),
                                    // Numbered step badge for last turn / chains
                                    if (hl.stepBadge != null)
                                      Positioned(
                                        top: 3,
                                        right: 3,
                                        child: Container(
                                          padding: const EdgeInsets.symmetric(
                                            horizontal: 5,
                                            vertical: 1,
                                          ),
                                          decoration: BoxDecoration(
                                            color: accent,
                                            borderRadius:
                                                BorderRadius.circular(10),
                                            boxShadow: const [
                                              BoxShadow(
                                                color: Color(0x33000000),
                                                blurRadius: 2,
                                                offset: Offset(0, 1),
                                              ),
                                            ],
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
                        );
                      },
                    ),
                  ),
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

  Widget _buildPieceWidget(PieceType piece, {bool isSelected = false}) {
    if (piece == PieceType.empty) return const SizedBox();

    final isX = piece == PieceType.x;
    return FractionallySizedBox(
      widthFactor: 0.78,
      heightFactor: 0.78,
      child: AnimatedScale(
        scale: isSelected ? 1.08 : 1.0,
        duration: const Duration(milliseconds: 140),
        curve: Curves.easeOut,
        child: Container(
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            gradient: RadialGradient(
              center: const Alignment(-0.32, -0.36),
              radius: 0.9,
              colors: isX
                  ? const [Color(0xFF5A6577), Color(0xFF1A202C)]
                  : const [Color(0xFFFFFFFF), Color(0xFFE5D8C5)],
            ),
            border: Border.all(
              color: isSelected
                  ? const Color(0xFF10B981)
                  : (isX ? const Color(0xFF0F172A) : const Color(0xFF9C7A54)),
              width: isSelected ? 2.8 : 1.8,
            ),
            boxShadow: [
              BoxShadow(
                color: isSelected
                    ? const Color(0x6610B981)
                    : const Color(0x55000000),
                blurRadius: isSelected ? 10 : 5,
                offset: const Offset(0, 3),
              ),
            ],
          ),
          child: Center(
            child: FittedBox(
              fit: BoxFit.scaleDown,
              child: Padding(
                padding: const EdgeInsets.all(6),
                child: Text(
                  isX ? 'X' : 'O',
                  style: TextStyle(
                    color: isX
                        ? const Color(0xFFF1F5F9)
                        : const Color(0xFF5D4037),
                    fontSize: 22,
                    fontWeight: FontWeight.w800,
                    letterSpacing: 0.5,
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildCaptureInfo(PieceType player, int capturedCount) {
    final isX = player == PieceType.x;
    final oppCaptured = isX ? game.oCapturedCount : game.xCapturedCount;
    final remaining = 12 - oppCaptured;

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: const Color(0xFFF5EFE6),
        border: Border.all(color: const Color(0xFFD2BEA0)),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 20,
            height: 20,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              gradient: RadialGradient(
                center: const Alignment(-0.3, -0.35),
                radius: 0.9,
                colors: isX
                    ? const [Color(0xFF5A6577), Color(0xFF1A202C)]
                    : const [Color(0xFFFFFFFF), Color(0xFFE5D8C5)],
              ),
              border: Border.all(
                color: isX ? const Color(0xFF0F172A) : const Color(0xFF9C7A54),
                width: 1.5,
              ),
            ),
            child: Center(
              child: Text(
                isX ? 'X' : 'O',
                style: TextStyle(
                  color: isX ? Colors.white : const Color(0xFF5D4037),
                  fontSize: 10,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
          ),
          const SizedBox(width: 8),
          Text(
            '$remaining left  •  $capturedCount cap',
            style: const TextStyle(
              fontWeight: FontWeight.w600,
              fontSize: 12,
              color: Color(0xFF3E2723),
            ),
          ),
        ],
      ),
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
