import 'ai_bot.dart';

// Enum to track what state a square is in
enum PieceType {
  x,
  o,
  empty,
}

// Enum to track which phase of the game we are in
enum GamePhase {
  placement,
  movement,
}

// A simple class to hold (row, col) coordinates
class Position {
  final int row;
  final int col;

  Position(this.row, this.col);

  // Helps compare two Position objects
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is Position &&
          runtimeType == other.runtimeType &&
          row == other.row &&
          col == other.col;

  @override
  int get hashCode => row.hashCode ^ col.hashCode;

  @override
  String toString() => '($row, $col)';
}

// --- The Main Game Engine ---

class JarGame {
  // --- State ---
  late List<List<PieceType>> board;
  PieceType currentPlayer = PieceType.x;

  GamePhase currentPhase = GamePhase.placement;
  int xPiecesToPlace = 12;
  int oPiecesToPlace = 12;
  String gameMessage = "";

  int movesMadeInCurrentTurn = 0;
  Position? selectedPosition;

  int xCapturedCount = 0;
  int oCapturedCount = 0;
  bool isChainCapturing = false;

  bool isGameOver = false;
  bool isDraw = false;
  PieceType? winner;

  // AI Support
  AIBot? aiPlayer; // If null, it's PvP. If set, this bot plays 'O'.

  // History for 3-fold repetition
  // Key: Board Hash + Current Player, Value: Count
  Map<String, int> boardHistory = {};

  // Structured move log for playtesting & Colab training data export
  List<Map<String, dynamic>> moveLog = [];

  // Last-turn visual tracking (supports single moves, 2-piece placement, and chains)
  List<Map<String, dynamic>> lastTurnMoves = [];
  List<Position> lastTurnCapturedPositions = [];
  String lastTurnSummary = '';
  bool lastTurnWasChain = false;
  PieceType? _lastTurnPlayer;
  bool _turnInProgress = false;

  // --- Setup ---
  JarGame() {
    _initGame();
  }

  void _initGame() {
    board = List.generate(5, (row) => List.filled(5, PieceType.empty));
    currentPlayer = PieceType.x;
    currentPhase = GamePhase.placement;
    xPiecesToPlace = 12;
    oPiecesToPlace = 12;
    xCapturedCount = 0;
    oCapturedCount = 0;
    movesMadeInCurrentTurn = 0;
    selectedPosition = null;
    isChainCapturing = false;
    isGameOver = false;
    isDraw = false;
    winner = null;
    boardHistory = {};
    moveLog = [];
    lastTurnMoves = [];
    lastTurnCapturedPositions = [];
    lastTurnSummary = '';
    lastTurnWasChain = false;
    _lastTurnPlayer = null;
    _turnInProgress = false;
    gameMessage = "PHASE 1: PLACEMENT. Player 'x' places piece 1/2.";
  }

  void resetGame() {
    _initGame();
  }

  void enableAI(
    BotDNA dna, {
    int searchDepth = 3,
    double randomMoveProb = 0.0,
  }) {
    // AI always plays 'O' for now
    aiPlayer = AIBot(
      dna,
      PieceType.o,
      searchDepth: searchDepth,
      randomMoveProb: randomMoveProb,
    );
  }

  /// Export the full match history as a JSON-ready map for analysis or Colab.
  Map<String, dynamic> exportGameLog({
    required bool vsComputer,
    required String difficulty,
  }) {
    return {
      'timestamp': DateTime.now().toIso8601String(),
      'vs_computer': vsComputer,
      'difficulty': vsComputer ? difficulty : 'pvp',
      'ai_search_depth': aiPlayer?.searchDepth,
      'is_game_over': isGameOver,
      'is_draw': isDraw,
      'winner': winner == null ? null : pieceTypeToString(winner!),
      'x_captured': xCapturedCount,
      'o_captured': oCapturedCount,
      'total_moves': moveLog.length,
      'moves': moveLog,
    };
  }

  // --- Core Game Logic ---

  /// Finds all legal moves.
  List<Position> getLegalMoves() {
    List<Position> legalMoves = [];

    if (currentPhase == GamePhase.placement) {
      for (int r = 0; r < 5; r++) {
        for (int c = 0; c < 5; c++) {
          if (board[r][c] == PieceType.empty) {
            legalMoves.add(Position(r, c));
          }
        }
      }
    }
    return legalMoves;
  }

  /// Handles both Placement and Movement phases.
  bool makeMove(Position pos) {
    if (isGameOver) return false;

    // Prevent human from moving for AI
    if (aiPlayer != null && currentPlayer == aiPlayer!.myPieceType) {
      return false;
    }

    bool moveSuccess = false;
    if (currentPhase == GamePhase.placement) {
      moveSuccess = _handlePlacementMove(pos);
    } else {
      moveSuccess = _handleMovementMove(pos);
    }

    // If human moved successfully, check if it's AI's turn
    if (moveSuccess &&
        !isGameOver &&
        aiPlayer != null &&
        currentPlayer == aiPlayer!.myPieceType) {
      // Trigger AI move (delayed slightly in UI usually, but logic runs here)
      // We return true to update UI, then UI should call makeComputerMove async
    }

    return moveSuccess;
  }

  /// Execute the AI's turn step-by-step so the human player can follow every
  /// placement and chain capture visually.
  Future<void> makeComputerMove({
    void Function()? onStep,
    Duration stepDelay = const Duration(milliseconds: 520),
  }) async {
    if (isGameOver ||
        aiPlayer == null ||
        currentPlayer != aiPlayer!.myPieceType) {
      return;
    }

    await Future.delayed(const Duration(milliseconds: 300));

    int safetySteps = 0;
    while (!isGameOver &&
        aiPlayer != null &&
        currentPlayer == aiPlayer!.myPieceType &&
        safetySteps < 12) {
      safetySteps++;
      final action = await aiPlayer!.findBestActionAsync(this);
      if (action == null) {
        _checkGameOver();
        break;
      }

      bool moved = false;
      if (currentPhase == GamePhase.placement && action.length == 2) {
        moved = _handlePlacementMove(Position(action[0], action[1]));
      } else if (currentPhase == GamePhase.movement && action.length == 4) {
        if (!isChainCapturing) {
          selectedPosition = Position(action[0], action[1]);
        }
        moved = _handleMovementMove(Position(action[2], action[3]));
      }
      if (!moved) {
        break;
      }

      // Notify UI after each step so player sees placements and chain hops live
      onStep?.call();

      // Pause between multi-step actions (2nd placement or next chain hop)
      if (!isGameOver &&
          aiPlayer != null &&
          currentPlayer == aiPlayer!.myPieceType) {
        await Future.delayed(stepDelay);
      }
    }
  }

  bool _handlePlacementMove(Position pos) {
    // 1. Check if the move is legal (is the square empty?)
    if (getPieceAt(pos) != PieceType.empty) {
      return false;
    }

    // 2. Place the piece
    final mover = currentPlayer;
    board[pos.row][pos.col] = mover;

    // 3. Decrement the counter for the current player
    if (mover == PieceType.x) {
      xPiecesToPlace--;
    } else {
      oPiecesToPlace--;
    }

    // Record placement in move log & last-turn tracker
    final bool phaseEnded = xPiecesToPlace == 0 && oPiecesToPlace == 0;
    final entry = {
      'ply': moveLog.length + 1,
      'phase': 'placement',
      'player': pieceTypeToString(mover),
      'action': [pos.row, pos.col],
      'captured': 0,
      'chain': false,
      'label':
          '${pieceTypeToString(mover).toUpperCase()} place (${pos.row},${pos.col})',
    };
    moveLog.add(entry);

    if (!_turnInProgress || _lastTurnPlayer != mover) {
      lastTurnMoves = [];
      lastTurnCapturedPositions = [];
      lastTurnWasChain = false;
      _lastTurnPlayer = mover;
    }
    lastTurnMoves.add(entry);
    final coords = lastTurnMoves
        .map((m) => '(${m['action'][0]},${m['action'][1]})')
        .join(', ');
    lastTurnSummary = '${pieceTypeToString(mover).toUpperCase()} placed $coords';
    _turnInProgress = !phaseEnded && movesMadeInCurrentTurn == 0;

    // 4. Check if the placement phase just ended
    if (phaseEnded) {
      currentPhase = GamePhase.movement;
      movesMadeInCurrentTurn = 0;

      // Switch turn to the next player for the movement phase
      currentPlayer =
          (currentPlayer == PieceType.x) ? PieceType.o : PieceType.x;

      gameMessage =
          "PHASE 2: MOVEMENT. Player '${pieceTypeToString(currentPlayer)}' select a piece.";

      // Record initial state for movement phase
      _recordBoardState();

      // Check if the starting player is already blocked
      _checkGameOver();

      return true;
    }

    // 5. Handle turn logic (2 pieces per turn)
    movesMadeInCurrentTurn++;

    if (movesMadeInCurrentTurn < 2) {
      gameMessage =
          "Player '${pieceTypeToString(currentPlayer)}' places piece 2/2. ($xPiecesToPlace 'x' left, $oPiecesToPlace 'o' left)";
    } else {
      movesMadeInCurrentTurn = 0;
      currentPlayer =
          (currentPlayer == PieceType.x) ? PieceType.o : PieceType.x;
      gameMessage =
          "Player '${pieceTypeToString(currentPlayer)}' places piece 1/2. ($xPiecesToPlace 'x' left, $oPiecesToPlace 'o' left)";
    }

    return true;
  }

  bool _handleMovementMove(Position pos) {
    PieceType clickedPiece = getPieceAt(pos);

    // Case 1: Interaction with own piece (Select / Deselect)
    if (clickedPiece == currentPlayer) {
      if (isChainCapturing) {
        if (selectedPosition == pos) {
          gameMessage = "You must continue capturing with this piece!";
        } else {
          gameMessage =
              "Invalid selection. You must continue capturing with the active piece.";
        }
        return false; // Cannot deselect or switch during chain
      }

      if (selectedPosition == pos) {
        // Deselect if tapping the same piece
        selectedPosition = null;
        gameMessage =
            "Piece deselected. Player '${pieceTypeToString(currentPlayer)}' select a piece.";
      } else {
        // Select new piece
        selectedPosition = pos;
        gameMessage =
            "Player '${pieceTypeToString(currentPlayer)}' selected $pos. Tap an empty adjacent square to move.";
      }
      return true;
    }

    // Case 2: Moving the selected piece to an empty square
    if (selectedPosition != null && clickedPiece == PieceType.empty) {
      if (_isValidMove(selectedPosition!, pos)) {
        // If chain capturing, ensure this specific move results in a capture
        if (isChainCapturing) {
          if (!_willMoveResultInCapture(selectedPosition!, pos)) {
            gameMessage = "You must make a capturing move!";
            return false;
          }
        }

        // Execute Move
        final mover = currentPlayer;
        final fromPos = selectedPosition!;
        board[pos.row][pos.col] = mover;
        board[fromPos.row][fromPos.col] = PieceType.empty;

        // Check for Captures (and record exact removed squares for UI overlay)
        final List<Position> capturedNow = [];
        int captured =
            _checkAndApplyCaptures(pos, capturedOut: capturedNow);

        // Update selection to new position (in case we continue)
        selectedPosition = pos;

        // Record movement in move log & last-turn tracker
        final bool willChain = captured > 0 && _canCaptureFrom(pos);
        final capText = captured > 0 ? ' [cap $captured]' : '';
        final chainText = willChain ? ' (chain)' : '';
        final entry = {
          'ply': moveLog.length + 1,
          'phase': 'movement',
          'player': pieceTypeToString(mover),
          'action': [fromPos.row, fromPos.col, pos.row, pos.col],
          'captured': captured,
          'captured_positions':
              capturedNow.map((p) => [p.row, p.col]).toList(),
          'chain': willChain,
          'label':
              '${pieceTypeToString(mover).toUpperCase()} (${fromPos.row},${fromPos.col})→(${pos.row},${pos.col})$capText$chainText',
        };
        moveLog.add(entry);

        if (!_turnInProgress || _lastTurnPlayer != mover) {
          lastTurnMoves = [];
          lastTurnCapturedPositions = [];
          lastTurnWasChain = false;
          _lastTurnPlayer = mover;
        }
        lastTurnMoves.add(entry);
        lastTurnCapturedPositions.addAll(capturedNow);
        final totalCaps = lastTurnCapturedPositions.length;
        final pLabel = pieceTypeToString(mover).toUpperCase();
        if (lastTurnMoves.length > 1 || willChain) {
          lastTurnWasChain = true;
          final path = <String>[
            '(${lastTurnMoves.first['action'][0]},${lastTurnMoves.first['action'][1]})',
            ...lastTurnMoves
                .map((m) => '(${m['action'][2]},${m['action'][3]})'),
          ].join('→');
          lastTurnSummary =
              '$pLabel CHAIN ×${lastTurnMoves.length}! $path • Captured $totalCaps';
        } else {
          final capSummary = totalCaps > 0 ? ' • Captured $totalCaps' : '';
          lastTurnSummary =
              '$pLabel moved (${fromPos.row},${fromPos.col})→(${pos.row},${pos.col})$capSummary';
        }
        _turnInProgress = willChain;

        // Multi-Capture Logic
        if (willChain) {
          isChainCapturing = true;
          gameMessage =
              "Captured $captured! You MUST capture again with this piece.";
          // Note: We do NOT record state here because the turn is not over
          return true; // Turn continues
        }

        // End Turn
        isChainCapturing = false;
        selectedPosition = null;
        currentPlayer =
            (currentPlayer == PieceType.x) ? PieceType.o : PieceType.x;

        // Record State for Repetition Check
        _recordBoardState();

        // Check Win/Draw Conditions
        _checkGameOver();

        if (!isGameOver) {
          if (captured > 0) {
            gameMessage =
                "Captured $captured piece(s)! Player '${pieceTypeToString(currentPlayer)}' turn to move.";
          } else {
            gameMessage =
                "Player '${pieceTypeToString(currentPlayer)}' turn to move.";
          }
        }

        return true;
      } else {
        gameMessage = "Invalid move! Must be adjacent and orthogonal.";
        return false;
      }
    }

    return false;
  }

  void _recordBoardState() {
    String hash = _getBoardHash();
    if (boardHistory.containsKey(hash)) {
      boardHistory[hash] = boardHistory[hash]! + 1;
    } else {
      boardHistory[hash] = 1;
    }
  }

  String _getBoardHash() {
    // Simple string representation: "x,o,.,x...|currentPlayer"
    StringBuffer sb = StringBuffer();
    for (var row in board) {
      for (var piece in row) {
        sb.write(pieceTypeToString(piece));
      }
    }
    sb.write("|${pieceTypeToString(currentPlayer)}");
    return sb.toString();
  }

  void _checkGameOver() {
    // 1. Check Repetition (Draw)
    String currentHash = _getBoardHash();
    if (boardHistory.containsKey(currentHash) &&
        boardHistory[currentHash]! >= 3) {
      isGameOver = true;
      isDraw = true;
      gameMessage = "GAME OVER! Draw by Stalemate (3-fold Repetition).";
      return;
    }

    // 2. Check Material (0 pieces left)
    int xPiecesRemaining = 12 - oCapturedCount;
    int oPiecesRemaining = 12 - xCapturedCount;

    if (xPiecesRemaining == 0) {
      isGameOver = true;
      winner = PieceType.o;
      gameMessage = "GAME OVER! Player 'o' Wins! (Opponent has no pieces)";
      return;
    }
    if (oPiecesRemaining == 0) {
      isGameOver = true;
      winner = PieceType.x;
      gameMessage = "GAME OVER! Player 'x' Wins! (Opponent has no pieces)";
      return;
    }

    // 3. Check Blockade (No legal moves)
    if (!_hasLegalMoves(currentPlayer)) {
      isGameOver = true;
      // The BLOCKED player loses, so the OTHER player wins
      winner = (currentPlayer == PieceType.x) ? PieceType.o : PieceType.x;
      gameMessage =
          "GAME OVER! Player '${pieceTypeToString(winner!)}' Wins! (Opponent is blocked)";
      return;
    }
  }

  bool _hasLegalMoves(PieceType player) {
    for (int r = 0; r < 5; r++) {
      for (int c = 0; c < 5; c++) {
        if (board[r][c] == player) {
          // Check all 4 neighbors
          List<Position> directions = [
            Position(-1, 0),
            Position(1, 0),
            Position(0, -1),
            Position(0, 1)
          ];
          for (var dir in directions) {
            Position neighbor = Position(r + dir.row, c + dir.col);
            if (isPositionValid(neighbor) &&
                board[neighbor.row][neighbor.col] == PieceType.empty) {
              return true; // Found at least one move
            }
          }
        }
      }
    }
    return false;
  }

  // Helper to simulate if a move causes capture (without modifying board)
  bool _willMoveResultInCapture(Position from, Position to) {
    // Temporarily move
    board[to.row][to.col] = currentPlayer;
    board[from.row][from.col] = PieceType.empty;

    int captured = _checkAndApplyCaptures(to, simulate: true);

    // Revert
    board[from.row][from.col] = currentPlayer;
    board[to.row][to.col] = PieceType.empty;

    return captured > 0;
  }

  // Helper to check if a piece at 'pos' has ANY valid capturing move
  bool _canCaptureFrom(Position pos) {
    List<Position> directions = [
      Position(-1, 0),
      Position(1, 0),
      Position(0, -1),
      Position(0, 1)
    ];

    for (var dir in directions) {
      Position target = Position(pos.row + dir.row, pos.col + dir.col);
      if (isPositionValid(target) &&
          board[target.row][target.col] == PieceType.empty) {
        if (_willMoveResultInCapture(pos, target)) {
          return true;
        }
      }
    }
    return false;
  }

  int _checkAndApplyCaptures(
    Position pos, {
    bool simulate = false,
    List<Position>? capturedOut,
  }) {
    int capturedCount = 0;
    PieceType opponent =
        (currentPlayer == PieceType.x) ? PieceType.o : PieceType.x;

    // Directions: Up, Down, Left, Right
    List<Position> directions = [
      Position(-1, 0),
      Position(1, 0),
      Position(0, -1),
      Position(0, 1),
    ];

    for (var dir in directions) {
      Position neighbor = Position(pos.row + dir.row, pos.col + dir.col);
      Position farNeighbor =
          Position(pos.row + (dir.row * 2), pos.col + (dir.col * 2));

      if (isPositionValid(neighbor) && isPositionValid(farNeighbor)) {
        if (getPieceAt(neighbor) == opponent &&
            getPieceAt(farNeighbor) == currentPlayer) {
          // Capture!
          if (!simulate) {
            board[neighbor.row][neighbor.col] = PieceType.empty;
            capturedOut?.add(neighbor);
          }
          capturedCount++;
        }
      }
    }

    if (!simulate) {
      if (currentPlayer == PieceType.x) {
        xCapturedCount += capturedCount;
      } else {
        oCapturedCount += capturedCount;
      }
    }

    return capturedCount;
  }

  bool _isValidMove(Position from, Position to) {
    // Check adjacency (up, down, left, right) - no diagonals
    int rowDiff = (from.row - to.row).abs();
    int colDiff = (from.col - to.col).abs();

    return (rowDiff + colDiff) == 1;
  }

  /// Safely get the piece at a given position
  PieceType getPieceAt(Position pos) {
    if (!isPositionValid(pos)) return PieceType.empty;
    return board[pos.row][pos.col];
  }

  /// Check if a position is on the 5x5 board
  bool isPositionValid(Position pos) {
    return pos.row >= 0 && pos.row < 5 && pos.col >= 0 && pos.col < 5;
  }

  /// Helper to make the enum print cleanly
  String pieceTypeToString(PieceType piece) {
    if (piece == PieceType.x) return 'x';
    if (piece == PieceType.o) return 'o';
    return '.';
  }
}
