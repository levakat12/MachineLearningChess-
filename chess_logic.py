# File: chess_logic.py
# Assignment: Final Project (AI Chess)
# Description: Game state + helpers for UI (clicks, highlights, status, move log)
# Author: Lev Katkov
# Course: CSI 480
# Semester: Fall 2025
# Date: 12/20/25

import chess

import chess_bot
import chess_hint

board = chess.Board()

USER_COLOR = chess.WHITE
AI_COLOR = chess.BLACK
DIFFICULTY = "medium"

selected_square = None
hint_from_square = None
hint_to_square = None

pending_promotion_from = None
pending_promotion_to = None

FILES = "abcdefgh"

last_move_from = None
last_move_to = None
possible_moves_for_selected = set()

game_over_by_resign = False
resign_winner = None

INITIAL_COUNTS = {
    chess.PAWN: 8,
    chess.KNIGHT: 2,
    chess.BISHOP: 2,
    chess.ROOK: 2,
    chess.QUEEN: 1,
    chess.KING: 1,
}

UNICODE_WHITE = {
    chess.PAWN: "♙",
    chess.KNIGHT: "♘",
    chess.BISHOP: "♗",
    chess.ROOK: "♖",
    chess.QUEEN: "♕",
    chess.KING: "♔",
}
UNICODE_BLACK = {
    chess.PAWN: "♟",
    chess.KNIGHT: "♞",
    chess.BISHOP: "♝",
    chess.ROOK: "♜",
    chess.QUEEN: "♛",
    chess.KING: "♚",
}

# Move log entries used by the right panel in the UI
move_log = []


# Reset board and all saved UI state
def init_logic():
    global board, USER_COLOR, AI_COLOR, DIFFICULTY
    global selected_square, hint_from_square, hint_to_square
    global pending_promotion_from, pending_promotion_to
    global last_move_from, last_move_to, possible_moves_for_selected
    global move_log, game_over_by_resign, resign_winner

    board.reset()
    USER_COLOR = chess.WHITE
    AI_COLOR = chess.BLACK
    DIFFICULTY = "medium"

    selected_square = None
    hint_from_square = None
    hint_to_square = None

    pending_promotion_from = None
    pending_promotion_to = None

    last_move_from = None
    last_move_to = None
    possible_moves_for_selected = set()

    move_log = []

    game_over_by_resign = False
    resign_winner = None


# Start a new game with chosen side and difficulty
def start_new_game(user_color, difficulty):
    global USER_COLOR, AI_COLOR, DIFFICULTY
    global selected_square, hint_from_square, hint_to_square
    global pending_promotion_from, pending_promotion_to
    global last_move_from, last_move_to, possible_moves_for_selected
    global move_log, game_over_by_resign, resign_winner

    USER_COLOR = user_color
    AI_COLOR = chess.BLACK if user_color == chess.WHITE else chess.WHITE
    DIFFICULTY = difficulty

    board.reset()

    selected_square = None
    hint_from_square = None
    hint_to_square = None

    pending_promotion_from = None
    pending_promotion_to = None

    last_move_from = None
    last_move_to = None
    possible_moves_for_selected = set()

    move_log = []

    game_over_by_resign = False
    resign_winner = None

    # If AI is White, it moves first
    if AI_COLOR == chess.WHITE and board.turn == AI_COLOR:
        _ai_move()


# Convert GUI row/col to a python-chess square, based on player orientation
def gui_to_square(row, col):
    if USER_COLOR == chess.WHITE:
        rank = 7 - row
        file = col
    else:
        rank = row
        file = 7 - col
    return chess.square(file, rank)


# Color for drawing the board squares
def is_light_square_gui(row, col):
    sq = gui_to_square(row, col)
    file_idx = chess.square_file(sq)
    rank_idx = chess.square_rank(sq)
    return (file_idx + rank_idx) % 2 == 0


# Get piece symbol ('P', 'k', etc.) at GUI square
def get_piece_symbol_at_gui(row, col):
    sq = gui_to_square(row, col)
    piece = board.piece_at(sq)
    if piece is None:
        return None
    return piece.symbol()


# Selected square highlight
def is_selected_gui_square(row, col):
    sq = gui_to_square(row, col)
    return selected_square is not None and sq == selected_square


# Hint squares highlight
def is_hint_gui_square(row, col):
    sq = gui_to_square(row, col)
    return (sq == hint_from_square) or (sq == hint_to_square)


# Last move highlight
def is_last_move_gui_square(row, col):
    sq = gui_to_square(row, col)
    return (sq == last_move_from) or (sq == last_move_to)


# Possible destination squares highlight
def is_possible_move_gui_square(row, col):
    sq = gui_to_square(row, col)
    return sq in possible_moves_for_selected


# File label (a-h) based on orientation
def get_file_label_for_gui_col(col):
    if USER_COLOR == chess.WHITE:
        file_idx = col
    else:
        file_idx = 7 - col
    return FILES[file_idx]


# Rank label (1-8) based on orientation
def get_rank_label_for_gui_row(row):
    if USER_COLOR == chess.WHITE:
        rank_idx = 7 - row
    else:
        rank_idx = row
    return str(rank_idx + 1)


# Count captured pieces by comparing current board to starting piece counts
def compute_captured_counts():
    captured_by_white = {}
    captured_by_black = {}

    for pt, start_count in INITIAL_COUNTS.items():
        black_left = len(board.pieces(pt, chess.BLACK))
        white_left = len(board.pieces(pt, chess.WHITE))

        captured_by_white[pt] = max(0, start_count - black_left)
        captured_by_black[pt] = max(0, start_count - white_left)

    return captured_by_white, captured_by_black


# Build a unicode string of captured pieces
def build_captured_string(captured_dict, unicode_map):
    parts = []
    for pt in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]:
        count = captured_dict.get(pt, 0)
        if count > 0:
            parts.append(unicode_map[pt] * count)
    return "".join(parts) if parts else "—"


# Strings for UI labels
def get_captured_strings():
    captured_by_white, captured_by_black = compute_captured_counts()
    white_str = build_captured_string(captured_by_white, UNICODE_BLACK)
    black_str = build_captured_string(captured_by_black, UNICODE_WHITE)

    return "White captured: " + white_str, "Black captured: " + black_str


# Human friendly status message (turn, check, game over, resign)
def get_status_message():
    global game_over_by_resign, resign_winner

    if game_over_by_resign:
        if resign_winner is None:
            return "Game over: resignation."
        return resign_winner + " wins by resignation."

    if board.is_game_over():
        if board.is_checkmate():
            winner = "White" if board.turn == chess.BLACK else "Black"
            return "Checkmate! " + winner + " wins."
        if board.is_stalemate():
            return "Draw by stalemate."
        if board.is_insufficient_material():
            return "Draw by insufficient material."
        if board.can_claim_threefold_repetition():
            return "Draw by threefold repetition."
        if board.can_claim_fifty_moves():
            return "Draw by fifty-move rule."

        result = board.result()
        if result == "1-0":
            return "Game over: White wins (1-0)."
        if result == "0-1":
            return "Game over: Black wins (0-1)."
        return "Game over: Draw."

    msg = "White to move" if board.turn == chess.WHITE else "Black to move"
    if board.is_check():
        msg = msg + " - Check!"
    return msg


# Save a move into the move log and update last move squares
def _record_move(move):
    global move_log, last_move_from, last_move_to

    if board.is_game_over() or game_over_by_resign:
        return

    color_name = "White" if board.turn == chess.WHITE else "Black"

    piece = board.piece_at(move.from_square)
    piece_symbol = piece.symbol() if piece is not None else "?"

    try:
        san = board.san(move)
    except Exception:
        san = move.uci()

    move_log.append(
        {
            "index": len(move_log) + 1,
            "color": color_name,
            "piece": piece_symbol,
            "san": san,
        }
    )

    last_move_from = move.from_square
    last_move_to = move.to_square


# UI reads this list to show moves in the sidebar
def get_move_log():
    return list(move_log)


# Make one AI move (if it is AI's turn)
def _ai_move():
    global hint_from_square, hint_to_square
    global selected_square, possible_moves_for_selected

    if board.is_game_over() or game_over_by_resign:
        return
    if board.turn != AI_COLOR:
        return

    move = chess_bot.choose_ai_move(board, AI_COLOR, DIFFICULTY)
    if move is not None:
        _record_move(move)
        board.push(move)

    # Clear transient highlights after AI move
    hint_from_square = None
    hint_to_square = None
    selected_square = None
    possible_moves_for_selected = set()


# Handle a click from the UI
def handle_square_click(row, col):
    global selected_square, hint_from_square, hint_to_square
    global pending_promotion_from, pending_promotion_to
    global possible_moves_for_selected

    if board.is_game_over() or game_over_by_resign:
        return {"promotion_pending": False}

    # Clear hint and possible moves when player interacts
    hint_from_square = None
    hint_to_square = None
    possible_moves_for_selected = set()

    sq = gui_to_square(row, col)

    # First click selects a player piece and shows legal destinations
    if selected_square is None:
        piece = board.piece_at(sq)
        if piece is None:
            return {"promotion_pending": False}
        if piece.color != USER_COLOR or board.turn != USER_COLOR:
            return {"promotion_pending": False}

        selected_square = sq

        dests = set()
        for mv in board.legal_moves:
            if mv.from_square == sq:
                dests.add(mv.to_square)
        possible_moves_for_selected = dests

        return {"promotion_pending": False}

    # Second click attempts a move from selected_square to clicked square
    from_sq = selected_square
    to_sq = sq
    piece = board.piece_at(from_sq)

    if piece is None or board.turn != USER_COLOR:
        selected_square = None
        possible_moves_for_selected = set()
        return {"promotion_pending": False}

    # Promotion request is handled by UI popup
    if piece.piece_type == chess.PAWN:
        rank_to = chess.square_rank(to_sq)
        is_promo = (
            (piece.color == chess.WHITE and rank_to == 7)
            or (piece.color == chess.BLACK and rank_to == 0)
        )
        if is_promo:
            pending_promotion_from = from_sq
            pending_promotion_to = to_sq
            selected_square = None
            possible_moves_for_selected = set()
            return {"promotion_pending": True}

    move = chess.Move(from_sq, to_sq)
    if move in board.legal_moves:
        _record_move(move)
        board.push(move)

    selected_square = None
    possible_moves_for_selected = set()

    # AI responds after human move
    _ai_move()

    return {"promotion_pending": False}


# Apply promotion piece choice from UI
def apply_promotion(piece_type):
    global pending_promotion_from, pending_promotion_to
    global selected_square, hint_from_square, hint_to_square, possible_moves_for_selected

    if pending_promotion_from is None or pending_promotion_to is None:
        return
    if board.is_game_over() or game_over_by_resign:
        pending_promotion_from = None
        pending_promotion_to = None
        return

    move = chess.Move(
        pending_promotion_from,
        pending_promotion_to,
        promotion=piece_type,
    )
    if move in board.legal_moves:
        _record_move(move)
        board.push(move)

    pending_promotion_from = None
    pending_promotion_to = None
    selected_square = None
    hint_from_square = None
    hint_to_square = None
    possible_moves_for_selected = set()

    _ai_move()


# Compute a hint move for the human side
def request_hint():
    global hint_from_square, hint_to_square

    if board.is_game_over() or game_over_by_resign:
        hint_from_square = None
        hint_to_square = None
        return

    move = chess_hint.choose_hint_move(board, USER_COLOR)
    if move is None:
        hint_from_square = None
        hint_to_square = None
        return

    hint_from_square = move.from_square
    hint_to_square = move.to_square


# Mark game as ended by resignation
def resign():
    global game_over_by_resign, resign_winner
    global selected_square, hint_from_square, hint_to_square, possible_moves_for_selected

    if game_over_by_resign or board.is_game_over():
        return

    resign_winner = "Black" if USER_COLOR == chess.WHITE else "White"
    game_over_by_resign = True

    selected_square = None
    hint_from_square = None
    hint_to_square = None
    possible_moves_for_selected = set()
