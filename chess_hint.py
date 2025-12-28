# File: chess_hint.py
# Assignment: Final Project (AI Chess)
# Description: Minimax + alpha-beta used for hints and hard AI search.
# Author: Lev Katkov
# Course: CSI 480
# Semester: Fall 2025
# Date: 12/20/25

import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

INFINITY = 10**9 #hard coded infinity
HINT_DEPTH = 3


# Material score from one colors view
def material_score(board, color):
    score = 0
    for pt, value in PIECE_VALUES.items():
        my_count = len(board.pieces(pt, color))
        opp_count = len(board.pieces(pt, not color))
        score = score + value * (my_count - opp_count)
    return score


# Static eval: material + simple mobility, with checkmate/draw handling
def evaluate_board(board, color):
    if board.is_checkmate():
        return -INFINITY if board.turn == color else INFINITY

    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0

    score = material_score(board, color)

    if board.turn == color:
        mobility = board.legal_moves.count()
    else:
        mobility = -board.legal_moves.count()

    score = score + 5 * mobility
    return score


# Move ordering score (captures and promotions first)
def _move_order_score(board, move):
    score = 0

    attacker = board.piece_at(move.from_square)
    target = board.piece_at(move.to_square)

    if target is not None and attacker is not None:
        target_val = PIECE_VALUES.get(target.piece_type, 0)
        attacker_val = PIECE_VALUES.get(attacker.piece_type, 0)
        score = score + 10 * target_val - attacker_val

    if move.promotion is not None:
        promo_val = PIECE_VALUES.get(move.promotion, 0)
        score = score + 20 * promo_val

    return score


# Legal moves sorted best first for better pruning
def _ordered_legal_moves(board):
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: _move_order_score(board, m), reverse=True)
    return moves


# Minimax with alpha-beta, returns (score, best_move)
def minimax_ab(board, depth, ai_color, alpha, beta):
    if depth == 0 or board.is_game_over():
        return evaluate_board(board, ai_color), None

    maximizing = board.turn == ai_color
    best_score = -INFINITY if maximizing else INFINITY
    best_move = None

    for move in _ordered_legal_moves(board):
        board.push(move)
        score, _ = minimax_ab(board, depth - 1, ai_color, alpha, beta)
        board.pop()

        if maximizing:
            if score > best_score:
                best_score = score
                best_move = move
            if best_score > alpha:
                alpha = best_score
        else:
            if score < best_score:
                best_score = score
                best_move = move
            if best_score < beta:
                beta = best_score

        if beta <= alpha:
            break

    return best_score, best_move


# Public hint function used by UI
def choose_hint_move(board, color):
    if board.is_game_over():
        return None

    score, move = minimax_ab(board, HINT_DEPTH, color, -INFINITY, INFINITY)
    return move
