# File: chess_bot.py
# Assignment: Final Project (AI Chess)
# Description: AI move selection (easy random, medium ML, hard ML + minimax).
# Author: Lev Katkov
# Course: CSI 480
# Semester: Fall 2025
# Date: 12/20/25

import random

import ml_bot
import chess_hint

HARD_DEPTH = 4
ML_BIAS_CP_RANGE = 200


# Easy: random legal move
def choose_move_easy(board):
    moves = list(board.legal_moves)
    if not moves:
        return None
    return moves[random.randrange(len(moves))]


# Medium: ML move, fallback to random
def choose_move_ml(board, ai_color):
    move = ml_bot.choose_ml_move(board, ai_color)
    if move is not None:
        return move
    return choose_move_easy(board)


# Score each root move using the ML model
def _root_moves_with_ml_scores(board, ai_color):
    scored = []
    moves = list(board.legal_moves)

    if ml_bot.MODEL is None:
        for move in moves:
            scored.append((move, 0.5))
        return scored

    for move in moves:
        prob = ml_bot.evaluate_move(board, move, ai_color)
        scored.append((move, prob))
    return scored


# Hard fallback: pure minimax when ML model is missing
def _choose_move_minimax_pure(board, ai_color, depth):
    if board.is_game_over():
        return None

    score, best_move = chess_hint.minimax_ab(
        board,
        depth,
        ai_color,
        -chess_hint.INFINITY,
        chess_hint.INFINITY,
    )
    return best_move


# Hard: ML ordering at root + minimax deeper
def choose_move_minimax_mlroot(board, ai_color, depth):
    if board.is_game_over():
        return None

    if ml_bot.MODEL is None:
        return _choose_move_minimax_pure(board, ai_color, depth)

    root_scored = _root_moves_with_ml_scores(board, ai_color)
    if not root_scored:
        return None

    root_scored.sort(key=lambda x: x[1], reverse=True)

    best_moves = []
    best_total = -10**9
    eps = 1e-4 #epsilon to avoid errors

    alpha = -chess_hint.INFINITY
    beta = chess_hint.INFINITY

    for move, win_prob in root_scored:
        board.push(move)
        search_score, _ = chess_hint.minimax_ab(
            board,
            depth - 1,
            ai_color,
            alpha,
            beta,
        )
        board.pop()

        ml_bias = (win_prob - 0.5) * ML_BIAS_CP_RANGE
        total_score = search_score + ml_bias

        if total_score > best_total + eps:
            best_total = total_score
            best_moves = [move]
        elif abs(total_score - best_total) <= eps:
            best_moves.append(move)

        if total_score > alpha:
            alpha = total_score
        if alpha >= beta:
            break

    if not best_moves:
        return _choose_move_minimax_pure(board, ai_color, depth)

    return random.choice(best_moves)


# Main entry point used by chess_logic
def choose_ai_move(board, ai_color, difficulty):
    if board.is_game_over():
        return None

    if difficulty == "easy":
        return choose_move_easy(board)

    if difficulty == "medium":
        return choose_move_ml(board, ai_color)

    if difficulty == "hard":
        return choose_move_minimax_mlroot(board, ai_color, HARD_DEPTH)

    return choose_move_ml(board, ai_color)
