# File: ml_features.py
# Assignment: Final Project (AI Chess)
# Description: Feature extraction for ML model (material, turn, center).
# Author: Lev Katkov
# Course: CSI 480
# Semester: Fall 2025
# Date: 12/20/25

import chess

PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


# Sum of piece distances from the center (lower is better)
def _center_distance_sum(board, color):
    total = 0.0
    for sq, piece in board.piece_map().items():
        if piece.color != color:
            continue
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        total = total + abs(file_idx - 3.5) + abs(rank_idx - 3.5)
    return total


# Convert a board position into numeric features for one color's view
def extract_features(board, color):
    opp_color = chess.BLACK if color == chess.WHITE else chess.WHITE
    feats = {}

    my_material = 0
    opp_material = 0

    for pt in PIECE_TYPES:
        my_count = len(board.pieces(pt, color))
        opp_count = len(board.pieces(pt, opp_color))

        feats["my_" + chess.piece_symbol(pt)] = my_count
        feats["opp_" + chess.piece_symbol(pt)] = opp_count

        value = PIECE_VALUES[pt]
        my_material = my_material + value * my_count
        opp_material = opp_material + value * opp_count

    feats["my_material"] = my_material
    feats["opp_material"] = opp_material
    feats["material_diff"] = my_material - opp_material

    feats["turn_is_mine"] = 1 if board.turn == color else 0

    my_center_dist = _center_distance_sum(board, color)
    opp_center_dist = _center_distance_sum(board, opp_color)

    feats["my_center_score"] = -my_center_dist
    feats["opp_center_score"] = -opp_center_dist

    return feats
