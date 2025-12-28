# File: ml_bot.py
# Assignment: Final Project (AI Chess)
# Description: Loads sklearn model and picks moves using predicted win probability.
# Author: Lev Katkov
# Course: CSI 480
# Semester: Fall 2025
# Date: 12/20/25
import os
import pickle
import random
import pandas as pd
import ml_features

MODEL = None
FEATURE_COLUMNS = None


# Load saved model + feature column order
def load_model():
    global MODEL, FEATURE_COLUMNS

    base_dir = os.path.dirname(__file__)
    path = os.path.join(base_dir, "ml_chess_model.pkl")

    try:
        f = open(path, "rb")
    except Exception as e:
        print("Could not open ML model file:", e)
        MODEL = None
        FEATURE_COLUMNS = None
        return

    data = pickle.load(f)
    f.close()

    MODEL = data.get("model")
    FEATURE_COLUMNS = data.get("columns")

    if MODEL is not None and FEATURE_COLUMNS is not None:
        print("ML model loaded from", path, "with", len(FEATURE_COLUMNS), "features.")
    else:
        print("Invalid model file:", path)
        MODEL = None
        FEATURE_COLUMNS = None


load_model()


# Predict win probability for ai_color after the move
def evaluate_move(board, move, ai_color):
    if MODEL is None:
        return 0.0

    board.push(move)
    feats = ml_features.extract_features(board, ai_color)
    board.pop()

    df = pd.DataFrame([feats])

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    df = df[FEATURE_COLUMNS]

    try:
        probs = MODEL.predict_proba(df)[0]
        win_prob = float(probs[1])
    except Exception:
        win_prob = 0.0

    return win_prob


# Choose the move with best predicted probability (ties broken randomly)
def choose_ml_move(board, ai_color):
    if MODEL is None:
        return None

    best_moves = []
    best_prob = -1.0
    eps = 1e-4

    for move in board.legal_moves:
        prob = evaluate_move(board, move, ai_color)
        if prob > best_prob + eps:
            best_prob = prob
            best_moves = [move]
        elif abs(prob - best_prob) <= eps:
            best_moves.append(move)

    if not best_moves:
        return None

    return random.choice(best_moves)
