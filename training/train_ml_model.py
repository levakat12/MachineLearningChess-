# File: training/train_ml_model.py
# Assignment: Final Project (AI Chess)
# Description: Train a simple sklearn model from Lichess PGN (optionally filtered by Elo).
# Author: Lev Katkov
# Course: CSI 480
# Semester: Fall 2025
# Date: 12/20/25
import io
import os
import sys
import pickle

import chess
import chess.pgn
import zstandard as zstd
import pandas as pd
from sklearn.linear_model import SGDClassifier

SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

PGN_FILES = [
    os.path.join(PROJECT_ROOT, "lichess_db_standard_rated_2025-11.pgn.zst")
]

MAX_GAMES_PER_FILE = 5000000
CHUNK_SIZE = 50000

OUTPUT_MODEL = os.path.join(PROJECT_ROOT, "ml_chess_model.pkl")

sys.path.append(PROJECT_ROOT)
import ml_features


# Open a PGN stream (plain PGN or .zst compressed)
def open_pgn_stream(path):
    if path.endswith(".zst"):
        try:
            fh = open(path, "rb")
        except Exception as e:
            print("Could not open compressed file:", path, "error:", e)
            return None
        dctx = zstd.ZstdDecompressor()
        stream = dctx.stream_reader(fh)
        return io.TextIOWrapper(stream, encoding="utf-8")

    try:
        return open(path, "r", encoding="utf-8")
    except Exception as e:
        print("Could not open PGN file:", path, "error:", e)
        return None


# Convert game result to a label for the player to move (win = 1 else 0)
def outcome_for_color(result_str, color):
    if result_str == "1-0":
        return 1 if color == chess.WHITE else 0
    if result_str == "0-1":
        return 1 if color == chess.BLACK else 0
    if result_str == "1/2-1/2":
        return 0
    return None


# Optional filter: keep games where both players are strong
def strong_game(game):
    w = game.headers.get("WhiteElo", "")
    b = game.headers.get("BlackElo", "")
    try:
        w_elo = int(w)
        b_elo = int(b)
    except Exception:
        return True
    return (w_elo >= 2000 and b_elo >= 2000)


print("Creating SGDClassifier...")
clf = SGDClassifier(
    loss="log_loss",
    max_iter=1,
    tol=None
)

first_chunk = True
rows = []
labels = []
total_positions = 0

for path in PGN_FILES:
    print("Reading:", path)
    f = open_pgn_stream(path)
    if f is None:
        continue

    game_count = 0

    while True:
        game = chess.pgn.read_game(f)
        if game is None:
            break

        game_count = game_count + 1

        if (MAX_GAMES_PER_FILE is not None) and (game_count > MAX_GAMES_PER_FILE):
            break

        result_str = game.headers.get("Result", "*")
        if result_str not in ("1-0", "0-1", "1/2-1/2"):
            continue

        if not strong_game(game):
            continue

        board = game.board()
        node = game

        while not node.is_end():
            next_node = node.variation(0)
            move = next_node.move
            color_to_move = board.turn

            label = outcome_for_color(result_str, color_to_move)
            if label is None:
                break

            # Push move first, then learn from the resulting position
            board.push(move)
            feats = ml_features.extract_features(board, color_to_move)

            rows.append(feats)
            labels.append(label)
            total_positions = total_positions + 1

            # Train in chunks so memory stays stable
            if len(rows) >= CHUNK_SIZE:
                df = pd.DataFrame(rows)
                y = pd.Series(labels)

                if first_chunk:
                    clf.partial_fit(df, y, classes=[0, 1])
                    first_chunk = False
                else:
                    clf.partial_fit(df, y)

                print("Trained chunk, positions:", total_positions)

                rows = []
                labels = []

            node = next_node

        if game_count % 500 == 0:
            print("Games:", game_count, "positions:", total_positions)

    f.close()
    print("Finished file", path, "games:", game_count)

# Train any leftover data
if rows:
    df = pd.DataFrame(rows)
    y = pd.Series(labels)

    if first_chunk:
        clf.partial_fit(df, y, classes=[0, 1])
        first_chunk = False
    else:
        clf.partial_fit(df, y)

    print("Final chunk trained, positions:", total_positions)

# Save model + feature column order
if not first_chunk:
    data_to_save = {"model": clf, "columns": list(df.columns)}
    out_f = open(OUTPUT_MODEL, "wb")
    pickle.dump(data_to_save, out_f)
    out_f.close()
    print("Model saved to:", OUTPUT_MODEL)
else:
    print("No data collected, model not saved.")
