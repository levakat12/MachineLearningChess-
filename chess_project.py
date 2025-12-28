# File: chess_project.py
# Assignment: Final Project (AI Chess)
# Description: Tkinter UI for playing chess vs AI.
# Author: Lev Katkov
# Course: CSI 480
# Semester: Fall 2025
# Date: 12/20/25
#
# Problem solved:
# This project is a small chess program where a player(any user) plays against an AI opponent.
# I used Tkinter to create a whole GUI for the game. The user interacts with GUI by clicking squares and making moves. I tried to replicate UI to look closer to online analogs, like chess.com
# The base of the program is basic chess where it validates moves, updates the board and stops on checkmate, stalemate or draw.
#
# AI technique used:
# The AI uses search(like minimax with alpha beta pruning) and machine learning depending on the difficulty level.
# For hard difficulty, I use a joint approach that combines Machine Learning and minimax search.
# First, the ML model scores or ranks candidate moves using features from the current position.
# Then I run minimax with alpha beta pruning to search deeper and choose the best move.
# The ML part helps the search by ordering moves so strong moves are explored first which improves pruning.
# The minimax part makes the final decision using lookahead not only the ML prediction.
# For medium difficulty, I use only the supervised learning model trained from Lichess PGN data.
# The model is a simple linear classifier trained with SGD using logistic loss and it predicts a win probability.
# Terminal states are handled first like checkmate or draws.
#
# Issues encountered:
# PGN data is extra large and slow to process so training needs filtering and simplifications.
# Some games have missing headers or unusual results so they must be skipped.
# The ML model is intentionally simple for runtime and training time so it is not as strong as real engines(just for study case).
# If the model file is missing the program falls back to pure minimax so the game still works().
#
# Interesting piece of code:
# The hard difficulty(when bot is set to hard mode) of the move selection is the most interesting part.
# It uses the ML model to rank legal moves first then minimax with alpha beta pruning searches deeper.
# This reduces the number of explored positions while keeping minimax decision making.
#
# Outcome:
# The final program can play legal chess and offer multiple difficulty levels.
# I improved my understanding of how alpha beta pruning reduces the amount of search work.
# I also learned how basic feature design and a simple model can support a game AI.
# Finally, I experimented with various connected UI input, game rules and AI decision making into one program, without writing it in one file like an average python program is done.
# References:
# Lichess Open Database. "Public Game Database"
# https://database.lichess.org/
#
# ChessProgramming.org. "Point Value by Regression Analysis."
# https://www.chessprogramming.org/Point_Value_by_Regression_Analysis
#
# ChessProgramming.org. "Point Value."
# https://www.chessprogramming.org/Point_Value
#
# ChessProgramming.org. "Evaluation."
# https://www.chessprogramming.org/Evaluation
#
# ChessProgramming.org. "Texel’s Tuning Method."
# https://www.chessprogramming.org/Texel%27s_Tuning_Method
#
# FreeCodeCamp. "A Step-by-Step Guide to Building a Simple Chess AI."
# https://www.freecodecamp.org/news/simple-chess-ai-step-by-step-1d55a9266977/
#
# Isaac Cheng et al. "Machine Learning to Study Patterns in Chess Games." GitHub project.
# https://github.com/IsaacCheng9/machine-learning-in-chess
#
# Journal of Student Research. "Determining Chess Piece Values Using Machine Learning."
# https://www.jsr.org/hs/index.php/path/article/view/4356
#
# python-chess. "python-chess Documentation."
# https://python-chess.readthedocs.io/
#
# Real Python. "Python GUI Programming: Your Tkinter Tutorial."
# https://realpython.com/python-gui-tkinter/
#
# Python Software Foundation. "Graphical User Interfaces with Tk (tkinter documentation)."
# https://docs.python.org/3/library/tk.html
#
# TkDocs. "Modern Tkinter for GUI Development."
# https://www.tkdocs.com/
#
# PythonGuis. "Create GUI Applications with Python & Tkinter."
# https://www.pythonguis.com/tkinter/
#
# Geeks for Geeks. "Python Tkinter Tutorial."
# https://www.geeksforgeeks.org/python/python-tkinter-tutorial/
#
# SCIKIT-learn documentation:
# https://scikit-learn.org/stable/modules/sgd.html
import os
import random
import tkinter as tk
from PIL import Image, ImageTk

import chess
import chess_logic

#colors for GUI
LIGHT_COLOR = "#F0D9B5"
DARK_COLOR = "#B58863"
SELECT_COLOR = "#F7EC6A"
HINT_COLOR = "#90EE90"
POSSIBLE_COLOR = "#ADD8E6"
LAST_MOVE_COLOR = "#FFA500"

# Main window
root = tk.Tk()
root.title("Chess For CSI 480")
root.resizable(False, False)

# Two screens
setup_frame = tk.Frame(root)
board_frame = tk.Frame(root)

# Image cache
piece_images = {}
EMPTY_IMAGE = None

# Board UI
buttons = []
status_label = None
captured_white_label = None
captured_black_label = None

# Move log UI (scrollable)
moves_sidebar = None
moves_canvas = None
moves_list_frame = None

# Setup state
current_difficulty = "medium"
difficulty_label = None


# Load and resize piece images into PhotoImage objects
def load_piece_images():
    global EMPTY_IMAGE

    size = 64
    file_map = {
        "P": "w_pawn_1x.png",
        "N": "w_knight_1x.png",
        "B": "w_bishop_1x.png",
        "R": "w_rook_1x.png",
        "Q": "w_queen_1x.png",
        "K": "w_king_1x.png",
        "p": "b_pawn_1x.png",
        "n": "b_knight_1x.png",
        "b": "b_bishop_1x.png",
        "r": "b_rook_1x.png",
        "q": "b_queen_1x.png",
        "k": "b_king_1x.png",
    }

    base_dir = os.path.dirname(__file__)
    pieces_dir = os.path.join(base_dir, "chess_pieces")

    for symbol, filename in file_map.items():
        path = os.path.join(pieces_dir, filename)
        img = Image.open(path).resize((size, size), Image.LANCZOS)
        piece_images[symbol] = ImageTk.PhotoImage(img)

    # Transparent image for empty squares
    empty = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    EMPTY_IMAGE = ImageTk.PhotoImage(empty)


# Convert piece symbol to the correct image for Tkinter
def piece_to_image(symbol):
    if symbol is None:
        return EMPTY_IMAGE
    return piece_images.get(symbol, EMPTY_IMAGE)


# Rebuild move list (right panel) in rows: "1.  e4   e5"
def update_move_log_view():
    global moves_list_frame
    if moves_list_frame is None:
        return

    for child in moves_list_frame.winfo_children():
        child.destroy()

    moves = chess_logic.get_move_log()

    # Group into full moves: White + Black per row
    rows = []
    for idx, entry in enumerate(moves):
        row_idx = idx // 2
        if row_idx >= len(rows):
            rows.append({"num": row_idx + 1, "White": None, "Black": None})

        color = entry.get("color", "White")
        if color not in ("White", "Black"):
            color = "White"
        rows[row_idx][color] = entry

    for row_data in rows:
        row_frame = tk.Frame(moves_list_frame)
        row_frame.pack(anchor="w", pady=1, fill="x")

        move_num = row_data["num"]

        num_label = tk.Label(
            row_frame,
            text=f"{move_num}.",
            font=("Times New Roman", 10),
            width=3,
            anchor="e",
        )
        num_label.grid(row=0, column=0, padx=(0, 4))

        def san_for(side):
            entry = row_data.get(side)
            if entry is None:
                return ""
            return entry.get("san", "")

        white_label = tk.Label(
            row_frame,
            text=san_for("White"),
            font=("Times New Roman", 10),
            width=6,
            anchor="w",
        )
        white_label.grid(row=0, column=1, padx=(0, 10))

        black_label = tk.Label(
            row_frame,
            text=san_for("Black"),
            font=("Times New Roman", 10),
            width=6,
            anchor="w",
        )
        black_label.grid(row=0, column=2)


# Refresh all board buttons, highlights, labels and move list
def update_board_view():
    for row in range(8):
        for col in range(8):
            btn = buttons[row][col]

            symbol = chess_logic.get_piece_symbol_at_gui(row, col)
            img = piece_to_image(symbol)
            btn.config(image=img, text="")
            btn.image = img

            if chess_logic.is_light_square_gui(row, col):
                base_color = LIGHT_COLOR
            else:
                base_color = DARK_COLOR

            # Highlight priority: selected, hint, last move, possible moves
            if chess_logic.is_selected_gui_square(row, col):
                btn.config(bg=SELECT_COLOR)
            elif chess_logic.is_hint_gui_square(row, col):
                btn.config(bg=HINT_COLOR)
            elif chess_logic.is_last_move_gui_square(row, col):
                btn.config(bg=LAST_MOVE_COLOR)
            elif chess_logic.is_possible_move_gui_square(row, col):
                btn.config(bg=POSSIBLE_COLOR)
            else:
                btn.config(bg=base_color)

    status_label.config(text=chess_logic.get_status_message())

    white_str, black_str = chess_logic.get_captured_strings()
    captured_white_label.config(text=white_str)
    captured_black_label.config(text=black_str)

    update_move_log_view()


# Handle a click on one square and let chess_logic decide what it means
def on_square_click(row, col):
    result = chess_logic.handle_square_click(row, col)

    if result and result.get("promotion_pending"):
        ask_promotion_piece()

    update_board_view()


# Popup window for choosing a promotion piece
def ask_promotion_piece():
    win = tk.Toplevel(root)
    win.title("Promote pawn")
    win.transient(root)
    win.grab_set()

    label = tk.Label(win, text="Choose promotion piece:", font=("Times New Roman", 12))
    label.pack(padx=10, pady=10)

    # Apply choice in logic, close popup, refresh UI
    def set_choice_and_close(piece_type):
        chess_logic.apply_promotion(piece_type)
        win.destroy()
        update_board_view()

    btn_frame = tk.Frame(win)
    btn_frame.pack(padx=10, pady=10)

    q_btn = tk.Button(
        btn_frame,
        text="Queen",
        width=8,
        font=("Times New Roman", 11),
        command=lambda: set_choice_and_close(chess.QUEEN),
    )
    r_btn = tk.Button(
        btn_frame,
        text="Rook",
        width=8,
        font=("Times New Roman", 11),
        command=lambda: set_choice_and_close(chess.ROOK),
    )
    b_btn = tk.Button(
        btn_frame,
        text="Bishop",
        width=8,
        font=("Times New Roman", 11),
        command=lambda: set_choice_and_close(chess.BISHOP),
    )
    n_btn = tk.Button(
        btn_frame,
        text="Knight",
        width=8,
        font=("Times New Roman", 11),
        command=lambda: set_choice_and_close(chess.KNIGHT),
    )

    q_btn.grid(row=0, column=0, padx=4, pady=2)
    r_btn.grid(row=0, column=1, padx=4, pady=2)
    b_btn.grid(row=1, column=0, padx=4, pady=2)
    n_btn.grid(row=1, column=1, padx=4, pady=2)

    win.wait_window()


# Ask logic to compute and show a hint
def on_hint():
    chess_logic.request_hint()
    update_board_view()


# Resign the game
def on_resign():
    chess_logic.resign()
    update_board_view()


# Build the board screen (board, labels, buttons, move log sidebar)
def build_board_screen():
    global buttons, status_label, captured_white_label, captured_black_label
    global moves_sidebar, moves_canvas, moves_list_frame

    for child in board_frame.winfo_children():
        child.destroy()
    buttons = []

    board_frame.pack(padx=10, pady=10)

    # Create 8x8 buttons
    for row in range(8):
        row_buttons = []
        for col in range(8):
            btn = tk.Button(
                board_frame,
                command=lambda r=row, c=col: on_square_click(r, c),
                bd=0,
                highlightthickness=0,
            )
            btn.grid(row=row + 1, column=col + 1)
            row_buttons.append(btn)
        buttons.append(row_buttons)

    # File labels (a-h)
    for col in range(8):
        file_char = chess_logic.get_file_label_for_gui_col(col)
        top_lbl = tk.Label(board_frame, text=file_char, font=("Times New Roman", 10))
        bottom_lbl = tk.Label(board_frame, text=file_char, font=("Times New Roman", 10))
        top_lbl.grid(row=0, column=col + 1)
        bottom_lbl.grid(row=9, column=col + 1)

    # Rank labels (1-8)
    for row in range(8):
        rank_char = chess_logic.get_rank_label_for_gui_row(row)
        left_lbl = tk.Label(board_frame, text=rank_char, font=("Times New Roman", 10))
        right_lbl = tk.Label(board_frame, text=rank_char, font=("Times New Roman", 10))
        left_lbl.grid(row=row + 1, column=0)
        right_lbl.grid(row=row + 1, column=9)

    status_label = tk.Label(board_frame, text="", font=("Times New Roman", 14))
    status_label.grid(row=10, column=0, columnspan=10, pady=5)

    captured_white_label = tk.Label(board_frame, text="", font=("Times New Roman", 12))
    captured_white_label.grid(row=11, column=0, columnspan=10, pady=2)

    captured_black_label = tk.Label(board_frame, text="", font=("Times New Roman", 12))
    captured_black_label.grid(row=12, column=0, columnspan=10, pady=2)

    hint_button = tk.Button(
        board_frame,
        text="Hint (search)",
        font=("Times New Roman", 12),
        command=on_hint,
    )
    hint_button.grid(row=13, column=0, columnspan=10, pady=5)

    resign_button = tk.Button(
        board_frame,
        text="Resign",
        font=("Times New Roman", 12),
        command=on_resign,
    )
    resign_button.grid(row=14, column=0, columnspan=10, pady=5)

    # Move log sidebar
    moves_sidebar = tk.Frame(board_frame)
    moves_sidebar.grid(row=0, column=10, rowspan=15, sticky="nsw", padx=(10, 0))

    title_lbl = tk.Label(moves_sidebar, text="Moves", font=("Times New Roman", 12, "bold"))
    title_lbl.pack(anchor="w", pady=(0, 5))

    moves_canvas = tk.Canvas(
        moves_sidebar,
        width=150,
        height=380,
        borderwidth=0,
        highlightthickness=0,
    )
    scrollbar = tk.Scrollbar(moves_sidebar, orient="vertical", command=moves_canvas.yview)

    moves_list_frame = tk.Frame(moves_canvas)

    # Update scroll region when the frame grows
    def on_frame_configure(event):
        moves_canvas.configure(scrollregion=moves_canvas.bbox("all"))

    moves_list_frame.bind("<Configure>", on_frame_configure)

    moves_canvas.create_window((0, 0), window=moves_list_frame, anchor="nw")
    moves_canvas.configure(yscrollcommand=scrollbar.set)

    moves_canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    update_board_view()


# Hide both frames so only one screen is visible
def hide_all_frames():
    setup_frame.pack_forget()
    board_frame.pack_forget()


# Setup screen difficulty buttons
def set_difficulty_easy():
    global current_difficulty
    current_difficulty = "easy"
    difficulty_label.config(text="Difficulty: easy")


def set_difficulty_medium():
    global current_difficulty
    current_difficulty = "medium"
    difficulty_label.config(text="Difficulty: medium")


def set_difficulty_hard():
    global current_difficulty
    current_difficulty = "hard"
    difficulty_label.config(text="Difficulty: hard")


# Start game as White
def start_as_white():
    chess_logic.start_new_game(chess.WHITE, current_difficulty)
    hide_all_frames()
    build_board_screen()


# Start game as Black
def start_as_black():
    chess_logic.start_new_game(chess.BLACK, current_difficulty)
    hide_all_frames()
    build_board_screen()


# Start game with random side
def start_as_random():
    color = random.choice([chess.WHITE, chess.BLACK])
    chess_logic.start_new_game(color, current_difficulty)
    hide_all_frames()
    build_board_screen()


# Build setup screen (difficulty and side selection)
def build_setup_screen():
    global difficulty_label

    for child in setup_frame.winfo_children():
        child.destroy()
    setup_frame.pack(padx=20, pady=20)

    title = tk.Label(setup_frame, text="AI Chess - Setup", font=("Times New Roman", 18))
    title.pack(pady=10)

    diff_title = tk.Label(setup_frame, text="Choose bot difficulty:", font=("Times New Roman", 12))
    diff_title.pack(pady=5)

    diff_frame = tk.Frame(setup_frame)
    diff_frame.pack(pady=5)

    easy_btn = tk.Button(diff_frame, text="Easy", width=8,
                         font=("Times New Roman", 11), command=set_difficulty_easy)
    easy_btn.grid(row=0, column=0, padx=4)

    medium_btn = tk.Button(diff_frame, text="Medium", width=8,
                           font=("Times New Roman", 11), command=set_difficulty_medium)
    medium_btn.grid(row=0, column=1, padx=4)

    hard_btn = tk.Button(diff_frame, text="Hard", width=8,
                         font=("Times New Roman", 11), command=set_difficulty_hard)
    hard_btn.grid(row=0, column=2, padx=4)

    difficulty_label = tk.Label(
        setup_frame,
        text="Difficulty: " + current_difficulty,
        font=("Times New Roman", 11),
    )
    difficulty_label.pack(pady=5)

    side_title = tk.Label(setup_frame, text="Choose your side:", font=("Times New Roman", 12))
    side_title.pack(pady=5)

    side_frame = tk.Frame(setup_frame)
    side_frame.pack(pady=5)

    white_btn = tk.Button(side_frame, text="Play as White", width=15,
                          font=("Times New Roman", 11), command=start_as_white)
    white_btn.grid(row=0, column=0, padx=4)

    random_btn = tk.Button(side_frame, text="Random side", width=15,
                           font=("Times New Roman", 11), command=start_as_random)
    random_btn.grid(row=0, column=1, padx=4)

    black_btn = tk.Button(side_frame, text="Play as Black", width=15,
                          font=("Times New Roman", 11), command=start_as_black)
    black_btn.grid(row=0, column=2, padx=4)


# App startup
load_piece_images()
chess_logic.init_logic()
build_setup_screen()
root.mainloop()
