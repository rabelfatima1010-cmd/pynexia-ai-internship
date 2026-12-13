"""
Tic-Tac-Toe AI - play against the computer (Python + Tkinter GUI)

Game representation:
    board        - list of 9 cells (index 0..8), each "X", "O" or "" (empty)
                       0 | 1 | 2
                       3 | 4 | 5
                       6 | 7 | 8
    legal moves  - indexes of empty cells
    win check    - any of the 8 lines (3 rows, 3 columns, 2 diagonals)
                   filled by the same player; draw when the board is full

AI strategies (choose a difficulty in the window):
    Easy   - random legal move
    Medium - heuristic rules: win if possible > block the player >
             take the centre > take a corner > take a side
    Hard   - Minimax with alpha-beta pruning (unbeatable)

Run:  python tic_tac_toe.py
"""

import math
import random
import tkinter as tk

HUMAN, AI, EMPTY = "X", "O", ""
DRAW = "Draw"

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
    (0, 4, 8), (2, 4, 6),              # diagonals
]


# --------------------------------------------------------------------------
# Game logic
# --------------------------------------------------------------------------
def legal_moves(board):
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def check_winner(board):
    """Return (result, winning_line). result is "X", "O", "Draw" or None."""
    for a, b, c in WIN_LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a], (a, b, c)
    if EMPTY not in board:
        return DRAW, None
    return None, None


# --------------------------------------------------------------------------
# AI strategy 1: Minimax with alpha-beta pruning
# --------------------------------------------------------------------------
def minimax(board, ai_turn, depth, alpha, beta):
    """Score the board from the AI's point of view.

    +10 - depth : AI wins (sooner is better)
    depth - 10  : human wins (later is better)
    0           : draw
    """
    result, _ = check_winner(board)
    if result == AI:
        return 10 - depth
    if result == HUMAN:
        return depth - 10
    if result == DRAW:
        return 0

    if ai_turn:                               # maximising player
        best = -math.inf
        for move in legal_moves(board):
            board[move] = AI
            best = max(best, minimax(board, False, depth + 1, alpha, beta))
            board[move] = EMPTY
            alpha = max(alpha, best)
            if beta <= alpha:                 # prune: human won't allow this
                break
        return best

    best = math.inf                           # minimising player
    for move in legal_moves(board):
        board[move] = HUMAN
        best = min(best, minimax(board, True, depth + 1, alpha, beta))
        board[move] = EMPTY
        beta = min(beta, best)
        if beta <= alpha:                     # prune: AI won't allow this
            break
    return best


def minimax_move(board):
    """Pick the best move; ties are broken randomly so games vary."""
    best_score, best_moves = -math.inf, []
    for move in legal_moves(board):
        board[move] = AI
        score = minimax(board, False, 1, -math.inf, math.inf)
        board[move] = EMPTY
        if score > best_score:
            best_score, best_moves = score, [move]
        elif score == best_score:
            best_moves.append(move)
    return random.choice(best_moves)


# --------------------------------------------------------------------------
# AI strategy 2: heuristic decision rules
# --------------------------------------------------------------------------
def find_winning_move(board, player):
    """Return a move that completes a line for `player`, or None."""
    for move in legal_moves(board):
        board[move] = player
        won = check_winner(board)[0] == player
        board[move] = EMPTY
        if won:
            return move
    return None


def heuristic_move(board):
    move = find_winning_move(board, AI)          # 1. win now
    if move is None:
        move = find_winning_move(board, HUMAN)   # 2. block the player
    if move is None and board[4] == EMPTY:
        move = 4                                 # 3. take the centre
    if move is None:
        corners = [i for i in (0, 2, 6, 8) if board[i] == EMPTY]
        sides = [i for i in (1, 3, 5, 7) if board[i] == EMPTY]
        move = random.choice(corners or sides)   # 4. corner, then 5. side
    return move


def random_move(board):
    return random.choice(legal_moves(board))


STRATEGIES = {"Easy": random_move, "Medium": heuristic_move, "Hard": minimax_move}


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
BG = "#16181d"
PANEL = "#22252c"
CELL = "#2b2f38"
CELL_WIN = "#2f6f4f"
TEXT = "#e8e8e8"
MUTED = "#9aa0aa"
X_COLOR = "#4fc3f7"
O_COLOR = "#ffb74d"
ACCENT = "#c6f432"


class TicTacToeApp:
    def __init__(self, root):
        self.root = root
        root.title("Tic-Tac-Toe AI")
        root.configure(bg=BG, padx=20, pady=16)
        root.resizable(False, False)

        self.scores = {HUMAN: 0, AI: 0, DRAW: 0}
        self.difficulty = tk.StringVar(value="Hard")
        self.first_player = tk.StringVar(value="You")
        self.game_id = 0

        tk.Label(root, text="Tic-Tac-Toe AI", font=("Segoe UI", 20, "bold"),
                 bg=BG, fg=TEXT).pack()
        tk.Label(root, text="You are X  •  Computer is O",
                 font=("Segoe UI", 10), bg=BG, fg=MUTED).pack(pady=(0, 8))

        self.status = tk.Label(root, font=("Segoe UI", 13, "bold"), bg=BG, fg=ACCENT)
        self.status.pack(pady=(0, 10))

        # 3x3 board
        grid = tk.Frame(root, bg=BG)
        grid.pack()
        self.cells = []
        for i in range(9):
            btn = tk.Button(grid, text="", width=3, height=1,
                            font=("Segoe UI", 34, "bold"), bg=CELL, fg=TEXT,
                            activebackground=PANEL, relief="flat", bd=0,
                            cursor="hand2", command=lambda i=i: self.human_move(i))
            btn.grid(row=i // 3, column=i % 3, padx=4, pady=4)
            self.cells.append(btn)

        # Scoreboard
        self.score_label = tk.Label(root, font=("Segoe UI", 11), bg=BG, fg=TEXT)
        self.score_label.pack(pady=(12, 8))

        # Options
        options = tk.Frame(root, bg=PANEL, padx=12, pady=8)
        options.pack(fill="x")
        self._radio_row(options, "AI level:", self.difficulty, ["Easy", "Medium", "Hard"], 0)
        self._radio_row(options, "First move:", self.first_player, ["You", "AI"], 1)

        tk.Button(root, text="New Game", font=("Segoe UI", 11, "bold"),
                  bg=ACCENT, fg="#111", activebackground="#a8d61f",
                  relief="flat", padx=16, pady=6, cursor="hand2",
                  command=self.new_game).pack(pady=(12, 0))

        self.new_game()

    def _radio_row(self, parent, label, var, values, row):
        tk.Label(parent, text=label, font=("Segoe UI", 10, "bold"),
                 bg=PANEL, fg=MUTED).grid(row=row, column=0, sticky="w", padx=(0, 8))
        for col, value in enumerate(values, start=1):
            tk.Radiobutton(parent, text=value, value=value, variable=var,
                           command=self.new_game, font=("Segoe UI", 10),
                           bg=PANEL, fg=TEXT, selectcolor=CELL,
                           activebackground=PANEL, activeforeground=TEXT
                           ).grid(row=row, column=col, sticky="w", padx=4)

    # ---- game flow -------------------------------------------------------
    def new_game(self):
        self.game_id += 1                 # cancels any pending AI move
        self.board = [EMPTY] * 9
        self.game_over = False
        self.ai_thinking = False
        for btn in self.cells:
            btn.config(text="", bg=CELL)
        self.update_scoreboard()
        if self.first_player.get() == "AI":
            self.start_ai_turn()
        else:
            self.set_status("Your turn (X)", ACCENT)

    def human_move(self, index):
        if self.game_over or self.ai_thinking or self.board[index] != EMPTY:
            return
        self.place(index, HUMAN)
        if not self.check_game_end():
            self.start_ai_turn()

    def start_ai_turn(self):
        self.ai_thinking = True
        self.set_status("AI is thinking...", MUTED)
        game = self.game_id
        self.root.after(450, lambda: self.ai_move(game))

    def ai_move(self, game):
        if game != self.game_id:          # a new game was started meanwhile
            return
        move = STRATEGIES[self.difficulty.get()](self.board)
        self.place(move, AI)
        self.ai_thinking = False
        if not self.check_game_end():
            self.set_status("Your turn (X)", ACCENT)

    def place(self, index, player):
        self.board[index] = player
        self.cells[index].config(text=player, fg=X_COLOR if player == HUMAN else O_COLOR)

    def check_game_end(self):
        result, line = check_winner(self.board)
        if result is None:
            return False
        self.game_over = True
        self.scores[result] += 1
        if line:
            for i in line:
                self.cells[i].config(bg=CELL_WIN)
        if result == HUMAN:
            self.set_status("You win! \U0001F389", X_COLOR)
        elif result == AI:
            self.set_status("AI wins! Better luck next time.", O_COLOR)
        else:
            self.set_status("It's a draw!", TEXT)
        self.update_scoreboard()
        return True

    def set_status(self, text, color):
        self.status.config(text=text, fg=color)

    def update_scoreboard(self):
        self.score_label.config(
            text=f"You (X): {self.scores[HUMAN]}     "
                 f"AI (O): {self.scores[AI]}     "
                 f"Draws: {self.scores[DRAW]}")


def enable_sharp_display():
    """On Windows with display scaling, stop the window from looking blurry."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass                              # not Windows, or not supported


def main():
    enable_sharp_display()
    root = tk.Tk()
    TicTacToeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
