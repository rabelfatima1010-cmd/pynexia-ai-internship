"""
Maze Solver Using A* Search (Python + Tkinter GUI)

Maze representation:
    grid[r][c] = 0 (open cell) or 1 (wall / obstacle)
    start, goal = (row, col) positions
    Moves: up, down, left, right (cost 1 each)

A* search:
    f(n) = g(n) + h(n)
      g(n) = steps taken from the start to n
      h(n) = estimated steps from n to the goal (heuristic)
    The open list is a priority queue ordered by f. Both heuristics below
    never overestimate the true distance, so A* always returns the
    shortest path.
      Manhattan: |dr| + |dc|        (exact on an open 4-direction grid)
      Euclidean: sqrt(dr^2 + dc^2)  (also admissible, but less informed,
                                     so A* usually explores more cells)

Blocked / unreachable goals:
    If the open list empties before reaching the goal, no path exists.
    The app reports this and shades every cell A* could reach.

Run:  python maze_solver.py
Controls:
    Left-click / drag   draw with the selected tool (Wall, Erase, Start, Goal)
    Right-click / drag  erase walls
"""

import heapq
import math
import random
import time
import tkinter as tk

ROWS, COLS, CELL = 21, 31, 24
OPEN, WALL = 0, 1


# --------------------------------------------------------------------------
# Heuristics
# --------------------------------------------------------------------------
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


HEURISTICS = {"Manhattan": manhattan, "Euclidean": euclidean}


# --------------------------------------------------------------------------
# A* search
# --------------------------------------------------------------------------
def neighbors(grid, cell):
    r, c = cell
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and grid[nr][nc] == OPEN:
            yield (nr, nc)


def a_star(grid, start, goal, heuristic=manhattan):
    """Return (path, explored).

    path     - list of cells from start to goal, or None if unreachable
    explored - cells in the order A* expanded them (for visualisation)
    """
    if grid[start[0]][start[1]] == WALL or grid[goal[0]][goal[1]] == WALL:
        return None, []

    counter = 0                                   # tie-breaker for the heap
    h0 = heuristic(start, goal)
    open_heap = [(h0, h0, counter, start)]        # (f, h, order, cell)
    g_cost = {start: 0}
    parent = {start: None}
    closed = set()
    explored = []

    while open_heap:
        _, _, _, current = heapq.heappop(open_heap)
        if current in closed:                     # stale duplicate entry
            continue
        closed.add(current)
        explored.append(current)

        if current == goal:                       # rebuild the path
            path = []
            while current is not None:
                path.append(current)
                current = parent[current]
            return path[::-1], explored

        for nxt in neighbors(grid, current):
            new_g = g_cost[current] + 1
            if new_g < g_cost.get(nxt, math.inf):
                g_cost[nxt] = new_g
                parent[nxt] = current
                h = heuristic(nxt, goal)
                counter += 1
                heapq.heappush(open_heap, (new_g + h, h, counter, nxt))

    return None, explored                         # goal unreachable


# --------------------------------------------------------------------------
# Maze generators
# --------------------------------------------------------------------------
def generate_maze(rows, cols, loop_chance=0.08):
    """Recursive-backtracker maze, with a few extra openings so there is
    more than one route and the 'shortest' path actually matters."""
    grid = [[WALL] * cols for _ in range(rows)]
    stack = [(1, 1)]
    grid[1][1] = OPEN
    while stack:
        r, c = stack[-1]
        options = [(r + dr, c + dc, r + dr // 2, c + dc // 2)
                   for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2))
                   if 0 < r + dr < rows - 1 and 0 < c + dc < cols - 1
                   and grid[r + dr][c + dc] == WALL]
        if not options:
            stack.pop()
            continue
        nr, nc, wr, wc = random.choice(options)
        grid[wr][wc] = grid[nr][nc] = OPEN
        stack.append((nr, nc))

    for r in range(1, rows - 1):                  # knock down a few walls
        for c in range(1, cols - 1):
            if grid[r][c] == WALL and random.random() < loop_chance:
                grid[r][c] = OPEN
    return grid


def random_obstacles(rows, cols, density=0.32):
    """Scattered walls. May or may not leave a path to the goal."""
    return [[WALL if random.random() < density else OPEN for _ in range(cols)]
            for _ in range(rows)]


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
BG = "#16181d"
PANEL = "#22252c"
TEXT = "#e8e8e8"
MUTED = "#9aa0aa"
ACCENT = "#c6f432"
COLORS = {
    "open": "#2b2f38",
    "wall": "#7b8394",
    "start": "#4caf50",
    "goal": "#ef5350",
    "explored": "#28506b",
    "dead": "#5a2e33",      # explored cells when the goal is unreachable
    "path": "#c6f432",
}


class MazeApp:
    def __init__(self, root):
        self.root = root
        root.title("Maze Solver - A* Search")
        root.configure(bg=BG, padx=16, pady=12)
        root.resizable(False, False)

        self.grid = [[OPEN] * COLS for _ in range(ROWS)]
        self.start, self.goal = (1, 1), (ROWS - 2, COLS - 2)
        self.heuristic = tk.StringVar(value="Manhattan")
        self.tool = tk.StringVar(value="Wall")
        self.animate = tk.BooleanVar(value=True)
        self.run_id = 0

        tk.Label(root, text="Maze Solver Using A* Search", font=("Segoe UI", 17, "bold"),
                 bg=BG, fg=TEXT).pack()
        tk.Label(root, text="Left-click/drag to draw with the selected tool  •  "
                            "Right-click/drag to erase walls",
                 font=("Segoe UI", 9), bg=BG, fg=MUTED).pack(pady=(0, 8))

        self.canvas = tk.Canvas(root, width=COLS * CELL, height=ROWS * CELL,
                                bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.rects = [[self.canvas.create_rectangle(
            c * CELL, r * CELL, (c + 1) * CELL, (r + 1) * CELL, outline=BG, width=1)
            for c in range(COLS)] for r in range(ROWS)]
        self.canvas.bind("<Button-1>", self.on_draw)
        self.canvas.bind("<B1-Motion>", self.on_draw)
        self.canvas.bind("<Button-3>", self.on_erase)
        self.canvas.bind("<B3-Motion>", self.on_erase)

        # Options row
        opts = tk.Frame(root, bg=PANEL, padx=10, pady=6)
        opts.pack(fill="x", pady=(10, 6))
        self._radios(opts, "Heuristic:", self.heuristic, ["Manhattan", "Euclidean"])
        tk.Frame(opts, bg=PANEL, width=24).pack(side="left")
        self._radios(opts, "Tool:", self.tool, ["Wall", "Erase", "Start", "Goal"])
        tk.Checkbutton(opts, text="Animate", variable=self.animate, bg=PANEL, fg=TEXT,
                       selectcolor=COLORS["open"], activebackground=PANEL,
                       activeforeground=TEXT, font=("Segoe UI", 10)).pack(side="right")

        # Buttons row
        btns = tk.Frame(root, bg=BG)
        btns.pack()
        self._button(btns, "Find Path", self.solve, primary=True)
        self._button(btns, "New Maze", self.new_maze)
        self._button(btns, "Random Obstacles", self.new_obstacles)
        self._button(btns, "Clear Path", self.clear_path)
        self._button(btns, "Clear All", self.clear_all)

        self.status = tk.Label(root, font=("Segoe UI", 11, "bold"), bg=BG, fg=ACCENT,
                               wraplength=COLS * CELL)
        self.status.pack(pady=(10, 0))
        self._legend(root)

        self.new_maze()

    # ---- widget helpers --------------------------------------------------
    def _radios(self, parent, label, var, values):
        tk.Label(parent, text=label, font=("Segoe UI", 10, "bold"),
                 bg=PANEL, fg=MUTED).pack(side="left", padx=(0, 4))
        for v in values:
            tk.Radiobutton(parent, text=v, value=v, variable=var, font=("Segoe UI", 10),
                           bg=PANEL, fg=TEXT, selectcolor=COLORS["open"],
                           activebackground=PANEL, activeforeground=TEXT
                           ).pack(side="left")

    def _button(self, parent, text, command, primary=False):
        tk.Button(parent, text=text, command=command, font=("Segoe UI", 10, "bold"),
                  bg=ACCENT if primary else PANEL, fg="#111" if primary else TEXT,
                  activebackground="#a8d61f" if primary else COLORS["open"],
                  activeforeground="#111" if primary else TEXT,
                  relief="flat", padx=12, pady=5, cursor="hand2"
                  ).pack(side="left", padx=4)

    def _legend(self, root):
        row = tk.Frame(root, bg=BG)
        row.pack(pady=(6, 0))
        for name, key in [("Start", "start"), ("Goal", "goal"), ("Wall", "wall"),
                          ("Explored", "explored"), ("Shortest path", "path"),
                          ("Reachable (no path)", "dead")]:
            tk.Label(row, bg=COLORS[key], width=2).pack(side="left", padx=(8, 3))
            tk.Label(row, text=name, bg=BG, fg=MUTED,
                     font=("Segoe UI", 9)).pack(side="left")

    # ---- drawing ---------------------------------------------------------
    def base_color(self, cell):
        if cell == self.start:
            return COLORS["start"]
        if cell == self.goal:
            return COLORS["goal"]
        return COLORS["wall"] if self.grid[cell[0]][cell[1]] == WALL else COLORS["open"]

    def paint(self, cell, color=None):
        self.canvas.itemconfig(self.rects[cell[0]][cell[1]],
                               fill=color or self.base_color(cell))

    def redraw_all(self):
        for r in range(ROWS):
            for c in range(COLS):
                self.paint((r, c))

    def event_cell(self, event):
        r, c = event.y // CELL, event.x // CELL
        return (r, c) if 0 <= r < ROWS and 0 <= c < COLS else None

    def on_draw(self, event):
        cell = self.event_cell(event)
        if cell:
            self.edit(cell, self.tool.get())

    def on_erase(self, event):
        cell = self.event_cell(event)
        if cell:
            self.edit(cell, "Erase")

    def edit(self, cell, tool):
        self.clear_path()
        r, c = cell
        if tool in ("Start", "Goal"):
            if cell in (self.start, self.goal):
                return
            old = self.start if tool == "Start" else self.goal
            self.grid[r][c] = OPEN
            if tool == "Start":
                self.start = cell
            else:
                self.goal = cell
            self.paint(old)
        elif cell in (self.start, self.goal):
            return                                # never wall over start/goal
        else:
            self.grid[r][c] = WALL if tool == "Wall" else OPEN
        self.paint(cell)

    # ---- actions ---------------------------------------------------------
    def set_status(self, text, color=ACCENT):
        self.status.config(text=text, fg=color)

    def load(self, grid):
        self.grid = grid
        self.start, self.goal = (1, 1), (ROWS - 2, COLS - 2)
        for r, c in (self.start, self.goal):
            self.grid[r][c] = OPEN
        self.clear_path()

    def new_maze(self):
        self.load(generate_maze(ROWS, COLS))

    def new_obstacles(self):
        self.load(random_obstacles(ROWS, COLS))

    def clear_all(self):
        self.load([[OPEN] * COLS for _ in range(ROWS)])

    def clear_path(self):
        self.run_id += 1                          # stop any running animation
        self.redraw_all()
        self.set_status("Press 'Find Path' to run A*.", MUTED)

    def solve(self):
        self.clear_path()
        name = self.heuristic.get()
        t0 = time.perf_counter()
        path, explored = a_star(self.grid, self.start, self.goal, HEURISTICS[name])
        ms = (time.perf_counter() - t0) * 1000

        if path:
            msg = (f"Shortest path found: {len(path) - 1} steps  •  "
                   f"{len(explored)} cells explored  •  {name}  •  {ms:.1f} ms")
            result = (msg, ACCENT)
            shade = COLORS["explored"]
        else:
            msg = (f"No path: the goal is blocked off from the start. "
                   f"A* explored all {len(explored)} reachable cells (shaded red).")
            result = (msg, COLORS["goal"])
            shade = COLORS["dead"]

        cells = [c for c in explored if c not in (self.start, self.goal)]
        route = [c for c in (path or []) if c not in (self.start, self.goal)]

        if not self.animate.get():
            for c in cells:
                self.paint(c, shade)
            for c in route:
                self.paint(c, COLORS["path"])
            self.set_status(*result)
            return

        self.set_status("Searching...", MUTED)
        run = self.run_id
        batch = max(1, len(cells) // 120)         # finish in about 2 seconds

        def show_explored(i=0):
            if run != self.run_id:
                return
            for c in cells[i:i + batch]:
                self.paint(c, shade)
            if i + batch < len(cells):
                self.root.after(15, show_explored, i + batch)
            else:
                show_path()

        def show_path(i=0):
            if run != self.run_id:
                return
            if i < len(route):
                self.paint(route[i], COLORS["path"])
                self.root.after(12, show_path, i + 1)
            else:
                self.set_status(*result)

        show_explored()


def enable_sharp_display():
    """On Windows with display scaling, stop the window from looking blurry."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def main():
    enable_sharp_display()
    root = tk.Tk()
    MazeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
