# Week 1: Classical AI Foundations, State-Space Search & Problem Solving

**Intern:** Rabel Fatima, Artificial Intelligence Intern
**Program:** Pynexia Technology, Virtual Training & Internship Program
**Cohort:** Artificial Intelligence - Cohort 2 Dec 2026 (Batch ID: AI-02-12-2026)

All tasks are written in Python 3 and use only the standard library (Tkinter is included with Python on Windows).

| # | Task | File | Run |
|---|------|------|-----|
| 1 | Water Jug Problem | `Water Jug Problem (task1)/water_jug.py` | `python water_jug.py` |
| 2 | Simple Rule-Based Chatbot | `Simple Rule-Based Chatbot (task2)/chatbot.py` | `python chatbot.py` |
| 3 | Tic-Tac-Toe AI | `Tic-Tac-Toe AI (task3)/tic_tac_toe.py` | `python tic_tac_toe.py` |
| 4 | Maze Solver Using A* Search | `Maze Solver Using A Star Search (task4)/maze_solver.py` | `python maze_solver.py` |

## 1. Water Jug Problem
- Each state is `(a, b)`: the litres in Jug A and Jug B, starting at `(0, 0)`.
- Six moves: fill A, fill B, empty A, empty B, pour A into B, pour B into A.
- Solved with both **BFS** (always finds the fewest moves) and **DFS**, with a visited set so no state is repeated.
- Prints the full sequence of states and moves. Before searching, it checks that the target can be reached (it must fit in the larger jug and be a multiple of the GCD of the two capacities).
- Sample run: `sample_output.txt` (4L and 3L jugs, target 2L: BFS needs 4 moves, DFS takes 6).

## 2. Simple Rule-Based Chatbot (PyBot)
- **Text cleaning:** lowercase, expand contractions ("what's" becomes "what is"), remove punctuation.
- **Matching:** regex patterns checked in priority order, then keyword scoring, then a fallback reply that suggests `help`.
- **If-then rules:** 18 intents mapped to replies or handler functions (name memory, time and date, maths, jokes, facts, and more).
- **Conversation flow:** remembers the user's name and its last reply, so "another one" works.
- Sample run: `sample_conversation.txt`.

## 3. Tic-Tac-Toe AI
- Tkinter GUI: you are X, the computer is O. The status line shows win, loss or draw as it happens, the winning line is highlighted, and a scoreboard keeps totals.
- Three AI levels: **Easy** (random moves), **Medium** (rules: win, block, centre, corner, side) and **Hard** (**Minimax with alpha-beta pruning**).
- Tested against every possible sequence of human moves: Hard never lost in 3,422 games.
- Screenshot: `screenshot.png`.

## 4. Maze Solver Using A* Search
- 21 x 31 grid with start, goal and walls. Generate a random maze or random obstacles, or draw your own with the mouse.
- **A\*** with a choice of **Manhattan** or **Euclidean** heuristic, using a priority queue ordered by f = g + h.
- Animates the cells A* explores, then draws the shortest path, with path length, cells explored and time.
- **Unreachable goal:** reports that no path exists and shades every cell A* could reach.
- Tested on 600 random grids: path lengths always matched the BFS optimum, and every unreachable case was detected. Manhattan explored about 30% fewer cells than Euclidean.
- Screenshots: `screenshot_path_found.png` and `screenshot_no_path.png`.
