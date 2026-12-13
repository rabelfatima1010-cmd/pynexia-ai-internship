# Pynexia AI Internship Projects

**Intern:** Rabel Fatima, Artificial Intelligence Intern
**Program:** Pynexia Technology, Virtual Training & Internship Program
**Cohort:** Artificial Intelligence - Cohort 2 Dec 2026 (Batch ID: AI-02-12-2026)

- [Week 1: Classical AI Foundations, State-Space Search & Problem Solving](#week-1-classical-ai-foundations-state-space-search--problem-solving)
- [Week 2: Computer Vision, Facial Analysis & Real-Time Gesture AI](#week-2-computer-vision-facial-analysis--real-time-gesture-ai)

---

## Week 1: Classical AI Foundations, State-Space Search & Problem Solving

All Week 1 tasks are written in Python 3 and use only the standard library (Tkinter is included with Python on Windows).

| # | Task | File | Run |
|---|------|------|-----|
| 1 | Water Jug Problem | `Water Jug Problem (task1)/water_jug.py` | `python water_jug.py` |
| 2 | Simple Rule-Based Chatbot | `Simple Rule-Based Chatbot (task2)/chatbot.py` | `python chatbot.py` |
| 3 | Tic-Tac-Toe AI | `Tic-Tac-Toe AI (task3)/tic_tac_toe.py` | `python tic_tac_toe.py` |
| 4 | Maze Solver Using A* Search | `Maze Solver Using A Star Search (task4)/maze_solver.py` | `python maze_solver.py` |

### 1. Water Jug Problem
- Each state is `(a, b)`: the litres in Jug A and Jug B, starting at `(0, 0)`.
- Six moves: fill A, fill B, empty A, empty B, pour A into B, pour B into A.
- Solved with both **BFS** (always finds the fewest moves) and **DFS**, with a visited set so no state is repeated.
- Prints the full sequence of states and moves. Before searching, it checks that the target can be reached (it must fit in the larger jug and be a multiple of the GCD of the two capacities).
- Sample run: `sample_output.txt` (4L and 3L jugs, target 2L: BFS needs 4 moves, DFS takes 6).

### 2. Simple Rule-Based Chatbot (PyBot)
- **Text cleaning:** lowercase, expand contractions ("what's" becomes "what is"), remove punctuation.
- **Matching:** regex patterns checked in priority order, then keyword scoring, then a fallback reply that suggests `help`.
- **If-then rules:** 18 intents mapped to replies or handler functions (name memory, time and date, maths, jokes, facts, and more).
- **Conversation flow:** remembers the user's name and its last reply, so "another one" works.
- Sample run: `sample_conversation.txt`.

### 3. Tic-Tac-Toe AI
- Tkinter GUI: you are X, the computer is O. The status line shows win, loss or draw as it happens, the winning line is highlighted, and a scoreboard keeps totals.
- Three AI levels: **Easy** (random moves), **Medium** (rules: win, block, centre, corner, side) and **Hard** (**Minimax with alpha-beta pruning**).
- Tested against every possible sequence of human moves: Hard never lost in 3,422 games.
- Screenshot: `screenshot.png`.

### 4. Maze Solver Using A* Search
- 21 x 31 grid with start, goal and walls. Generate a random maze or random obstacles, or draw your own with the mouse.
- **A\*** with a choice of **Manhattan** or **Euclidean** heuristic, using a priority queue ordered by f = g + h.
- Animates the cells A* explores, then draws the shortest path, with path length, cells explored and time.
- **Unreachable goal:** reports that no path exists and shades every cell A* could reach.
- Tested on 600 random grids: path lengths always matched the BFS optimum, and every unreachable case was detected. Manhattan explored about 30% fewer cells than Euclidean.
- Screenshots: `screenshot_path_found.png` and `screenshot_no_path.png`.

---

## Week 2: Computer Vision, Facial Analysis & Real-Time Gesture AI

Week 2 tasks need OpenCV 4.x: `pip install -r requirements.txt` inside each task folder.

| # | Task | File | Run |
|---|------|------|-----|
| 1 | Face Detection & Recognition | `Face Detection & Recognition (week2 task1)/face_app.py` | `python face_app.py` |

### 1. Face Detection & Recognition
- **Detection**, from images or a live webcam, with two methods chosen by `--detector`:
  - `dnn` (default): **YuNet**, OpenCV's deep-learning face detector, which also returns 5 facial landmarks.
  - `haar`: the classic **Haar Cascade** frontal-face detector.
- **Recognition with feature embeddings:** each face is aligned using its landmarks, cropped to 112 x 112 and turned into a 128-number embedding by **SFace**. It is then compared by **cosine similarity** with embeddings of stored photos in `known_faces/<Name>/`. A similarity of 0.363 or more (OpenCV's recommended threshold) counts as a match; anything lower is labelled **Unknown**.
- **Real-time display:** bounding boxes (green = known, red = unknown), identity labels with similarity %, facial landmarks, face count and FPS.
- **Adding people:** drop photos into `known_faces/<Name>/`, or capture them from the webcam with `python face_app.py --register <Name>`. Press `r` in the live view to reload.
- Other options: `--image photo.jpg` annotates a photo and saves `photo_result.jpg`; in the live view, `s` saves a snapshot.
- The two ONNX models (YuNet 0.2 MB, SFace 37 MB) download automatically from the OpenCV Model Zoo on first run, so they are not stored in the repository. Personal face photos are not uploaded either.
- Tested on a public-domain portrait: recognised with **92-97% similarity** by both detectors, including after resizing, darkening and an 8 degree rotation. Labelled **Unknown** when the person was not registered.
- Screenshot: `screenshot_result.jpg`.
