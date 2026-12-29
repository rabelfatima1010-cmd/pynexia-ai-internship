# Pynexia AI Internship Projects

**Intern:** Rabel Fatima, Artificial Intelligence Intern
**Program:** Pynexia Technology, Virtual Training & Internship Program
**Cohort:** Artificial Intelligence - Cohort 2 Dec 2026 (Batch ID: AI-02-12-2026)

- [Week 1: Classical AI Foundations, State-Space Search & Problem Solving](#week-1-classical-ai-foundations-state-space-search--problem-solving)
- [Week 2: Computer Vision, Facial Analysis & Real-Time Gesture AI](#week-2-computer-vision-facial-analysis--real-time-gesture-ai)
- [Week 3: Machine Learning, Deep Learning & Predictive Systems](#week-3-machine-learning-deep-learning--predictive-systems)
- [Week 4: Intelligent Agents, Speech AI & Capstone Systems](#week-4-intelligent-agents-speech-ai--capstone-systems)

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
| 2 | Emotion Detection | `Emotion Detection (week2 task2)/emotion_app.py` | `python emotion_app.py` |
| 3 | Human Pose Estimation | `Human Pose Estimation (week2 task3)/pose_app.py` | `python pose_app.py` |
| 4 | AI Virtual Mouse | `AI Virtual Mouse (week2 task4)/virtual_mouse.py` | `python virtual_mouse.py` |

### 1. Face Detection & Recognition
- **Detection**, from images or a live webcam, with two methods chosen by `--detector`:
  - `dnn` (default): **YuNet**, OpenCV's deep-learning face detector, which also returns 5 facial landmarks.
  - `haar`: the classic **Haar Cascade** frontal-face detector.
- **Recognition with feature embeddings:** each face is aligned using its landmarks, cropped to 112 x 112 and turned into a 128-number embedding by **SFace**. It is then compared by **cosine similarity** with embeddings of stored photos in `known_faces/<Name>/`. A similarity of 0.363 or more (OpenCV's recommended threshold) counts as a match; anything lower is labelled **Unknown**.
- **Real-time display:** bounding boxes (green = known, red = unknown), identity labels with similarity %, facial landmarks, face count and FPS.
- **Adding people:** drop photos into `known_faces/<Name>/`, or capture them from the webcam with `python face_app.py --register <Name>`, which takes 5 photos automatically when one face is steady in view. Press `r` in the live view to reload.
- **Jupyter:** `run_face_app.ipynb` runs every step in a notebook: check OpenCV, test on a sample photo, register, then live recognition with either detector.
- Other options: `--image photo.jpg` annotates a photo and saves `photo_result.jpg`; in the live view, `s` saves a snapshot.
- The two ONNX models (YuNet 0.2 MB, SFace 37 MB) download automatically from the OpenCV Model Zoo on first run, so they are not stored in the repository. Personal face photos are not uploaded either.
- Tested on a public-domain portrait: recognised with **92-97% similarity** by both detectors, including after resizing, darkening and an 8 degree rotation. Labelled **Unknown** when the person was not registered. Also tested live: registered from the webcam and recognised in real time.
- Screenshot: `screenshot_result.jpg`.

### 2. Emotion Detection
- **Capture:** live webcam frames, or a photo with `--image photo.jpg`.
- **Preprocess:** faces are found with the YuNet DNN detector, cropped to a square, converted to grayscale, resized to **64 x 64** and evened out with **CLAHE** (adaptive histogram equalisation) so dim or side lighting matters less.
- **Classify:** a **CNN trained on FER+** (Microsoft's relabelled version of the **FER2013** dataset) gives probabilities for 8 emotions: Neutral, Happy, Surprised, Sad, Angry, Disgust, Fear and Contempt. Each face and its mirror image are classified and averaged for a steadier result.
- **Display:** the predicted emotion with its **confidence %** on each face in the live video, a bar chart of all 8 probabilities, and the 64 x 64 image the model actually sees. Predictions are smoothed over recent frames so labels don't flicker.
- **Sensitivity (1-5):** FER+ was trained mostly on strong, posed expressions, so mild real-life expressions tend to read as Neutral. Higher levels reduce the weight of Neutral; change it live with `+` / `-` (default 3). Press `e` to switch the enhancements off and compare.
- The models (FER+ 35 MB, YuNet 0.2 MB) download automatically on first run. `run_emotion_app.ipynb` runs everything from Jupyter.
- Tested: on a test photo, the prediction moved about a third less under bad lighting (dark, side-lit, low contrast, noisy) with the enhancements on, and a neutral face stayed Neutral at every sensitivity level. Live webcam test: expressions recognised, with mild expressions picked up more easily after the enhancements.
- Screenshot: `screenshot_result.jpg`.

### 3. Human Pose Estimation
- **Input:** live webcam, a photo (`--image`) or a video file (`--video`), using **MediaPipe Pose** (Pose Landmarker, 33 body landmarks per person, `--people N` for several people).
- **Joint coordinates:** pixel x, y for the shoulders, elbows, wrists, hips and knees, shown live in a side panel. `--csv joints.csv` saves all 33 landmarks (x, y, z, visibility) and the joint angles for every frame. Joints the model can't see are reported as *not visible* instead of being guessed.
- **Joint angles and tracking:** 8 angles (elbows, shoulders, hips, knees) are calculated every frame, smoothed between frames, drawn beside each joint and plotted on a live 5-second history graph.
- **Posture:** a rule-based label (Standing, Sitting / squatting, Bending forward, Lying down, Both arms raised, One arm raised, T-pose, Leaning, Upright), taken from the most common reading over the last few frames so it doesn't flicker.
- **Skeleton:** the connected skeleton is drawn over the video in real time, blue for the person's left side and orange for the right. `--save out.mp4` records the annotated video.
- The model (`pose_landmarker_full.task`, 9 MB) downloads automatically on first run. `run_pose_app.ipynb` runs it from Jupyter.
- Tested: joint-angle maths and every posture rule on generated skeletons, a 45-frame video (movement tracked, CSV and annotated video saved), and a 7-minute live webcam session at about 24 FPS in which shoulders were tracked in 99% of frames and all 8 joint angles were measured.
- Screenshot: `screenshot_result.jpg`.

### 4. AI Virtual Mouse
- **Hand tracking:** MediaPipe **Hand Landmarker** detects the **21 hand landmarks** in every webcam frame; OpenCV draws them and the hand skeleton live.
- **Gestures** (finger states and fingertip distances are measured relative to the hand's size, so they work near or far from the camera):

  | Gesture | Action |
  |---|---|
  | Index finger up | move the cursor |
  | Quick pinch, thumb + index tip | left click |
  | Hold the thumb + index pinch | drag |
  | Pinch thumb + middle fingertip | right click |
  | Pinch thumb + ring fingertip | double click |
  | Index + middle up (V), move hand up/down | scroll |
  | Fist | pause |

- **Cursor with PyAutoGUI:** the index fingertip is tracked in a "control area" box of the camera view, mapped to the whole screen, smoothed (small shakes are damped, big moves stay fast) and sent to **PyAutoGUI**, which moves, clicks, double-clicks and scrolls the real mouse. The cursor is frozen during a click pinch so clicks land where you pointed, and pinch detection uses on/off thresholds so one pinch gives exactly one click. If the thumb is near two fingertips, the closer one decides.
- **Safety:** starts paused. **F9** starts or pauses mouse control and **Esc** quits, from any window. PyAutoGUI's fail-safe is on (push the real mouse into a screen corner to stop), while the app's own moves stay 2 px away from the corners. The camera window stays on top, a held button is always released on exit or if the hand disappears, and `--dry-run` shows gestures without touching the real mouse.
- The model (`hand_landmarker.task`, 8 MB) downloads automatically on first run. `run_virtual_mouse.ipynb` runs it from Jupyter.
- Tested: automated gesture checks (move, smoothing, click, drag, right click, double click, closer-fingertip rule, scroll up/down, fist, lost hand, near and far hands, screen mapping), a real PyAutoGUI cursor check, and a live test controlling the real mouse by hand.

---

## Week 3: Machine Learning, Deep Learning & Predictive Systems

| # | Task | File | Run |
|---|------|------|-----|
| 1 | Recommendation System | `Recommendation System (week3 task1)/recommender.py` | `python recommender.py` |
| 2 | Image Captioning | `Image Captioning (week3 task2)/captioning.py` | `python captioning.py caption photo.jpg` |
| 3 | AI-Based Phishing Detection | `Phishing Detection (week3 task3)/phishing_detector.py` | `python phishing_detector.py check <url>` |
| 4 | AI PowerPoint Generator | `AI PowerPoint Generator (week3 task4)/ppt_generator.py` | `python ppt_generator.py "Your topic"` |

### 1. Recommendation System (movies)
- **Data:** MovieLens "latest-small" by GroupLens: 100,836 ratings and 3,683 tags from 610 users on 9,724 movies (98.3% of the user x movie matrix is empty). It downloads automatically; its licence doesn't allow re-sharing, so it isn't in this repository.
- **Analysis of user behaviour** (`python recommender.py analyze`, `analysis.png`): rating distribution, activity per user, most-watched genres, most-rated movies and most-used tags.
- **Four methods, written from scratch with NumPy:** popularity baseline; **user-based CF** (mean-centred cosine similarity, 30 nearest neighbours); **item-based CF** (adjusted-cosine similarity, with "because you liked..." explanations); **matrix factorization** (biased Funk-SVD trained with mini-batch SGD).
- **Personalised, ranked top-N lists** for any user (`recommend --user 42`), showing their taste profile, predicted ratings and reasons. Already-rated movies are never recommended, and only movies with 10+ ratings are suggested.
- **New users:** search movies by title (`search`), rate a few, and get item-based recommendations (`new-user`).
- **Evaluation** (`evaluate`, `evaluation.png`), with 20% of each user's ratings held out and settings tuned on a separate split:

  | Method | RMSE | Precision@10 | Recall@10 | NDCG@10 |
  |---|---|---|---|---|
  | Popularity (baseline) | 0.873 | 0.120 | 0.096 | 0.160 |
  | User-based CF | 0.904 | 0.140 | 0.125 | 0.192 |
  | **Item-based CF** | 0.857 | **0.157** | **0.127** | **0.211** |
  | Matrix factorization | **0.852** | 0.124 | 0.099 | 0.166 |

  Every personalised method beats the popularity baseline at ranking. Item-based CF gives the best top-10 lists (+31% precision) and matrix factorization predicts ratings most accurately.
- `recommendation_system.ipynb` walks through everything with outputs saved, so the results can be read on GitHub without running anything.

### 2. Image Captioning (ResNet-50 + LSTM)
- **Architecture ("Show and Tell" style, PyTorch):** a **ResNet-50** CNN pre-trained on ImageNet extracts a 2,048-number feature vector from each photo. An **LSTM decoder** is initialised from that vector, receives it at every step, and generates the caption **word by word** from `<start>` to `<end>`. Decoding uses **beam search** (k = 3) that blocks repeated words and phrases.
- **Data:** Flickr8k, 8,091 photos with 5 human captions each (6,000 train / 1,000 validation / 1,000 test). Vocabulary: 2,528 words appearing at least 5 times. The dataset is for research use and isn't included; `prepare` and `train` rebuild everything (about 40 minutes on a laptop CPU).
- **Training:** ResNet-50 features are computed once, then the decoder (6.7M parameters) is trained with Adam, dropout and gradient clipping, with early stopping on validation BLEU-4 (`training_curve.png`).
- **Display:** `python captioning.py caption photo.jpg` shows the photo with its generated caption and saves `photo_captioned.jpg`.
- **Results on the 1,000 unseen test photos** (BLEU, own implementation of corpus BLEU):

  | Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
  |---|---|---|---|---|
  | Greedy | 0.593 | 0.420 | 0.287 | 0.195 |
  | **Beam search (k = 3)** | **0.633** | **0.451** | **0.315** | **0.218** |

  Comparable to published "Show and Tell" style results on Flickr8k (BLEU-4 about 0.20-0.24). Example test captions: *"a dog is jumping into a pool"* (human: "a brown and white dog swimming towards some in the pool"), *"a girl in a pink shirt is jumping on a swing"* (human: "a girl in a pink top is swinging with her hair flying everywhere").
- **Limitation:** Flickr8k mostly shows people and dogs outdoors, so unfamiliar subjects get confused (for example, a cat described as a dog). Larger datasets (MS-COCO) and attention-based decoders would help.
- `image_captioning.ipynb` shows the model, training curve, BLEU evaluation and a captioned example.

### 3. AI-Based Phishing Detection (URLs)
- **Data:** [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) (UCI, CC BY 4.0): 235,795 URLs, 134,850 legitimate and 100,945 verified phishing. 425 duplicate URLs and ambiguous hostnames were removed, leaving 219,036 unique hostnames. It downloads automatically.
- **Dataset shortcut, found and avoided:** every legitimate URL in PhiUSIIL is a bare homepage starting with `https://www.` (100% vs 2.4% of phishing) and none has a path (0% vs 60%). The rule "doesn't start with https://www. = phishing" alone is **99.0% accurate**, so a model given whole URLs would learn this and fail on real links such as `https://github.com/user/repo`. The models therefore learn from the **hostname**, and train/test are split **by hostname**, so no website is in both.
- **Features** (`url_features`):
  - *Lexical:* length, digits and digit ratio, hyphens, Shannon entropy, vowel ratio, longest consonant run, longest label.
  - *Structural:* dots, subdomain depth and length, IP-address host, punycode. Also path length and depth, query parameters, `@`, `//` redirect, phishing words in the path, file downloads, HTTPS and port; these are reported as warning signs but not used for training because of the shortcut above.
  - *Domain:* top-level-domain risk (smoothed phishing rate learned from training data only), free website/app-hosting platforms, link shorteners, brand names outside the real registered domain, phishing words (login, verify, secure, wallet, ...).
- **Models:** logistic regression, random forest, gradient boosting, a character n-gram (2-5) TF-IDF text model, and an ensemble (boosting + text) with its decision threshold chosen on a validation split.
- **Results on 43,808 unseen hostnames:**

  | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
  |---|---|---|---|---|---|
  | Logistic regression | 0.856 | 0.911 | 0.692 | 0.787 | 0.886 |
  | Random forest | 0.870 | 0.937 | 0.708 | 0.807 | 0.896 |
  | Gradient boosting | 0.869 | 0.948 | 0.699 | 0.804 | 0.902 |
  | Char n-gram text model | 0.880 | 0.917 | 0.756 | 0.829 | 0.923 |
  | **Ensemble, threshold 0.39** | **0.880** | **0.905** | **0.769** | **0.832** | **0.925** |

  Realistic numbers rather than the 99% the shortcut gives. Missed phishing sites mostly have ordinary-looking names (for example `www.gzesa.net`) that no URL-only check can recognise; page content or reputation feeds would be needed.
- **Reputation layer:** the dataset has no legitimate URLs from big brands (google.com, paypal.com, microsoft.com, ...) but 782 phishing pages hosted on `docs.google.com`, so the model learned "brand name = suspicious". A short list of well-known official domains is trusted, except platforms where anyone can publish pages (Google Docs/Forms/Sites, OneDrive, SharePoint, ...), which the model still judges.
- **Check any URL:** `python phishing_detector.py check <url>` gives SAFE / PHISHING, a probability and the warning signs. In a sanity check of 18 real-world style URLs (10 safe, including sites not on the reputation list such as dawn.com and nust.edu.pk, and 8 phishing patterns such as `paypal-login-verify.web.app`, an IP-address login page, a fake Google Form and `www.paypal.com.login-secure-update.com`), all 18 were classified correctly.
- `phishing_detection.ipynb` walks through the data, the shortcut, the features, the evaluation and URL checks, with outputs saved.

### 4. AI PowerPoint Generator
- **Input:** any topic prompt, for example `python ppt_generator.py "Renewable energy" --slides 10 --theme forest`. Output: a complete, designed **.pptx** file made with **python-pptx**.
- **AI / NLP pipeline** (no API key needed):
  1. *Research:* the topic is matched to a Wikipedia article (search API, skipping disambiguation pages; e.g. "Allama Iqbal" -> *Muhammad Iqbal*, "Python" -> *Python (programming language)*) and downloaded with its section structure.
  2. *Sentences:* split with abbreviation handling; formulas, markup and fragments filtered out.
  3. *Ranking:* **TextRank**. Sentences become TF-IDF vectors, a cosine-similarity graph links them, and PageRank scores how central each is. Readability rules down-weight sentences that need context ("These are ...", "It was ...") or are too long.
  4. *Outline:* the most informative sections are chosen and kept in the article's order for a logical flow. Each slide gets non-repeating top sentences (**maximal marginal relevance**).
  5. *Bullets:* sentence compression removes asides, citations and filler words, and cuts long sentences at clause boundaries (never inside lists or before a main clause).
  6. *Key terms:* RAKE-style keyword extraction.
- **Slide hierarchy:** title (with the article's lead image) -> agenda -> introduction ("What is ...?" / "Who was ...?") -> one slide per section (optional section dividers) -> summary (key takeaways + key terms) -> sources. The full sentences behind each slide are in the **speaker notes**.
- **Design:** 16:9, four colour themes (ocean, forest, sunset, midnight), automatic font sizing so text always fits, slide numbers and footers.
- **Robustness:** retries with back-off when Wikipedia rate-limits (HTTP 429), and clear messages for unknown topics or no internet.
- **Licensing:** Wikipedia text is CC BY-SA 4.0, so the sources slide credits the article (and the lead image when used).
- **Tested** on renewable energy, artificial intelligence, Taj Mahal, photosynthesis, Muhammad Iqbal, Python and a nonsense topic. Every deck was opened in Microsoft PowerPoint and exported to images to check the layout.
- **Sample output:** `examples/Artificial_intelligence.pptx` (12 slides) and `examples/preview.png`. `ai_powerpoint_generator.ipynb` generates a deck from a notebook.

![Sample deck](AI%20PowerPoint%20Generator%20(week3%20task4)/examples/preview.png)

---

## Week 4: Intelligent Agents, Speech AI & Capstone Systems

| # | Task | File | Run |
|---|------|------|-----|
| 1 | Personal Voice Assistant | `Week 4/Personal Voice Assistant (week4 task1)/voice_assistant.py` | `python voice_assistant.py --engine whisper` |
| 2 | AI-Powered Applicant Tracking System | `Week 4/AI-Powered Applicant Tracking System (week4 task2)/app.py` | `streamlit run app.py` |
| 3 | AI-Based Auto PowerPoint Generator | `Week 4/AI-Based Auto PowerPoint Generator (week4 task3)/auto_ppt_agent.py` | `python auto_ppt_agent.py "Your topic"` |
| 4 | AI-Driven Resume Personality Analyzer | `Week 4/AI-Driven Resume Personality Analyzer (week4 task4)/app.py` | `streamlit run app.py` |

### 1. Personal Voice Assistant ("Nova")
- **Listen:** microphone input with **SpeechRecognition** (ambient-noise calibration, automatic end-of-speech detection).
- **Speech-to-text:** Google's speech API (default, online) or **Whisper** running offline (`--engine whisper`, faster-whisper `base.en`).
- **NLP:** text normalisation and removal of conversational fillers ("okay", "alright, now", "could you please"); an **intent classifier** using TF-IDF vectors (words, word pairs and character trigrams, which tolerate transcription errors) with cosine similarity against example phrases, plus keyword rules for clear-cut commands; **regex entity extraction** for city, topic, search query, YouTube query and timer duration ("one minute and 30 seconds").
- **Skills:** weather (Open-Meteo, no API key), Wikipedia summaries, time and date, web search (DuckDuckGo instant answers + browser), YouTube, opening apps from a safe list (Notepad, Calculator, Paint, File Explorer, Office...), opening websites, timers, calculator (+, -, x, /, powers, percentages, square roots), screenshots, battery status, jokes.
- **Speak:** every reply is spoken with **pyttsx3** (Windows SAPI5 voices).
- **Safety:** quitting only on an explicit goodbye; shutdown, restart and delete requests are politely refused; apps can only be opened from a fixed list.
- **Robustness:** recovers when Windows drops the microphone; a fresh pyttsx3 engine per reply (a reused engine on Windows only speaks its first reply); timer alerts are spoken from the main thread; `KMP_DUPLICATE_LIB_OK` avoids the OpenMP clash between Whisper and Anaconda's NumPy.
- **Tested:**
  - Intent accuracy 95% on 41 unseen phrasings on the first run (100% after fixing the two misses), plus regression cases from live use.
  - 11/11 entity extractions, 6/6 calculations, 8/8 filler-word phrasings.
  - End to end without a microphone (text-to-speech -> WAV -> speech-to-text -> intent): Whisper 8/8, Google 7/8.
  - Live microphone tests with a real speaker, including weather, time, jokes, help, YouTube and goodbye.
- **Other modes:** `--text` to type commands, `--once "weather in Karachi"`, `--home-city`, `--voice david`, `--list-mics`. `voice_assistant.ipynb` demonstrates the NLP and skills.

### 2. AI-Powered Applicant Tracking System
A recruiting dashboard (**Streamlit** + **SQLite**) to track, manage and filter applicants in one place. The demo data is fictional.
- **Centralised dashboard:** KPIs, pipeline by job, AI score distribution, deadline alerts and recommended next steps. The Applicants page has filters (job, status, minimum score, search by name, email or skill), a ranked table with CSV export and a full candidate profile; there are also Jobs and Add-applicant pages.
- **Lifecycle:** Applied -> Interview -> Selected / Rejected. Moves are validated (no jumping from Applied to Selected, interviews need a date, final decisions are locked), and every change is saved in a timestamped history with notes.
- **Resume parsing:** PDF (pypdf), Word (python-docx) or text. Extracts name, email, phone, skills (a dictionary of about 70 skills with synonyms such as *ML*, *sklearn* and *k8s*, avoiding false hits like "CV" for a resume), years of experience (stated, or summed from date ranges such as "2018 - present") and education.
- **AI similarity score (0-100)** of each resume against its job description: **50%** required-skill coverage (skills after "Nice to have" count as preferred and weigh 20% of that), **35%** TF-IDF cosine similarity of resume and job text (words and word pairs), **15%** experience fit. Each score shows the matched skills, missing required skills and missing nice-to-haves. Bands: strong >= 70, possible >= 50.
- **Recommendations:** the best candidates still waiting in Applied are suggested for interview for each job, and applicants who score clearly higher for a different open job are flagged (e.g. an ML researcher who applied as a Data Analyst).
- **Automated deadline tracking:** application deadlines (past or closing within 3 days), interviews today or within 2 days, decisions overdue more than 3 days after the interview, and applications waiting more than 7 days for review, shown as colour-coded alerts.
- **Tested:** 33 automated checks (parsing real PDF/Word/text files, phone and degree edge cases, skill synonyms, ranking the right candidate first for each job, lifecycle rules, recommendations, every alert type), Streamlit's AppTest for every page and a pipeline move through the UI, and the running app checked in a browser.
- `applicant_tracking.ipynb` demonstrates the engine; `screenshot_dashboard.png` shows the dashboard.

### 3. AI-Based Auto PowerPoint Generator
An **autonomous agent** that researches a topic and produces a complete, styled PowerPoint deck. It builds on the Week 3 generator's NLP core, adding multi-source research, content mining, self-review and new slide layouts. No API key is needed.
- **Agent loop:** each step is logged to a Markdown decision log saved next to the deck.
  1. **Plan:** match the topic to a Wikipedia article, skipping disambiguation pages, and set a slide budget.
  2. **Research:** gather related articles from *See also* and search results. Each is scored with TF-IDF cosine similarity; near-duplicates (> 0.75), off-topic pages (< 0.08) and very short pages are rejected.
  3. **Analyse:** split all sources into sentences. List items, citations and pronunciation brackets are removed first. Sentences are ranked with **TextRank** blended with relevance to the main article.
  4. **Organise:** build the deck from the most important sections, kept in article order.
  5. **Review:** self-check the draft and repair what fails.
  6. **Build:** render and export with **python-pptx**.
- **Comprehensive research:** for example, *Renewable energy* uses 4 sources (26,000 words) and *Marie Curie* uses 4. The agent rejected *Marie Curie (charity)* and *Women in chemistry* as off-topic.
- **Content mining:**
  - **Facts & figures:** percentages, money, quantities and units. A figure is kept only if it is still in the shortened caption. For "from 20% to 28%" the final value is used.
  - **Timeline:** sentences that open with a date, spread evenly over time.
- **Self-review and repair:**
  - Removes near-duplicate points across slides.
  - Drops fragments, i.e. bullets that end in "of/with/the", open with a dependent clause or rely on missing context ("the country").
  - Removes thin slides.
  - Checks the timeline order.
  - Skips the facts or timeline slide when the data is too thin.
  - When the deck is under budget, splits rich sections into sub-section slides. For example, *Marie Curie* gained *Life in Paris*, *New elements* and *Death*.
- **Custom slide layouts:** title with lead image, agenda, overview with image, one-sentence **statement**, **two-column** section (two sub-topics side by side), bullet section, **big-number stats**, **timeline**, **related-topic cards**, **numbered takeaways with key-term pills**, conclusion and multi-source credits.
- **Speaker notes:** the full source sentences behind each slide.
- **Styled themes:** ocean, forest, sunset, midnight, or any brand colour with `--accent RRGGBB` (the dark and soft tones are derived automatically). Font sizes adapt so text always fits.
- **Usage:** `python auto_ppt_agent.py "Taj Mahal" --accent C9A227 --sources 2`, `--slides 12-18`, `--theme`, `--no-images`, `-o file.pptx`.
- **Tested** on *Renewable energy*, *Marie Curie*, *Taj Mahal* (custom gold accent) and *Artificial intelligence* (17 slides). Every deck was opened in Microsoft PowerPoint and exported to images to check the layouts. Bugs found this way were fixed, including timeline labels running off the slide, captions overlapping in narrow columns, a broken first sentence from a pronunciation bracket, and a figure that didn't match its caption.
- **Robustness:** retries with back-off when Wikipedia rate-limits, including error responses sent with HTTP 200.
- **Licensing:** sources are credited under CC BY-SA 4.0.
- **Samples:** `examples/` holds `Renewable_energy.pptx` and `Marie_Curie.pptx`, their agent logs, and `preview.png`. `ai_auto_powerpoint_agent.ipynb` runs the agent step by step.

![Auto-generated deck](Week%204/AI-Based%20Auto%20PowerPoint%20Generator%20(week4%20task3)/examples/preview.png)

### 4. AI-Driven Resume Personality Analyzer
A **machine-learning** model that reads a resume (PDF, Word or text) and predicts the **Big-5 personality traits** (Openness, Conscientiousness, Extraversion, Agreeableness, Emotional Stability), with a **Streamlit** dashboard that turns the scores into hiring insights. The sample candidates are fictional.
- **Privacy first:** the name, e-mail, phone numbers, links and personal fields (gender, date of birth, religion ...) are removed before analysis. A test confirms that changing the name and e-mail does not change any score.
- **Linguistic features (31):**
  - **word-choice frequency** in 11 categories: novelty & learning, planning & detail, social & leadership, independent work, helping & teamwork, competitive, calm, stress, hedging, vague and achievement words
  - **action verbs:** the share of bullets opening with a strong verb (*led, built, reduced*) versus weak openers (*helped with, worked on*)
  - **achievements:** bullets with measurable results (%, money, counts)
  - **work experience:** number of roles, average tenure, short stints, gaps, total years
  - **style:** *I* vs *we* pronouns, vocabulary variety, bullet length, formatting consistency
  - **interests:** creative, social, volunteering or solitary
- **Model:** TF-IDF word and bigram frequencies combined with the scaled features, then **ridge regression** with a separately tuned regularisation strength per trait (scikit-learn `RidgeCV`).
- **Training data:** no public dataset pairs resumes with Big-5 scores, so `synthetic_resumes.py` writes 4,000 labelled resumes from hidden personality profiles. The traits are correlated as in Big-5 research, and the phrases are chosen with probabilities rather than one-to-one. Career fields are chosen independently of personality, so the model can't learn "engineers are X".
- **Results** on 1,000 new resumes: mean Pearson **r = 0.82** and **83%** high/low accuracy. That beats text-only (0.77), features-only (0.77) and a no-skill baseline (0.00). On **5 hand-written resumes** in a different style, read from real PDF, DOCX and TXT files, **13/13** expected traits came out on the right side of average (`examples/evaluation.md`).
- **Explainable:** each score lists what raised or lowered it (e.g. *more planning & detail words*, *fewer bullets with measurable results*) and quotes the resume lines behind it. Only drivers that agree with the input's own correlation with the trait are shown, which hides side effects between overlapping inputs.
- **Hiring insights for recruiters:**
  - **role alignment** for 8 roles (Software Engineer, Data Scientist, Sales, Project Manager, Customer Support, UX Designer, HR, Finance/Operations)
  - **team-culture alignment** for 5 cultures (innovative start-up, structured corporate, collaborative, research/deep-work, client-facing), plus an optional comparison with your current team's profile
  - strengths, watch-outs and interview questions tailored to each trait
  - a confidence level based on resume length
  - a downloadable report
- **Compare candidates:** an overlaid radar chart, a ranking by fit for the chosen role, and a CSV export.
- **Robustness:** handles PDFs whose bullet symbols are lost during extraction, bullets wrapped onto two lines, and resumes with no bullet markers. The same resume scores identically as PDF, DOCX or TXT. Extreme predictions are eased towards the ends of the scale instead of claiming 0 or 100.
- **Tested:** `python test_analyzer.py` runs 9 checks (anonymisation, career parsing, wrapped bullets, feature counts, expected traits, file-format consistency, name independence, insights, fit scoring), all passing. The dashboard was checked in a browser.
- **Usage:** `streamlit run app.py`, or from the command line `python personality_engine.py resume.pdf --role "Project Manager" --report out/`. `python train_model.py` retrains and re-evaluates the model (about a minute; the app also trains it automatically on first run).
- **Responsible use:** the scores estimate personality from writing, not from a validated psychometric test. Use them to guide a structured interview, never as the only basis for a hiring decision.

![Personality analyzer dashboard](Week%204/AI-Driven%20Resume%20Personality%20Analyzer%20(week4%20task4)/examples/screenshot_dashboard.png)

---

## Author

**Rabel Fatima** · AI Engineer (AI Agents, RAG & Automation)

[Portfolio](https://rabel-fatima.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/rabelfatima/) · [GitHub](https://github.com/rabelfatima1010-cmd)

## License

MIT, see [LICENSE](LICENSE).
