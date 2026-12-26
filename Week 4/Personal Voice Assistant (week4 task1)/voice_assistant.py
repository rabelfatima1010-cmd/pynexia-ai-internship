"""
Personal Voice Assistant ("Nova")

Pipeline for every command:
    1. Listen      microphone -> audio (SpeechRecognition, with ambient-noise
                   calibration and automatic end-of-speech detection)
    2. Transcribe  audio -> text, with Google's free speech API (default) or
                   Whisper running offline on this computer (--engine whisper)
    3. Understand  NLP: text is normalised, an intent classifier (TF-IDF
                   vectors + cosine similarity against example phrases, plus
                   keyword rules) picks what the user wants, and regex-based
                   entity extraction pulls out the city / topic / query / time
    4. Act         weather (Open-Meteo), Wikipedia, time and date, web search
                   (DuckDuckGo instant answers or the browser), YouTube,
                   opening safe apps and websites, timers, screenshots,
                   battery, calculator, jokes
    5. Respond     spoken reply with text-to-speech (pyttsx3, Windows voices)

Try saying:  "what's the time" / "weather in Lahore" / "who is Alan Turing"
             "search for python tutorials" / "play lo-fi music on youtube"
             "open notepad" / "set a timer for 2 minutes" / "what is 25 times 4"
             "take a screenshot" / "battery status" / "tell me a joke" / "help"
             "goodbye"

Usage:
    python voice_assistant.py                      voice mode (Google speech-to-text)
    python voice_assistant.py --engine whisper     voice mode, offline Whisper
    python voice_assistant.py --text               type commands instead of speaking
    python voice_assistant.py --once "weather in Karachi"
    python voice_assistant.py --home-city Lahore   default city for "what's the weather"
    python voice_assistant.py --list-mics
"""

import argparse
import datetime as dt
import json
import math
import os

# Whisper's engine (CTranslate2) and Anaconda's NumPy/MKL each bring a copy of
# Intel's OpenMP library (libiomp5md.dll); without this, Windows aborts with
# "OMP: Error #15" on the first transcription. Must be set before they load.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections import Counter
from pathlib import Path

import numpy as np

USER_AGENT = "PersonalVoiceAssistant/1.0 (educational internship project; python-urllib)"
NAME = "Nova"


# --------------------------------------------------------------------------
# Text normalisation
# --------------------------------------------------------------------------
CONTRACTIONS = {"what's": "what is", "who's": "who is", "where's": "where is", "it's": "it is",
                "how's": "how is", "i'm": "i am", "don't": "do not", "can't": "cannot",
                "won't": "will not", "let's": "let us", "that's": "that is", "you're": "you are",
                "whats": "what is", "whos": "who is"}
NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
                "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45,
                "fifty": 50, "sixty": 60, "a": 1, "an": 1, "half an": 0.5, "half a": 0.5}


def normalise(text):
    t = text.lower().strip().replace("’", "'")
    for k, v in CONTRACTIONS.items():
        t = re.sub(rf"\b{re.escape(k)}\b", v, t)
    t = re.sub(r"[^\w\s%+\-*/.:']", " ", t)
    return re.sub(r"\s+", " ", t).strip(" .")


def tokens(text):
    return re.findall(r"[a-z]+", text.lower())


# Natural speech is full of fillers ("Alright, now open calculator", "could you
# please tell me the time"). They are removed before intent detection.
LEADING_FILLERS = re.compile(
    r"^(?:(?:ok(?:ay)?|alright|all right|so|now|then|um+|uh+|well|hey|hi|hello|nova|hey nova|"
    r"please|just|and|can you|could you|would you|will you|i want you to|i would like you to|"
    r"i'd like you to|kindly)\b[\s,]*)+")
TRAILING_FILLERS = re.compile(r"(?:[\s,]+(?:please|for me|now|right now|nova|thanks|thank you))+$")


def strip_fillers(t):
    return TRAILING_FILLERS.sub("", LEADING_FILLERS.sub("", t)).strip()


# --------------------------------------------------------------------------
# NLP: intent classification (TF-IDF + cosine similarity, plus keyword rules)
# --------------------------------------------------------------------------
INTENT_EXAMPLES = {
    "greet": ["hello", "hi there", "hey nova", "good morning", "good evening", "assalam o alaikum",
              "salam", "hey assistant", "hello how are you"],
    "time": ["what time is it", "tell me the time", "current time", "what is the time now",
             "time please", "do you know the time"],
    "date": ["what is the date today", "what day is it", "today's date", "which day is today",
             "tell me the date", "what is today"],
    "weather": ["what is the weather", "weather in lahore", "how is the weather today",
                "is it going to rain", "temperature in karachi", "weather forecast",
                "how hot is it outside", "will it rain tomorrow", "how cold is it"],
    "wikipedia": ["who is alan turing", "what is machine learning", "tell me about the moon",
                  "search wikipedia for python", "who was allama iqbal", "wikipedia quantum computing",
                  "what do you know about black holes", "explain photosynthesis"],
    "web_search": ["search for python tutorials", "google best laptops", "look up flights to dubai",
                   "search the web for news", "find information on the internet about ai",
                   "search online for recipes"],
    "youtube": ["play music on youtube", "open youtube and play songs", "youtube cooking videos",
                "play lofi music", "watch python tutorial on youtube"],
    "open_app": ["open notepad", "launch calculator", "start paint", "open file explorer",
                 "open command prompt", "open task manager", "open settings", "start word",
                 "open excel", "open powerpoint"],
    "open_website": ["open google", "open gmail", "go to github", "open linkedin website",
                     "open stackoverflow", "visit wikipedia", "open example dot com"],
    "timer": ["set a timer for 5 minutes", "timer for 30 seconds", "remind me in 10 minutes",
              "start a 2 minute timer", "countdown 1 minute"],
    "calculate": ["what is 25 times 4", "calculate 12 plus 30", "what is 100 divided by 8",
                  "15 minus 7", "square root of 144", "what is 2 to the power of 10"],
    "joke": ["tell me a joke", "make me laugh", "say something funny", "another joke"],
    "battery": ["battery status", "how much battery is left", "battery percentage",
                "is my laptop charging"],
    "screenshot": ["take a screenshot", "capture the screen", "screenshot please",
                   "save a screenshot"],
    "help": ["help", "what can you do", "show commands", "how do i use you", "what are your features"],
    "identity": ["who are you", "what is your name", "who made you", "introduce yourself"],
    "thanks": ["thank you", "thanks a lot", "thanks nova", "great job", "well done"],
    "exit": ["goodbye", "bye", "exit", "quit", "stop listening", "see you later", "shut up"],
}

# strong keyword cues: (intent, regex). They resolve cases a bag-of-words model
# can confuse, e.g. "what is the weather" vs "what is machine learning".
RULES = [
    ("refuse", r"\b(shut ?down|turn off (the |my )?(computer|laptop|pc)|restart|reboot|log ?off|"
               r"sign out|delete|erase|format|uninstall|remove (all|my|the) (files?|folders?|apps?))\b"),
    ("presence", r"\b(are you (there|listening|awake|with me)|can you hear me|you listening|"
                 r"are you on|hello\?? are you)\b"),
    ("exit", r"\b(good ?bye|bye|exit|quit|stop listening|see you)\b"),
    ("screenshot", r"\bscreen ?shot|capture (the )?screen\b"),
    ("timer", r"\b(timer|countdown|remind me in|alarm in)\b"),
    ("battery", r"\b(battery|charging|charger)\b"),
    ("weather", r"\b(weather|temperature|forecast|rain|raining|snow|humid|hot outside|"
                r"cold outside|how hot|how cold|sunny)\b"),
    ("youtube", r"\b(youtube|play .+ (music|song|songs|video|videos)|play (some )?(music|songs))\b"),
    ("calculate", r"(\d+(\.\d+)?\s*(\+|-|\*|/|x|plus|minus|times|multiplied by|divided by|over|"
                  r"to the power of|percent of|% of)\s*\d)|\b(square root|sqrt|calculate)\b"),
    ("web_search", r"^(search|google|look up|find)\b|\bsearch (the web|online|for|internet)\b"),
    ("open_app", r"^(open|launch|start|run)\s+(the\s+)?(notepad|calculator|calc|paint|explorer|file explorer|"
                 r"files|command prompt|cmd|terminal|task manager|settings|word|excel|powerpoint|"
                 r"camera|clock|edge|browser|chrome|spotify|vs ?code|visual studio code)\b"),
    ("open_website", r"^(open|go to|visit|launch)\s+(\S+\s+)?(website|dot com|\.com|\.org|"
                     r"google|gmail|github|linkedin|stack ?overflow|wikipedia|facebook|"
                     r"instagram|whatsapp|twitter|x|chatgpt|maps|google maps|netflix|amazon|daraz)\b"),
    ("time", r"\bwhat time\b|\btime is it\b|\b(current|the) time\b"),
    ("date", r"\b(date|what day|which day|today's date)\b"),
    ("identity", r"\b(who are you|your name|who made you|introduce yourself|call you)\b"),
    ("joke", r"\b(jokes?|funny|make me laugh)\b"),
    ("help", r"^(help|what can you do|commands)\b"),
    ("thanks", r"\b(thank|thanks)\b"),
    ("wikipedia", r"^(who (is|was|are|were)|what (is|was|are) (a |an |the )?\w|tell me about|"
                  r"explain|wikipedia|define|what do you know about)\b"),
]


class IntentClassifier:
    """TF-IDF over example phrases; an utterance gets the intent of its most
    similar examples. Keyword rules take priority when they fire."""

    def __init__(self, examples=INTENT_EXAMPLES):
        self.labels, docs = [], []
        for intent, phrases in examples.items():
            for p in phrases:
                self.labels.append(intent)
                docs.append(self._features(normalise(p)))
        self.vocab = {f: i for i, f in enumerate(sorted({f for d in docs for f in d}))}
        df = Counter(f for d in docs for f in set(d))
        self.idf = np.array([math.log((1 + len(docs)) / (1 + df[f])) + 1 for f in self.vocab])
        self.X = np.vstack([self._vec(d) for d in docs])

    @staticmethod
    def _features(text):
        words = tokens(text)
        # words + word pairs + character trigrams (robust to speech-to-text spelling)
        feats = words + [" ".join(p) for p in zip(words, words[1:])]
        for w in words:
            padded = f"#{w}#"
            feats += [padded[i:i + 3] for i in range(len(padded) - 2)]
        return feats

    def _vec(self, feats):
        v = np.zeros(len(self.vocab))
        for f, c in Counter(feats).items():
            if f in self.vocab:
                v[self.vocab[f]] = (1 + math.log(c)) * self.idf[self.vocab[f]]
        n = np.linalg.norm(v)
        return v / n if n else v

    def predict(self, text):
        """Return (intent, confidence 0-1, method)."""
        t = normalise(text)
        for intent, pattern in RULES:
            if re.search(pattern, t):
                return intent, 1.0, "keyword rule"
        sims = self.X @ self._vec(self._features(t))
        best = {}
        for label, s in zip(self.labels, sims):
            if label in ("exit", "refuse"):
                continue           # quitting needs an explicit goodbye (keyword rule), never a guess
            best[label] = max(best.get(label, 0), s)
        intent = max(best, key=best.get)
        return (intent, float(best[intent]), "tf-idf similarity") if best[intent] >= 0.30 \
            else ("unknown", float(best[intent]), "tf-idf similarity")


# --------------------------------------------------------------------------
# NLP: entity extraction
# --------------------------------------------------------------------------
def extract_city(t):
    m = re.search(r"\b(?:in|at|for|of)\s+([a-z][a-z .'-]+?)(?:\s+(?:today|tomorrow|now|right now|"
                  r"this week|please))?$", t)
    if m and m.group(1) not in ("today", "tomorrow", "now", "the city", "here", "my city"):
        return m.group(1).strip().title()
    m = re.search(r"^([a-z][a-z ]+?)\s+(?:weather|temperature|forecast)\b", t)   # "karachi weather"
    if m:
        words = m.group(1).split()
        not_a_place = {"what", "is", "the", "how", "tell", "me", "about", "give", "show", "check",
                       "today", "s", "todays", "current", "whats", "your", "my", "a", "of", "and",
                       "can", "you", "please", "get", "i", "want", "know", "will", "it", "be"}
        if len(words) <= 3 and not set(words) & not_a_place:
            return m.group(1).strip().title()
    return None


def extract_topic(t):
    t = re.sub(r"\b(please|for me|on wikipedia|from wikipedia|in wikipedia)\b", "", t).strip()
    m = re.search(r"^(?:who (?:is|was|are|were)|what (?:is|was|are|were)|tell me about|explain|"
                  r"define|search wikipedia for|wikipedia|what do you know about)\s+(?:a |an |the )?(.+)$", t)
    return (m.group(1) if m else t).strip(" ?.")


def extract_query(t):
    m = re.search(r"^(?:search(?: the web| online| the internet)?(?: for)?|google|look up|find(?: information)?"
                  r"(?: on the internet)?(?: about| on)?)\s+(.+)$", t)
    return (m.group(1) if m else t).strip(" ?.")


def extract_youtube(t):
    t = re.sub(r"\b(on|in|from) youtube\b|\bopen youtube (and )?|\byoutube\b", " ", t)
    t = re.sub(r"^\s*(play|watch|search|show me|find)\s+", "", t.strip())
    return re.sub(r"\s+", " ", t).strip() or "trending"


def extract_duration(t):
    """'5 minutes', 'two minutes and 30 seconds', 'half an hour' -> seconds."""
    total = 0.0
    for num, unit in re.findall(r"(\d+(?:\.\d+)?|half an|half a|an|a|one|two|three|four|five|six|"
                                r"seven|eight|nine|ten|fifteen|twenty|thirty|forty|fifty|sixty)\s*"
                                r"(hours?|hrs?|minutes?|mins?|seconds?|secs?)", t):
        n = float(num) if num[0].isdigit() else NUMBER_WORDS.get(num, 0)
        total += n * (3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1)
    return total


# --------------------------------------------------------------------------
# Skills
# --------------------------------------------------------------------------
def http_json(url, attempts=3):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for k in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and k < attempts - 1:
                time.sleep(2 ** (k + 1))
                continue
            raise


WEATHER_CODES = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog",
                 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
                 61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain",
                 67: "heavy freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow",
                 77: "snow grains", 80: "light showers", 81: "showers", 82: "heavy showers",
                 85: "snow showers", 86: "heavy snow showers", 95: "a thunderstorm",
                 96: "a thunderstorm with hail", 99: "a severe thunderstorm with hail"}


def weather(city):
    g = http_json("https://geocoding-api.open-meteo.com/v1/search?count=1&name="
                  + urllib.parse.quote(city))
    if not g.get("results"):
        return f"Sorry, I couldn't find a place called {city}."
    p = g["results"][0]
    w = http_json(
        "https://api.open-meteo.com/v1/forecast?"
        f"latitude={p['latitude']}&longitude={p['longitude']}&timezone=auto&forecast_days=1"
        "&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max")
    c, d = w["current"], w["daily"]
    place = p["name"] + (f", {p['country']}" if p.get("country") else "")
    rain = d["precipitation_probability_max"][0]
    return (f"In {place} it's {round(c['temperature_2m'])} degrees Celsius with "
            f"{WEATHER_CODES.get(c['weather_code'], 'mixed conditions')}, feeling like "
            f"{round(c['apparent_temperature'])}. Today's high is {round(d['temperature_2m_max'][0])} "
            f"and the low is {round(d['temperature_2m_min'][0])}, with a {rain} percent chance of rain.")


def wikipedia(topic):
    s = http_json("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=1"
                  "&srsearch=" + urllib.parse.quote(topic))
    hits = s.get("query", {}).get("search", [])
    if not hits:
        return f"I couldn't find anything on Wikipedia about {topic}.", None
    title = hits[0]["title"]
    page = http_json("https://en.wikipedia.org/api/rest_v1/page/summary/"
                     + urllib.parse.quote(title.replace(" ", "_")))
    extract = page.get("extract", "")
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", extract)
    summary = " ".join(sentences[:2]) if sentences else extract
    summary = re.sub(r"\s*\([^()]*\)", "", summary)         # drop pronunciations, dates in brackets
    url = page.get("content_urls", {}).get("desktop", {}).get("page")
    return f"According to Wikipedia: {summary}", url


def web_search(query, open_browser=True):
    """Speak a DuckDuckGo instant answer if there is one; otherwise open the browser."""
    try:
        r = http_json("https://api.duckduckgo.com/?format=json&no_html=1&skip_disambig=1&q="
                      + urllib.parse.quote(query))
        answer = r.get("Answer") or r.get("AbstractText") or r.get("Definition")
    except Exception:
        answer = None
    url = "https://www.google.com/search?q=" + urllib.parse.quote(query)
    if open_browser:
        webbrowser.open(url)
    if answer:
        first = re.split(r"(?<=[.!?])\s+", str(answer))[0]
        return f"Here's what I found: {first} I've also opened the search results."
    return f"Here are the search results for {query}."


APPS = {  # spoken name -> Windows command (opening only; nothing destructive)
    "notepad": "notepad", "calculator": "calc", "calc": "calc", "paint": "mspaint",
    "file explorer": "explorer", "explorer": "explorer", "files": "explorer",
    "command prompt": "cmd", "cmd": "cmd", "terminal": "cmd", "task manager": "taskmgr",
    "settings": "ms-settings:", "word": "winword", "excel": "excel", "powerpoint": "powerpnt",
    "camera": "microsoft.windows.camera:", "clock": "ms-clock:", "edge": "msedge",
    "browser": "msedge", "chrome": "chrome", "spotify": "spotify", "vs code": "code",
    "vscode": "code", "visual studio code": "code",
}
SITES = {"google": "https://www.google.com", "gmail": "https://mail.google.com",
         "github": "https://github.com", "linkedin": "https://www.linkedin.com",
         "stackoverflow": "https://stackoverflow.com", "stack overflow": "https://stackoverflow.com",
         "wikipedia": "https://www.wikipedia.org", "facebook": "https://www.facebook.com",
         "instagram": "https://www.instagram.com", "whatsapp": "https://web.whatsapp.com",
         "twitter": "https://x.com", "x": "https://x.com", "chatgpt": "https://chatgpt.com",
         "maps": "https://maps.google.com", "google maps": "https://maps.google.com",
         "netflix": "https://www.netflix.com", "amazon": "https://www.amazon.com",
         "daraz": "https://www.daraz.pk", "youtube": "https://www.youtube.com"}


def open_app(t, dry_run=False):
    name = re.sub(r"^.*?\b(open|launch|start|run)\s+(the\s+)?", "", t).strip()
    for key in sorted(APPS, key=len, reverse=True):
        if name.startswith(key):
            if not dry_run:
                subprocess.Popen(f'start "" {APPS[key]}', shell=True)
            return f"Opening {key}."
    return f"Sorry, I can't open {name}. Say 'help' to hear what I can open."


def open_website(t, dry_run=False):
    name = re.sub(r"^(open|go to|visit|launch)\s*", "", t)
    name = re.sub(r"\s*(website|site)$", "", name).strip()
    if not name:
        return "Which website should I open? For example, say 'open github'."
    url = SITES.get(name)
    if not url:
        domain = name.replace(" dot ", ".").replace(" ", "")
        if re.match(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$", domain):
            url = "https://" + domain
    if not url:
        return f"Sorry, I don't know the website {name}."
    if not dry_run:
        webbrowser.open(url)
    return f"Opening {name}."


def calculate(t):
    expr = t
    for words, sym in (("multiplied by", "*"), ("divided by", "/"), ("to the power of", "**"),
                       ("times", "*"), ("plus", "+"), ("minus", "-"), ("over", "/"), (" x ", " * ")):
        expr = expr.replace(words, sym)
    m = re.search(r"(?:square root of|sqrt)\s*(\d+(?:\.\d+)?)", expr)
    if m:
        return f"The square root of {m.group(1)} is {format_number(math.sqrt(float(m.group(1))))}."
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:percent|%)\s*of\s*(\d+(?:\.\d+)?)", expr)
    if m:
        return f"{m.group(1)} percent of {m.group(2)} is {format_number(float(m.group(1)) * float(m.group(2)) / 100)}."
    m = re.search(r"[\d.\s+\-*/()^]*\d[\d.\s+\-*/()^]*", expr.replace("**", "^"))
    if not m:
        return "Sorry, I couldn't work out that calculation."
    clean = m.group(0).replace("^", "**").strip()
    if not re.fullmatch(r"[\d.\s+\-*/()]+", clean.replace("**", "*")):
        return "Sorry, I couldn't work out that calculation."
    try:
        value = eval(clean, {"__builtins__": {}}, {})          # digits and operators only
    except ZeroDivisionError:
        return "You can't divide by zero."
    except Exception:
        return "Sorry, I couldn't work out that calculation."
    spoken = clean.replace("**", " to the power of ").replace("*", " times ").replace("/", " divided by ")
    spoken = re.sub(r"\s+", " ", spoken).strip()
    return f"{spoken} is {format_number(value)}."


def format_number(x):
    return str(int(x)) if float(x).is_integer() else f"{x:.4g}"


JOKES = ["Why do programmers prefer dark mode? Because light attracts bugs.",
         "I told my computer I needed a break, and it said no problem, it would go to sleep.",
         "Why did the neural network go to therapy? It had too many layers of issues.",
         "There are only ten kinds of people: those who understand binary and those who don't.",
         "Why was the robot so tired? It had a hard drive."]


# --------------------------------------------------------------------------
# Speech: text-to-speech and speech-to-text
# --------------------------------------------------------------------------
class Speaker:
    """Text-to-speech with pyttsx3 (Windows SAPI5 voices).

    On Windows, a pyttsx3 engine that is reused only speaks its FIRST reply;
    later runAndWait() calls return in ~0.2 s without any sound. So every reply
    gets a fresh engine (measured: 3.3 s of speech for each of 4 replies,
    versus 3.4 s, 0.2 s, 0.2 s, 0.2 s when reusing one engine)."""

    def __init__(self, voice="zira", rate=175, mute=False, volume=1.0):
        self.mute, self.rate, self.volume, self.voice_id = mute, rate, volume, None
        if not mute:
            engine = self._engine()
            for v in engine.getProperty("voices"):
                if voice.lower() in v.name.lower():
                    self.voice_id = v.id
                    break
            self._release(engine)

    def _engine(self):
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)
        if self.voice_id:
            engine.setProperty("voice", self.voice_id)
        return engine

    @staticmethod
    def _release(engine):
        import gc
        engine.stop()
        del engine
        gc.collect()                    # lets pyttsx3.init() build a new engine next time

    def say(self, text):
        print(f"{NAME}: {text}", flush=True)
        if self.mute:
            return
        engine = self._engine()
        engine.say(re.sub(r"https?://\S+", "", text))
        engine.runAndWait()
        self._release(engine)

    def save_many(self, items):
        """Write several (text, wav_path) pairs to audio files (used for testing).
        Queued in one batch: pyttsx3 can freeze when save_to_file is run repeatedly."""
        engine = self._engine()
        for text, path in items:
            engine.save_to_file(text, str(path))
        engine.runAndWait()
        self._release(engine)


class Listener:
    def __init__(self, engine="google", mic_index=None, language="en-US", whisper_model="base.en"):
        import speech_recognition as sr
        self.sr = sr
        self.rec = sr.Recognizer()
        self.rec.dynamic_energy_threshold = True
        self.rec.pause_threshold = 0.8                     # seconds of silence = end of command
        self.engine, self.language, self.mic_index = engine, language, mic_index
        self.whisper = None
        if engine == "whisper":
            from faster_whisper import WhisperModel
            print(f"Loading Whisper model '{whisper_model}' (first time downloads ~145 MB)...")
            self.whisper = WhisperModel(whisper_model, device="cpu", compute_type="int8")

    def calibrate(self, seconds=1.0):
        with self.sr.Microphone(device_index=self.mic_index) as src:
            self.rec.adjust_for_ambient_noise(src, duration=seconds)

    def listen(self, timeout=6, phrase_limit=10):
        with self.sr.Microphone(device_index=self.mic_index) as src:
            print("[listening...]", flush=True)
            try:
                audio = self.rec.listen(src, timeout=timeout, phrase_time_limit=phrase_limit)
            except self.sr.WaitTimeoutError:
                return None
        return self.transcribe(audio)

    def transcribe(self, audio):
        """AudioData -> text ('' if nothing was understood)."""
        if self.whisper:
            raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
            samples = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
            segments, _ = self.whisper.transcribe(samples, language="en", beam_size=1,
                                                  vad_filter=True)
            return " ".join(s.text.strip() for s in segments).strip()
        try:
            return self.rec.recognize_google(audio, language=self.language)
        except self.sr.UnknownValueError:
            return ""
        except self.sr.RequestError as e:
            raise ConnectionError(f"Google speech service unavailable ({e}). "
                                  f"Try --engine whisper for offline recognition.")

    def transcribe_file(self, wav_path):
        with self.sr.AudioFile(str(wav_path)) as src:
            return self.transcribe(self.rec.record(src))


# --------------------------------------------------------------------------
# The assistant
# --------------------------------------------------------------------------
class Assistant:
    def __init__(self, speaker, home_city=None, dry_run=False):
        self.speaker = speaker
        self.nlp = IntentClassifier()
        self.home_city = home_city
        self.dry_run = dry_run                     # don't open apps / browser (for testing)
        self.last_intent = None
        # messages from background timers; spoken by the main loop, because the
        # speech engine must only be used from one thread
        import queue
        self.notices = queue.Queue()

    def speak_notices(self):
        while not self.notices.empty():
            self.speaker.say(self.notices.get())

    def handle(self, text):
        """Process one command. Returns (intent, reply, keep_running)."""
        full = normalise(text)
        t = strip_fillers(full)
        if not t:                                          # only fillers: "Please.", "Okay."
            if re.match(r"^(hey|hi|hello)\b", full):
                t = full                                   # a plain greeting
            else:
                return "filler", 1.0, "filler words only", "Yes? What can I do for you?", True
        intent, conf, method = self.nlp.predict(t)
        if intent == "unknown" and t.startswith(("another", "one more")) and self.last_intent:
            intent = self.last_intent                      # "another one" repeats the last skill
        try:
            reply = self.respond(intent, t)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            reply = "Sorry, I couldn't reach the internet for that. Please check your connection."
        except Exception as e:                             # never crash mid-conversation
            reply = f"Sorry, something went wrong: {e}"
        self.last_intent = intent
        return intent, conf, method, reply, intent != "exit"

    def respond(self, intent, t):
        now = dt.datetime.now()
        if intent == "greet":
            part = "morning" if now.hour < 12 else "afternoon" if now.hour < 17 else "evening"
            return f"Good {part}! How can I help you?"
        if intent == "time":
            return f"It's {now.strftime('%I:%M %p').lstrip('0')}."
        if intent == "date":
            return f"Today is {now.strftime('%A, %d %B %Y')}."
        if intent == "weather":
            city = extract_city(t) or self.home_city
            if not city:
                return "Which city? For example, say 'weather in Lahore'."
            return weather(city)
        if intent == "wikipedia":
            reply, url = wikipedia(extract_topic(t))
            return reply
        if intent == "web_search":
            return web_search(extract_query(t), open_browser=not self.dry_run)
        if intent == "youtube":
            q = extract_youtube(t)
            if not self.dry_run:
                webbrowser.open("https://www.youtube.com/results?search_query=" + urllib.parse.quote(q))
            return f"Here's {q} on YouTube."
        if intent == "open_app":
            return open_app(t, self.dry_run)
        if intent == "open_website":
            return open_website(t, self.dry_run)
        if intent == "timer":
            secs = extract_duration(t)
            if not secs:
                return "For how long? For example, 'set a timer for 5 minutes'."
            label = describe_duration(secs)

            def ring():
                print(f"\n*** {NAME}: Time's up! Your {label} timer has finished. ***", flush=True)
                self.notices.put(f"Time's up! Your {label} timer has finished.")

            timer = threading.Timer(secs, ring)
            timer.daemon = True                             # don't keep the program alive
            timer.start()
            return f"Timer set for {describe_duration(secs)}."
        if intent == "calculate":
            return calculate(t)
        if intent == "joke":
            return random.choice(JOKES)
        if intent == "battery":
            import psutil
            b = psutil.sensors_battery()
            if b is None:
                return "I can't find a battery on this computer."
            state = "and charging" if b.power_plugged else "and not charging"
            return f"The battery is at {round(b.percent)} percent {state}."
        if intent == "screenshot":
            from PIL import ImageGrab
            folder = Path.home() / "Pictures" / "Screenshots"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"assistant_{now:%Y%m%d_%H%M%S}.png"
            if not self.dry_run:
                ImageGrab.grab(all_screens=True).save(path)
            return f"Screenshot saved in your Pictures, Screenshots folder."
        if intent == "help":
            return ("I can tell you the time, date and weather, look things up on Wikipedia, search "
                    "the web, play things on YouTube, open apps like notepad or calculator, open "
                    "websites, set timers, do calculations, take screenshots, check the battery "
                    "and tell jokes. Say goodbye to stop.")
        if intent == "identity":
            return (f"I'm {NAME}, your personal voice assistant. I listen with speech recognition, "
                    f"understand you with natural language processing, and answer with text to speech.")
        if intent == "thanks":
            return "You're welcome!"
        if intent == "presence":
            return "Yes, I'm listening. What can I do for you?"
        if intent == "refuse":
            return ("For safety, I don't shut down, restart or delete anything on your computer. "
                    "Please do that yourself.")
        if intent == "exit":
            return "Goodbye! Have a great day."
        return ("Sorry, I didn't understand that. You can ask me about the weather, time, Wikipedia, "
                "or say 'help'.")


def describe_duration(secs):
    parts = []
    for unit, n in (("hour", 3600), ("minute", 60), ("second", 1)):
        if secs >= n:
            k = int(secs // n)
            secs -= k * n
            parts.append(f"{k} {unit}{'s' if k != 1 else ''}")
    return " and ".join(parts) or "0 seconds"


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def run(args):
    speaker = Speaker(args.voice, args.rate, mute=args.mute)
    bot = Assistant(speaker, home_city=args.home_city)

    if args.once:
        intent, conf, method, reply, _ = bot.handle(args.once)
        print(f"[you] {args.once}\n[intent: {intent} ({method}, {conf:.2f})]")
        speaker.say(reply)
        return

    listener = None
    if not args.text:
        listener = Listener(args.engine, args.mic, args.language)
        print("Calibrating for background noise - please stay quiet for a second...")
        listener.calibrate()
    speaker.say(f"Hi, I'm {NAME}. " + ("Type a command." if args.text else
                                         "I'm listening. Ask me anything, like the weather, "
                                         "the time, or who someone is."))
    misses = mic_errors = 0
    while True:
        try:
            bot.speak_notices()                          # finished timers
            if args.text:
                heard = input("\nYou: ").strip()
            else:
                try:
                    heard = listener.listen()
                    mic_errors = 0
                except OSError as e:
                    # Windows can drop the microphone (another app took it, the
                    # driver reset, a headset was unplugged): reopen and carry on
                    mic_errors += 1
                    print(f"[microphone error: {e}]", flush=True)
                    if mic_errors >= 3:
                        speaker.say("My microphone keeps failing. Please check that no other app is "
                                    "using it, then start me again.")
                        break
                    if mic_errors == 1:
                        speaker.say("My microphone stopped for a moment. Reconnecting.")
                    time.sleep(1.5)
                    continue
                if heard is None:                        # silence: keep waiting
                    continue
                if not heard:
                    misses += 1
                    if misses in (2, 5):
                        speaker.say("Sorry, I didn't catch that. Please try again.")
                    continue
                print(f"You: {heard}")
            misses = 0
            if not heard:
                continue
            intent, conf, method, reply, keep = bot.handle(heard)
            print(f"   [intent: {intent} | {method} | confidence {conf:.2f}]")
            speaker.say(reply)
            if not keep:
                break
        except ConnectionError as e:
            speaker.say(str(e))
            time.sleep(2)
        except (KeyboardInterrupt, EOFError):
            speaker.say("Goodbye!")
            break


def main():
    p = argparse.ArgumentParser(description=f"{NAME}, a personal voice assistant")
    p.add_argument("--engine", choices=["google", "whisper"], default="google",
                   help="speech-to-text: google (online, default) or whisper (offline)")
    p.add_argument("--text", action="store_true", help="type commands instead of speaking")
    p.add_argument("--once", metavar="COMMAND", help="run a single command and exit")
    p.add_argument("--home-city", help="default city for 'what's the weather'")
    p.add_argument("--voice", default="zira", help="Windows voice name, e.g. zira or david")
    p.add_argument("--rate", type=int, default=175, help="speaking speed (words per minute)")
    p.add_argument("--mute", action="store_true", help="print replies without speaking")
    p.add_argument("--mic", type=int, help="microphone index (see --list-mics)")
    p.add_argument("--language", default="en-US", help="Google speech language, e.g. en-IN")
    p.add_argument("--list-mics", action="store_true", help="show microphones and exit")
    args = p.parse_args()
    if args.list_mics:
        import speech_recognition as sr
        for i, name in enumerate(sr.Microphone.list_microphone_names()):
            print(f"{i:3d}  {name}")
        return
    run(args)


if __name__ == "__main__":
    main()
