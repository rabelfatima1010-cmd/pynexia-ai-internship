"""
Simple Rule-Based Chatbot (PyBot)

How it works:
    1. Clean text  - lowercase, expand contractions, strip punctuation.
    2. Match intent:
         a) Pattern matching: each intent has regex patterns, checked in
            priority order (first match wins).
         b) Keyword matching: if no pattern matches, score every intent by
            how many of its keywords appear in the input; pick the best.
         c) Fallback: if nothing matches, ask the user to rephrase.
    3. Respond     - if-then rules map each intent to responses or a handler
                     function (e.g. remember the user's name, do math).
    4. Context     - the bot remembers the user's name and the last intent,
                     so "tell me another" or "what's my name?" work.
"""

import random
import re
from datetime import datetime

BOT_NAME = "PyBot"

# --------------------------------------------------------------------------
# 1. Text cleaning
# --------------------------------------------------------------------------
CONTRACTIONS = {
    "what's": "what is", "who's": "who is", "where's": "where is",
    "how's": "how is", "it's": "it is", "that's": "that is",
    "i'm": "i am", "you're": "you are", "i've": "i have",
    "can't": "cannot", "don't": "do not", "doesn't": "does not",
    "isn't": "is not", "won't": "will not", "let's": "let us",
}


def clean_text(text):
    """Normalise user input so patterns and keywords match reliably."""
    text = text.lower().strip().replace("’", "'")
    for short, full in CONTRACTIONS.items():
        text = re.sub(rf"\b{re.escape(short)}\b", full, text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # drop punctuation
    return re.sub(r"\s+", " ", text).strip()   # collapse spaces


# --------------------------------------------------------------------------
# 2. Conversation context (memory)
# --------------------------------------------------------------------------
class Context:
    def __init__(self):
        self.user_name = None
        self.last_intent = None
        self.last_reply = None
        self.fallback_streak = 0

    @property
    def name(self):
        return self.user_name or "friend"


# --------------------------------------------------------------------------
# 3. Handlers for intents that need logic rather than a fixed reply
# --------------------------------------------------------------------------
JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs!",
    "Why did the computer go to the doctor? It had a virus.",
    "I told my computer I needed a break, and it said: 'No problem, I'll go to sleep.'",
    "Why was the AI so calm? It had a lot of deep learning to fall back on.",
    "There are 10 kinds of people: those who understand binary and those who don't.",
]

FACTS = [
    "The term 'Artificial Intelligence' was coined by John McCarthy in 1956.",
    "ELIZA, one of the first chatbots, was built at MIT in the 1960s and was rule-based, just like me!",
    "Breadth-First Search always finds the shortest path in an unweighted graph.",
    "The first computer 'bug' was a real moth found in a Harvard computer in 1947.",
    "Python is named after the comedy group Monty Python, not the snake.",
]


def handle_set_name(match, ctx):
    ctx.user_name = match.group("name").capitalize()
    return f"Nice to meet you, {ctx.user_name}! I'll remember that."


def handle_ask_name(match, ctx):
    if ctx.user_name:
        return f"Your name is {ctx.user_name}. I haven't forgotten!"
    return "You haven't told me your name yet. Try: 'My name is ...'"


def handle_time(match, ctx):
    return f"It's {datetime.now().strftime('%I:%M %p')} right now."


def handle_date(match, ctx):
    return f"Today is {datetime.now().strftime('%A, %d %B %Y')}."


def pick_new(options, ctx):
    """Pick a random option that differs from the last thing the bot said."""
    choice = random.choice([o for o in options if o != ctx.last_reply] or options)
    ctx.last_reply = choice
    return choice


def handle_joke(match, ctx):
    return pick_new(JOKES, ctx)


def handle_fact(match, ctx):
    return pick_new(FACTS, ctx)


def handle_another(match, ctx):
    """Repeat the previous intent type (e.g. another joke)."""
    if ctx.last_intent == "joke":
        return handle_joke(match, ctx), "joke"
    if ctx.last_intent == "fact":
        return handle_fact(match, ctx), "fact"
    return "Another what? You can ask me for a joke or a fun fact.", None


# --------------------------------------------------------------------------
# 4. Intent rules: patterns (regex), keywords, and responses/handler.
#    Order = priority. More specific intents come before general ones.
# --------------------------------------------------------------------------
INTENTS = [
    {
        "name": "goodbye",
        "patterns": [r"\b(bye|goodbye|see you|see ya|exit|quit|good night)\b"],
        "keywords": {"bye", "goodbye", "exit", "quit"},
        "responses": ["Goodbye, {name}! Have a great day.",
                      "See you later, {name}! Take care."],
        "end": True,
    },
    {
        "name": "set_name",
        "patterns": [r"\b(my name is|call me|i am called) (?P<name>[a-z]+)"],
        "handler": handle_set_name,
    },
    {
        "name": "ask_user_name",
        "patterns": [r"\b(what is|do you know|do you remember|tell me) my name\b",
                     r"\bwho am i\b"],
        "handler": handle_ask_name,
    },
    {
        "name": "greeting",
        "patterns": [r"^(hi|hello|hey|hiya|yo|salam|assalam[ou] ?alaikum)\b",
                     r"\bgood (morning|afternoon|evening)\b"],
        "keywords": {"hi", "hello", "hey", "salam"},
        "responses": ["Hello, {name}! How can I help you today?",
                      "Hi there, {name}! What would you like to talk about?",
                      "Hey {name}! Nice to see you."],
    },
    {
        "name": "how_are_you",
        "patterns": [r"\bhow are you\b", r"\bhow is it going\b",
                     r"\bhow are things\b", r"\bhow do you do\b"],
        "responses": ["I'm doing great, thanks for asking! How about you?",
                      "All systems running smoothly! How are you, {name}?"],
    },
    {
        "name": "feeling_bad",
        "patterns": [r"\bi am (sad|tired|bored|stressed|upset|not (good|well|fine|okay))\b",
                     r"\bi feel (sad|tired|bored|stressed|bad|low)\b"],
        "responses": ["Sorry to hear that, {name}. Want a joke to cheer you up? Just say 'joke'.",
                      "That sounds tough. Remember to take a break. I can tell you a fun fact if you like!"],
    },
    {
        "name": "feeling_good",
        "patterns": [r"\bi am (good|fine|great|okay|ok|well|happy|awesome)\b",
                     r"\bi feel (good|great|happy|awesome)\b"],
        "responses": ["Glad to hear that, {name}!",
                      "Awesome! What can I do for you?"],
    },
    {
        "name": "bot_name",
        "patterns": [r"\b(what is|tell me) your name\b", r"\bwho are you\b"],
        "keywords": {"your", "name"},
        "responses": [f"I'm {BOT_NAME}, a simple rule-based chatbot written in Python."],
    },
    {
        "name": "creator",
        "patterns": [r"\bwho (made|created|built|programmed) you\b",
                     r"\bhow (do|were) you (work|made)\b"],
        "responses": ["I was built in Python using rules: I clean your text, match it "
                      "against regex patterns and keywords, then pick a response."],
    },
    {
        "name": "time",
        "patterns": [r"\bwhat time\b", r"\btime is it\b", r"\bcurrent time\b"],
        "keywords": {"time", "clock"},
        "handler": handle_time,
    },
    {
        "name": "date",
        "patterns": [r"\bwhat day\b", r"\b(what is the|today s|current) date\b",
                     r"\bdate today\b"],
        "keywords": {"date", "day", "today"},
        "handler": handle_date,
    },
    {
        "name": "joke",
        "patterns": [r"\bjoke\b", r"\bmake me laugh\b", r"\bsomething funny\b"],
        "keywords": {"joke", "funny", "laugh"},
        "handler": handle_joke,
    },
    {
        "name": "fact",
        "patterns": [r"\bfacts?\b", r"\btell me something\b"],
        "keywords": {"fact", "interesting"},
        "handler": handle_fact,
    },
    {
        "name": "another",
        "patterns": [r"\b(another|one more|again)\b"],
        "handler": handle_another,
    },
    {
        "name": "what_is_ai",
        "patterns": [r"\bwhat is (ai|artificial intelligence)\b"],
        "keywords": {"ai", "artificial", "intelligence"},
        "responses": ["Artificial Intelligence is the field of building machines that "
                      "can reason, learn and solve problems, like searching a state "
                      "space or playing games."],
    },
    {
        "name": "weather",
        "patterns": [r"\bweather\b", r"\b(is it|will it) (rain|sunny|hot|cold)\b"],
        "keywords": {"weather", "rain", "temperature"},
        "responses": ["I can't check live weather, but a quick look outside or a weather app will tell you!"],
    },
    {
        "name": "help",
        "patterns": [r"\bhelp\b", r"\bwhat can you do\b", r"\boptions\b"],
        "keywords": {"help", "commands"},
        "responses": [
            "Here's what I can do:\n"
            "  - Chat: say hi, ask how I am, tell me how you feel\n"
            "  - Remember you: 'My name is Ali', then 'What is my name?'\n"
            "  - Time and date: 'What time is it?', 'What day is it?'\n"
            "  - Math: 'What is 12 * 7?' or '15 plus 4'\n"
            "  - Fun: 'Tell me a joke', 'Tell me a fact', 'Another one'\n"
            "  - Questions: 'What is AI?', 'Who made you?'\n"
            "  - Quit: 'bye' or 'exit'"
        ],
    },
    {
        "name": "thanks",
        "patterns": [r"\b(thanks|thank you|thx|thank u)\b"],
        "keywords": {"thanks", "thank"},
        "responses": ["You're welcome, {name}!", "Happy to help!", "Anytime!"],
    },
]

FALLBACKS = [
    "Sorry, I didn't understand that. Could you rephrase?",
    "Hmm, I'm not sure what you mean. Try asking in a different way.",
]

# --------------------------------------------------------------------------
# 5. Math rule (works on the raw text so numbers and symbols survive cleaning)
# --------------------------------------------------------------------------
WORD_OPERATORS = {"plus": "+", "minus": "-", "times": "*",
                  "multiplied by": "*", "divided by": "/", "x": "*"}
MATH_PATTERN = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(plus|minus|times|multiplied by|divided by|[+\-*/x])\s*(-?\d+(?:\.\d+)?)"
)


def try_math(raw_text):
    match = MATH_PATTERN.search(raw_text.lower())
    if not match:
        return None
    a, op, b = float(match.group(1)), match.group(2), float(match.group(3))
    op = WORD_OPERATORS.get(op, op)
    if op == "/" and b == 0:
        return "I can't divide by zero!"
    result = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0}[op]
    result = int(result) if result == int(result) else round(result, 4)
    fmt = lambda n: int(n) if n == int(n) else n
    return f"{fmt(a)} {op} {fmt(b)} = {result}"


# --------------------------------------------------------------------------
# 6. Intent matching and response generation
# --------------------------------------------------------------------------
def match_intent(cleaned):
    """Return (intent, regex_match) using patterns first, then keywords."""
    # a) Pattern matching, in priority order
    for intent in INTENTS:
        for pattern in intent.get("patterns", []):
            m = re.search(pattern, cleaned)
            if m:
                return intent, m

    # b) Keyword scoring
    words = set(cleaned.split())
    best, best_score = None, 0
    for intent in INTENTS:
        score = len(words & intent.get("keywords", set()))
        if score > best_score:
            best, best_score = intent, score
    return best, None


def get_response(user_input, ctx):
    """Return (reply, should_end) for one turn of conversation."""
    if not user_input.strip():
        return "Please type something, I'm listening!", False

    math_reply = try_math(user_input)
    if math_reply:
        ctx.last_intent, ctx.fallback_streak = "math", 0
        return math_reply, False

    cleaned = clean_text(user_input)
    intent, match = match_intent(cleaned)

    if intent is None:
        ctx.fallback_streak += 1
        reply = random.choice(FALLBACKS)
        if ctx.fallback_streak >= 2:
            reply += " Type 'help' to see what I can do."
        return reply, False

    ctx.fallback_streak = 0
    if "handler" in intent:
        result = intent["handler"](match, ctx)
        if isinstance(result, tuple):       # handler chose the intent to record
            reply, ctx.last_intent = result
        else:
            reply, ctx.last_intent = result, intent["name"]
    else:
        reply = random.choice(intent["responses"]).format(name=ctx.name)
        ctx.last_intent = intent["name"]

    return reply, intent.get("end", False)


# --------------------------------------------------------------------------
# 7. Terminal conversation loop
# --------------------------------------------------------------------------
def main():
    ctx = Context()
    print("=" * 60)
    print(f" {BOT_NAME} - Simple Rule-Based Chatbot")
    print(" Type 'help' to see what I can do, or 'bye' to exit.")
    print("=" * 60)
    print(f"{BOT_NAME}: Hi! I'm {BOT_NAME}. What's your name?")

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print(f"\n{BOT_NAME}: Goodbye!")
            break

        # Let a bare reply like "Fatima" answer the opening question.
        cleaned = clean_text(user_input)
        if ctx.user_name is None and ctx.last_intent is None \
                and re.fullmatch(r"[a-z]+", cleaned) and match_intent(cleaned)[0] is None:
            ctx.user_name = cleaned.capitalize()
            ctx.last_intent = "set_name"
            print(f"{BOT_NAME}: Nice to meet you, {ctx.user_name}! Type 'help' if you need ideas.")
            continue

        reply, end = get_response(user_input, ctx)
        print(f"{BOT_NAME}: {reply}")
        if end:
            break


if __name__ == "__main__":
    main()
