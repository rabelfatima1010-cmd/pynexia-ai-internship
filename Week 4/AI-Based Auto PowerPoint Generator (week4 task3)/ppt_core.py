"""
AI PowerPoint Generator: topic prompt -> structured slides -> .pptx

How the content is generated (NLP, no API key needed):
    1. Research   the topic is looked up on Wikipedia (search, skipping
                  disambiguation pages) and the article is downloaded as text
                  with its section structure.
    2. Sentences  the text is split into sentences; formulas, lists and
                  fragments are filtered out.
    3. Ranking    TextRank: sentences become TF-IDF vectors, a similarity graph
                  links them, and PageRank scores how central each one is.
    4. Outline    the most informative sections are chosen (kept in the
                  article's order, so the deck has a logical flow), and each
                  gets its best sentences, picked so they don't repeat
                  each other (maximal marginal relevance).
    5. Bullets    sentences are shortened into concise bullet points
                  (asides, citations and filler removed, long clauses cut).
    6. Key terms  RAKE-style keyword extraction.

Deck structure: title -> agenda -> introduction -> one slide per section ->
summary (key takeaways + key terms) -> sources. The full sentences behind each
slide go into the speaker notes. Text comes from Wikipedia (CC BY-SA 4.0), so
the last slide credits the article.

Usage:
    python ppt_generator.py "Renewable energy"
    python ppt_generator.py "Artificial intelligence" --slides 12 --theme ocean
    python ppt_generator.py                       (asks for a topic)
Themes: ocean, forest, sunset, midnight
"""

import argparse
import datetime as dt
import io
import json
import math
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "presentations"
USER_AGENT = "AIPowerPointGenerator/1.0 (educational internship project; python-urllib)"
API = "https://en.wikipedia.org/w/api.php"

SKIP_SECTIONS = {"see also", "references", "notes", "external links", "further reading",
                 "bibliography", "sources", "citations", "gallery", "footnotes", "explanatory notes",
                 "works cited", "general references", "notes and references", "literature",
                 "filmography", "discography", "selected works", "publications", "awards",
                 "in popular culture", "list of", "awards and honors", "honours"}
STOPWORDS = set("""a about above after again against all also am an and any are as at be because been
before being below between both but by can could did do does doing down during each either few for from
further had has have having he her here hers herself him himself his how however i if in into is it its
itself just may me might more most much must my myself no nor not now of off on once only or other our
ours ourselves out over own same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up upon us very was we were what when where which
while who whom why will with within without would you your yours yourself yourselves one two three many
several used use using also often since known called including include includes based new well like
however although though among around first second various different number may can within""".split())
# sentences that only make sense after the previous one ("These are ...", "It was ...")
DANGLING = re.compile(r"^(it|its|this|these|those|they|their|them|such|he|she|his|her|"
                      r"both|the latter|the former|another|other|here|there|"
                      r"some (?:may|might|can|could|have|are|were|of)|"
                      r"many of|most of|each of|all of)\b", re.I)
FILLER_START = re.compile(
    r"^(however|moreover|furthermore|in addition|additionally|also|thus|therefore|hence|"
    r"for example|for instance|in particular|similarly|consequently|as a result|in contrast|"
    r"nevertheless|nonetheless|today|currently|generally|historically|indeed|notably|"
    r"in general|in practice|in fact|overall|in other words|meanwhile|specifically|"
    r"by contrast|on the other hand|as such|accordingly|finally|in recent years),\s+"
    r"|^(but|and|so|yet)\s+", re.I)
# a sentence opening with one of these has its main clause after the first comma,
# so cutting there would leave half a sentence ("When natural language is used ...")
SUBORDINATE = re.compile(r"^(when|if|although|though|while|because|as|since|after|before|"
                         r"unless|whereas|once|whether|until|despite|by|in order)\b", re.I)


# --------------------------------------------------------------------------
# 1. Research: Wikipedia
# --------------------------------------------------------------------------
def api_get(params, attempts=5):
    """Wikipedia API call. Wikipedia rate-limits fast clients (HTTP 429), so wait
    and retry, respecting its Retry-After hint."""
    import time
    import urllib.error
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            if "query" in data or params.get("action") != "query":
                return data
            # Wikipedia sometimes answers 200 with an error body (e.g. rate limiting):
            # treat it like a 429 and back off
            if attempt == attempts - 1:
                info = data.get("error", {}).get("info", "no results")
                raise SystemExit(f"Wikipedia request failed ({info}). Please try again later.")
            if "error" not in data:            # a valid query with nothing found
                return {**data, "query": {"search": [], "pages": []}}
            print("  Wikipedia is busy, retrying ...", flush=True)
            time.sleep(2 ** (attempt + 1))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise SystemExit(f"Wikipedia request failed (HTTP {e.code}). Please try again later.")
            wait = int(e.headers.get("Retry-After", 0) or 0) or 2 ** (attempt + 1)
            print(f"  Wikipedia is busy (HTTP {e.code}), retrying in {min(wait, 60)} s ...",
                  flush=True)
            time.sleep(min(wait, 60))
        except urllib.error.URLError as e:
            raise SystemExit(f"Could not reach Wikipedia ({e.reason}). Check your internet "
                             f"connection.")


def find_article(topic):
    """Best-matching Wikipedia article that isn't a disambiguation page."""
    hits = api_get({"action": "query", "list": "search", "srsearch": topic, "srlimit": 6})
    titles = [h["title"] for h in hits["query"]["search"]]
    if not titles:
        raise SystemExit(f"No Wikipedia article found for '{topic}'. Try different wording.")
    pages = api_get({"action": "query", "prop": "pageprops|info", "inprop": "url",
                     "titles": "|".join(titles), "redirects": 1})["query"]["pages"]
    info = {p["title"]: p for p in pages}
    for t in titles:
        p = info.get(t)
        if p and "disambiguation" not in p.get("pageprops", {}):
            return t
    return titles[0]


def fetch_article(title, image_px=900):
    data = api_get({"action": "query", "prop": "extracts|pageimages|info|description",
                    "explaintext": 1, "exsectionformat": "wiki", "piprop": "thumbnail",
                    "pithumbsize": image_px, "inprop": "url", "titles": title,
                    "redirects": 1})
    page = data["query"]["pages"][0]
    return {"title": page["title"], "text": page.get("extract", ""),
            "url": page.get("fullurl", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"),
            "description": page.get("description", ""),
            "image": page.get("thumbnail", {}).get("source")}


def parse_sections(text):
    """Plain-text article -> [{'title', 'level', 'text'}], intro first."""
    sections = [{"title": "Introduction", "level": 1, "text": ""}]
    for line in text.splitlines():
        m = re.match(r"^(={2,4})\s*(.+?)\s*\1\s*$", line)
        if m:
            sections.append({"title": m.group(2), "level": len(m.group(1)) - 1, "text": ""})
        else:
            sections[-1]["text"] += line + "\n"
    # attach sub-sections to their top-level section, drop non-content sections
    merged = []
    for s in sections:
        if s["level"] == 1:
            skip = s["title"].lower() in SKIP_SECTIONS or s["title"].lower().startswith("list of")
            merged.append({**s, "skip": skip, "subsections": []})
        elif merged:
            merged[-1]["text"] += "\n" + s["text"]
            merged[-1]["subsections"].append(s["title"])
    return [s for s in merged if not s["skip"]]


# --------------------------------------------------------------------------
# 2. Sentences
# --------------------------------------------------------------------------
ABBREV = re.compile(r"(?:\b(?:e\.g|i\.e|etc|vs|Dr|Mr|Mrs|Ms|St|Jr|Sr|No|Fig|approx|ca|c|"
                    r"U\.S|U\.K|Inc|Ltd|Co)|\b[A-Z])\.$")


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    out = []
    for p in parts:                      # re-join splits made after "e.g.", "Dr.", "J."
        if out and ABBREV.search(out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return [p.strip() for p in out if p.strip()]


def good_sentence(s):
    words = s.split()
    if not 7 <= len(words) <= 55:
        return False
    if re.search(r"displaystyle|\{|\}|\\|https?://|\|", s):      # formulas, markup, URLs
        return False
    if s.endswith(":") or s.count("\"") % 2:
        return False
    if re.match(r"^(see|this article|for other uses|main article)\b", s, re.I):
        return False
    return sum(ch.isalpha() for ch in s) / len(s) > 0.6


def words_of(s):
    return [w for w in re.findall(r"[a-z][a-z\-']+", s.lower()) if w not in STOPWORDS and len(w) > 2]


# --------------------------------------------------------------------------
# 3. Ranking: TF-IDF + TextRank
# --------------------------------------------------------------------------
def tfidf_matrix(sentences):
    docs = [Counter(words_of(s)) for s in sentences]
    vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
    df = np.zeros(len(vocab))
    for d in docs:
        for w in d:
            df[vocab[w]] += 1
    idf = np.log((1 + len(docs)) / (1 + df)) + 1
    M = np.zeros((len(docs), len(vocab)), np.float32)
    for r, d in enumerate(docs):
        for w, c in d.items():
            M[r, vocab[w]] = (1 + math.log(c)) * idf[vocab[w]]
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(norms == 0, 1, norms)


def textrank(M, damping=0.85, iters=60):
    S = M @ M.T
    np.fill_diagonal(S, 0)
    S[S < 0.05] = 0                                    # ignore near-unrelated pairs
    rows = S.sum(1, keepdims=True)
    P = np.divide(S, rows, out=np.zeros_like(S), where=rows > 0)
    r = np.full(len(S), 1 / len(S))
    for _ in range(iters):
        r = (1 - damping) / len(S) + damping * (P.T @ r)
    return r / r.max()


def mmr_pick(candidates, M, scores, k, diversity=0.55):
    """Maximal marginal relevance: important sentences that don't repeat each other."""
    chosen = []
    pool = list(candidates)
    while pool and len(chosen) < k:
        def value(i):
            redundancy = max((float(M[i] @ M[j]) for j in chosen), default=0.0)
            return (1 - diversity) * scores[i] - diversity * redundancy
        best = max(pool, key=value)
        if chosen and max(float(M[best] @ M[j]) for j in chosen) > 0.6:
            pool.remove(best)
            continue
        chosen.append(best)
        pool.remove(best)
    return sorted(chosen)                              # keep reading order


# --------------------------------------------------------------------------
# 5. Bullets: sentence compression
# --------------------------------------------------------------------------
def to_bullet(sentence, max_words=24):
    s = re.sub(r"\s*\([^()]*\)", "", sentence)          # (asides)
    s = re.sub(r"\[[^\]]*\]", "", s)                     # [citations]
    s = re.sub(r"\s+,", ",", s)
    s = FILLER_START.sub("", s).strip()
    s = s.split("; ")[0]
    s = re.sub(r"\s*[—–]\s*[^—–]*[—–]\s*", " ", s)       # — dashed asides —
    words = s.split()
    if len(words) > max_words:
        # cut at a clause boundary if one leaves a meaningful bullet
        cut = None
        for m in re.finditer(r",\s|\s(?:which|while|whereas|although|but|because|as well as)\s", s):
            before, after = s[:m.start()], s[m.end():]
            next_word = after.split()[0] if after.split() else ""
            in_list = (m.group().startswith(",") and
                       (next_word[:1].isupper() or next_word.lower() in ("and", "or", "as") or
                        re.search(r"\b(such as|including|like|e\.g\.)\b(?!.*,)", before)))
            if 8 <= len(before.split()) <= max_words and not in_list \
                    and not (SUBORDINATE.match(s) and "," not in before):
                cut = m.start()
        if cut:
            s = s[:cut]
        else:                            # hard cut: never end on "the", "at", "and", ...
            kept = words[:max_words]
            while kept and kept[-1].lower().strip(",;:") in STOPWORDS:
                kept.pop()
            s = " ".join(kept).rstrip(",;:") + "…"
    s = s.strip().rstrip(".").strip()
    return s[0].upper() + s[1:] if s else s


# --------------------------------------------------------------------------
# 6. Key terms (RAKE-style)
# --------------------------------------------------------------------------
def key_terms(text, exclude, k=8):
    phrases = []
    for chunk in re.split(r"[.,;:!?()\"\n]|\s[-–—]\s", text.lower()):
        current = []
        for w in re.findall(r"[a-z][a-z\-']*", chunk):
            if w in STOPWORDS or len(w) < 3:
                if current:
                    phrases.append(tuple(current))
                current = []
            else:
                current.append(w)
        if current:
            phrases.append(tuple(current))
    phrases = [p for p in phrases if 1 <= len(p) <= 3]
    freq, degree = Counter(), Counter()
    for p in phrases:
        for w in p:
            freq[w] += 1
            degree[w] += len(p)
    counts = Counter(phrases)
    scored = {p: sum(degree[w] / freq[w] for w in p) * math.log(1 + c)
              for p, c in counts.items() if c >= 2 and not set(p) <= exclude}
    terms = []
    for p, _ in sorted(scored.items(), key=lambda t: -t[1]):
        phrase = " ".join(p)
        if not any(phrase in t or t in phrase for t in terms):
            terms.append(phrase)
        if len(terms) == k:
            break
    return [t.title() if len(t) > 3 else t.upper() for t in terms]


# --------------------------------------------------------------------------
# 4. Outline
# --------------------------------------------------------------------------
def build_outline(topic, n_slides=10, bullets_per_slide=4):
    title = find_article(topic)
    art = fetch_article(title)
    sections = parse_sections(art["text"])
    # sentence pool with section ids
    sents, sec_id = [], []
    for k, s in enumerate(sections):
        for sent in split_sentences(s["text"]):
            if good_sentence(sent):
                sents.append(sent)
                sec_id.append(k)
    if len(sents) < 10:
        raise SystemExit(f"The article '{art['title']}' is too short to build a presentation.")
    M = tfidf_matrix(sents)
    rank = textrank(M)
    sec_id = np.array(sec_id)

    def readability(i):
        """Prefer sentences that make sense alone and fit on a slide."""
        s = sents[i]
        factor = 1.0
        if DANGLING.match(s):                          # "These are ...", "It was ..."
            factor *= 0.35
        n = len(s.split())
        if n > 28:
            factor *= 0.75
        if "…" in to_bullet(s):                        # would need a hard cut
            factor *= 0.8
        return factor

    def section_sentences(k):
        idx = np.where(sec_id == k)[0]
        position = np.linspace(1, 0.7, len(idx)) if len(idx) else []
        centroid = M[idx].mean(0) if len(idx) else None
        score = {i: (0.6 * rank[i] + 0.25 * float(M[i] @ centroid) + 0.15 * p) * readability(i)
                 for i, p in zip(idx, position)}
        return idx, score

    # choose content sections: enough material + importance, then article order
    n_content = max(2, n_slides - 5)               # title, agenda, intro, summary, sources
    candidates = []
    for k, s in enumerate(sections[1:], start=1):
        idx, score = section_sentences(k)
        if len(idx) >= 3:
            top = sorted(score.values(), reverse=True)[:3]
            candidates.append((np.mean(top) + 0.05 * math.log(len(idx)), k))
    chosen = sorted(k for _, k in sorted(candidates, reverse=True)[:n_content])

    def make_slide(heading, k):
        idx, score = section_sentences(k)
        pick = mmr_pick(idx, M, score, bullets_per_slide)
        bullets = [to_bullet(sents[i]) for i in pick]
        return {"title": heading, "bullets": [b for b in bullets if len(b.split()) >= 4],
                "notes": " ".join(sents[i] for i in pick)}

    name = clean_heading(art["title"])                 # "Python (programming language)" -> "Python"
    desc = art["description"]
    if re.search(r"\(\s*(?:c\.\s*)?\d{3,4}\s*[–-]\s*\d{3,4}\s*\)", desc):    # (1877–1938)
        question = f"Who was {name}?"
    elif re.search(r"\(born\b", desc):
        question = f"Who is {name}?"
    else:
        question = f"What is {name}?"
    intro = make_slide(question, 0)
    content = [make_slide(clean_heading(sections[k]["title"]), k) for k in chosen]
    content = [s for s in content if len(s["bullets"]) >= 2]

    # summary: most central sentences overall (not already on a slide) + key terms
    used = {b for s in [intro] + content for b in s["bullets"]}
    best = [i for i in np.argsort(-rank)
            if to_bullet(sents[i]) not in used and "…" not in to_bullet(sents[i], 22)
            and not DANGLING.match(sents[i])]
    takeaways = [to_bullet(sents[i], 22) for i in mmr_pick(best[:25], M, rank, 3)]
    exclude = set(words_of(art["title"])) | {w.lower() for w in art["title"].split()}
    terms = key_terms(art["text"], exclude)
    return {"topic": topic, "title": name, "article": art["title"],
            "subtitle": desc or f"An overview of {name.lower()}",
            "url": art["url"], "image": art["image"], "intro": intro, "sections": content,
            "takeaways": takeaways, "terms": terms,
            "agenda": [s["title"] for s in content],
            "retrieved": dt.date.today().strftime("%d %B %Y")}


def clean_heading(h):
    h = re.sub(r"\s*\(.*?\)", "", h).strip()
    return h[0].upper() + h[1:] if h else h


# --------------------------------------------------------------------------
# Slide design (python-pptx)
# --------------------------------------------------------------------------
THEMES = {
    "ocean":    {"primary": "0B3C5D", "accent": "1D9BF0", "soft": "E8F3FB", "text": "1F2933"},
    "forest":   {"primary": "1B4332", "accent": "40916C", "soft": "E9F5EE", "text": "1F2D27"},
    "sunset":   {"primary": "6A1B4D", "accent": "F4845F", "soft": "FDF0EA", "text": "2E1F27"},
    "midnight": {"primary": "111827", "accent": "8B5CF6", "soft": "F1EEFD", "text": "111827"},
}


class Deck:
    W, H = 13.333, 7.5

    def __init__(self, theme, topic_label):
        from pptx import Presentation
        from pptx.util import Inches
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(self.W), Inches(self.H)
        self.c = {k: self.rgb(v) for k, v in THEMES[theme].items()}
        self.label = topic_label
        self.count = 0

    @staticmethod
    def rgb(hexstr):
        from pptx.dml.color import RGBColor
        return RGBColor.from_string(hexstr)

    # ---- primitives ------------------------------------------------------
    def new_slide(self, notes=""):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])     # blank
        self.count += 1
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    def box(self, slide, x, y, w, h, color, shape=1, line=False):
        from pptx.util import Inches
        s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        s.fill.solid()
        s.fill.fore_color.rgb = color
        if not line:
            s.line.fill.background()
        s.shadow.inherit = False
        return s

    def text(self, slide, x, y, w, h, text, size, color, bold=False, align="left",
             anchor="top", font="Segoe UI"):
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.util import Inches, Pt
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE,
                              "bottom": MSO_ANCHOR.BOTTOM}[anchor]
        p = tf.paragraphs[0]
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                       "right": PP_ALIGN.RIGHT}[align]
        run = p.add_run()
        run.text = text
        run.font.size, run.font.bold, run.font.name = Pt(size), bold, font
        run.font.color.rgb = color
        return tb

    @staticmethod
    def lines_needed(text, width_in, size_pt):
        chars_per_line = max(10, int(width_in * 72 / (size_pt * 0.47)))   # Segoe UI average
        return sum(max(1, math.ceil(len(part) / chars_per_line)) for part in text.split("\n"))

    def footer(self, slide):
        self.box(slide, 0.6, 6.95, self.W - 1.2, 0.02, self.c["soft"])
        grey = self.rgb("7B8794")
        self.text(slide, 0.6, 7.02, 8, 0.3, self.label, 11, grey)
        self.text(slide, self.W - 1.6, 7.02, 1.0, 0.3, str(self.count), 11, grey, align="right")

    def header(self, slide, title, kicker=None):
        self.box(slide, 0, 0, 0.18, self.H, self.c["accent"])
        if kicker:
            self.text(slide, 0.6, 0.38, 10, 0.3, kicker.upper(), 12, self.c["accent"], bold=True)
        size = 34 if len(title) <= 40 else 28
        self.text(slide, 0.6, 0.62, self.W - 1.2, 0.9, title, size, self.c["primary"], bold=True)
        self.box(slide, 0.6, 1.5, 1.2, 0.06, self.c["accent"])

    def bullets(self, slide, items, x, y, w, max_h, size=20):
        """Bullets as separate text boxes with accent markers; shrinks the font to fit."""
        gap = 0.22

        def heights_at(sz):
            return [self.lines_needed(b, w - 0.45, sz) * sz * 1.25 / 72 for b in items]

        while size > 14 and sum(heights_at(size)) + gap * (len(items) - 1) > max_h:
            size -= 1
        heights = heights_at(size)
        for b, hgt in zip(items, heights):
            self.box(slide, x, y + size * 0.55 / 72, 0.14, 0.14, self.c["accent"])
            self.text(slide, x + 0.4, y, w - 0.45, hgt + 0.1, b, size, self.c["text"])
            y += hgt + gap
        return y

    # ---- slide types -----------------------------------------------------
    def title_slide(self, title, subtitle, image_bytes=None):
        s = self.new_slide()
        self.box(s, 0, 0, self.W, self.H, self.c["primary"])
        self.box(s, 0.8, 4.55, 1.6, 0.08, self.c["accent"])
        text_w = 7.4 if image_bytes else 11.5
        size = 54 if len(title) <= 22 else (44 if len(title) <= 36 else 36)
        self.text(s, 0.8, 1.6, text_w, 2.9, title, size, self.rgb("FFFFFF"), bold=True,
                  anchor="bottom")
        self.text(s, 0.8, 4.85, text_w, 1.2, subtitle[:1].upper() + subtitle[1:], 22,
                  self.rgb("DDE6EE"))
        self.text(s, 0.8, 6.7, 11, 0.4, f"AI-generated presentation  •  {dt.date.today():%B %Y}",
                  13, self.rgb("A9B8C6"))
        if image_bytes:
            self.picture(s, image_bytes, 8.7, 1.0, 3.9, 5.3, frame=self.rgb("FFFFFF"))

    def picture(self, slide, image_bytes, x, y, max_w, max_h, frame=None):
        from PIL import Image
        from pptx.util import Inches
        img = Image.open(io.BytesIO(image_bytes))
        ratio = img.width / img.height
        w, h = (max_w, max_w / ratio) if max_w / ratio <= max_h else (max_h * ratio, max_h)
        x, y = x + (max_w - w) / 2, y + (max_h - h) / 2
        if frame is not None:
            self.box(slide, x - 0.08, y - 0.08, w + 0.16, h + 0.16, frame)
        slide.shapes.add_picture(io.BytesIO(image_bytes), Inches(x), Inches(y), Inches(w), Inches(h))

    def agenda_slide(self, items):
        s = self.new_slide("Overview of the sections in this presentation.")
        self.header(s, "Agenda")
        cols = 2 if len(items) > 4 else 1
        per_col = math.ceil(len(items) / cols)
        for i, item in enumerate(items):
            col, row = divmod(i, per_col)
            x, y = 0.9 + col * 6.1, 2.0 + row * 1.05
            circ = self.box(s, x, y, 0.62, 0.62, self.c["accent"], shape=9)   # oval
            circ.text_frame.text = str(i + 1)
            self.style_shape_text(circ, 18, self.rgb("FFFFFF"))
            self.text(s, x + 0.85, y + 0.06, 5.0, 0.6, item, 22, self.c["text"], anchor="middle")
        self.footer(s)

    def style_shape_text(self, shape, size, color):
        from pptx.enum.text import PP_ALIGN
        from pptx.util import Pt
        p = shape.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        for r in p.runs:
            r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, color, "Segoe UI"

    def content_slide(self, title, items, notes, kicker=None, image_bytes=None):
        s = self.new_slide(notes)
        self.header(s, title, kicker)
        width = 7.3 if image_bytes else self.W - 1.6
        self.bullets(s, items, 0.9, 2.0, width, 4.7)
        if image_bytes:
            self.picture(s, image_bytes, 8.7, 1.9, 4.0, 4.7)
        self.footer(s)

    def section_divider(self, number, title):
        s = self.new_slide()
        self.box(s, 0, 0, self.W, self.H, self.c["soft"])
        self.text(s, 0.9, 2.2, 3, 1.4, f"{number:02d}", 72, self.c["accent"], bold=True)
        self.text(s, 0.9, 3.6, 11, 1.2, title, 44, self.c["primary"], bold=True)

    def summary_slide(self, takeaways, terms):
        s = self.new_slide("Key takeaways: " + " ".join(takeaways))
        self.header(s, "Summary")
        self.text(s, 0.9, 1.85, 6.6, 0.4, "Key takeaways", 18, self.c["accent"], bold=True)
        self.bullets(s, takeaways, 0.9, 2.4, 6.6, 4.3, size=18)
        self.box(s, 8.1, 1.85, 4.6, 4.85, self.c["soft"])
        self.text(s, 8.4, 2.05, 4.0, 0.4, "Key terms", 18, self.c["accent"], bold=True)
        y = 2.6
        for t in terms[:8]:
            pill = self.box(s, 8.4, y, 4.0, 0.42, self.rgb("FFFFFF"), shape=5)   # rounded
            pill.text_frame.text = t
            self.style_shape_text(pill, 13, self.c["primary"])
            y += 0.5
        self.footer(s)

    def sources_slide(self, title, url, retrieved, image_url=None):
        s = self.new_slide()
        self.header(s, "Sources")
        lines = [f"Wikipedia contributors, \"{title}\", Wikipedia, The Free Encyclopedia.",
                 url, f"Retrieved {retrieved}.",
                 "Text adapted under the Creative Commons Attribution-ShareAlike 4.0 licence "
                 "(CC BY-SA 4.0)."]
        if image_url:
            lines.append("Title image: the article's lead image from Wikimedia Commons; see its "
                         "file page for author and licence.")
        lines += [
                 "Slide content was selected and condensed automatically with NLP "
                 "(TextRank sentence ranking and keyword extraction)."]
        self.bullets(s, lines, 0.9, 2.0, self.W - 1.8, 4.7, size=18)
        self.footer(s)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(path)


def download_image(url):
    if not url:
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        from PIL import Image
        Image.open(io.BytesIO(data)).verify()
        return data
    except Exception:
        return None


def generate(topic, n_slides=10, theme="ocean", out=None, images=True, dividers=False):
    outline = build_outline(topic, n_slides)
    deck = Deck(theme, outline["title"])
    image = download_image(outline["image"]) if images else None
    deck.title_slide(outline["title"], outline["subtitle"], image)
    deck.agenda_slide(outline["agenda"])
    deck.content_slide(outline["intro"]["title"], outline["intro"]["bullets"],
                       outline["intro"]["notes"], kicker="Introduction")
    for n, sec in enumerate(outline["sections"], 1):
        if dividers:
            deck.section_divider(n, sec["title"])
        deck.content_slide(sec["title"], sec["bullets"], sec["notes"], kicker=f"Section {n}")
    deck.summary_slide(outline["takeaways"], outline["terms"])
    deck.sources_slide(outline["article"], outline["url"], outline["retrieved"],
                       outline["image"] if image else None)
    safe = re.sub(r"[^A-Za-z0-9]+", "_", outline["title"]).strip("_")
    out = Path(out) if out else OUT_DIR / f"{safe}.pptx"
    deck.save(out)
    return out, outline, deck.count


def main():
    parser = argparse.ArgumentParser(description="Generate a PowerPoint deck from a topic")
    parser.add_argument("topic", nargs="*", help="presentation topic, e.g. Renewable energy")
    parser.add_argument("--slides", type=int, default=10, help="approximate number of slides (7-16)")
    parser.add_argument("--theme", choices=list(THEMES), default="ocean")
    parser.add_argument("--dividers", action="store_true", help="add a divider slide per section")
    parser.add_argument("--no-images", action="store_true", help="don't add the article's image")
    parser.add_argument("-o", "--output", help="output .pptx path")
    args = parser.parse_args()

    topic = " ".join(args.topic).strip() or input("Presentation topic: ").strip()
    if not topic:
        sys.exit("Please give a topic.")
    slides = min(max(args.slides, 7), 16)
    path, outline, count = generate(topic, slides, args.theme, args.output,
                                    images=not args.no_images, dividers=args.dividers)
    print(f"Topic: {topic}  ->  Wikipedia article: {outline['article']}")
    print_outline(outline)
    print(f"\nSaved {count} slides to {path}")


def print_outline(outline):
    """The generated slide hierarchy with every bullet."""
    print("Outline:")
    print(f"  1. Title: {outline['title']} - {outline['subtitle']}")
    print("  2. Agenda")
    print(f"  3. {outline['intro']['title']}")
    for b in outline["intro"]["bullets"]:
        print(f"       - {b}")
    for n, s in enumerate(outline["sections"], 4):
        print(f"  {n}. {s['title']}")
        for b in s["bullets"]:
            print(f"       - {b}")
    print(f"  {len(outline['sections']) + 4}. Summary")
    for b in outline["takeaways"]:
        print(f"       - {b}")
    print(f"       Key terms: {', '.join(outline['terms'])}")
    print(f"  {len(outline['sections']) + 5}. Sources")


if __name__ == "__main__":
    main()
