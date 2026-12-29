"""
AI-Based Auto PowerPoint Generator: an autonomous research-to-slides agent.

The agent runs a loop of steps and logs every decision it makes:

    1. PLAN       interpret the topic, find the main Wikipedia article (skipping
                  disambiguation pages) and set a slide budget
    2. RESEARCH   collect information from SEVERAL sources: the main article,
                  plus related articles it discovers itself (the article's
                  "See also" list and search results), each scored for
                  relevance with TF-IDF so off-topic pages are rejected
    3. ANALYSE    split every source into sentences, rank them with TextRank
                  (TF-IDF similarity graph + PageRank) weighted by relevance to
                  the topic, and mine special content:
                    - facts & figures: sentences with percentages, money,
                      large quantities -> a big-number "stat" for each
                    - timeline: dated events, ordered by year
                    - two-sided sections (sub-sections) for two-column slides
    4. ORGANISE   build the deck structure: title, agenda, overview, statement,
                  section slides (bullets or two columns), facts & figures,
                  timeline, related topics, key takeaways, conclusion, sources
    5. REVIEW     check its own draft (empty or thin slides, duplicate points
                  across slides, over-long bullets, context-dependent openings,
                  timeline order) and REPAIR what fails, e.g. by dropping a
                  weak point or slide, or, when the deck is under the slide
                  budget, giving rich sub-sections their own slides
    6. BUILD      render the deck with python-pptx: a styled theme and custom
                  slide layouts, speaker notes on every content slide, then
                  export the .pptx plus a log of the agent's decisions

Usage:
    python auto_ppt_agent.py "Renewable energy"
    python auto_ppt_agent.py "Artificial intelligence" --slides 17 --theme midnight
    python auto_ppt_agent.py "Taj Mahal" --theme forest --sources 4 --accent C9A227
Themes: ocean, forest, sunset, midnight (or any colour with --accent RRGGBB)
"""

import argparse
import datetime as dt
import json
import math
import re
import sys
import urllib.parse
from pathlib import Path

import numpy as np

import ppt_core as core
from ppt_core import (DANGLING, SUBORDINATE, Deck, THEMES, api_get, clean_heading, download_image,
                      fetch_article, find_article, good_sentence, key_terms, mmr_pick,
                      split_sentences, textrank, tfidf_matrix, to_bullet, words_of)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "presentations"
SKIP = core.SKIP_SECTIONS
YEAR_NOW = dt.date.today().year


# --------------------------------------------------------------------------
# Agent log
# --------------------------------------------------------------------------
class Log:
    def __init__(self, verbose=True):
        self.entries, self.verbose = [], verbose

    def __call__(self, step, message):
        self.entries.append((step, message))
        if self.verbose:
            print(f"[{step:<8}] {message}", flush=True)

    def markdown(self, topic):
        lines = [f"# Agent log: {topic}", ""]
        for step, msg in self.entries:
            lines.append(f"- **{step}** {msg}")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Research helpers
# --------------------------------------------------------------------------
ASIDE = re.compile(r"\s*\((?:[^()]|\([^()]*\))*\)")


def strip_asides(text):
    """Drop brackets holding pronunciations, translations or other asides, e.g.
    'The Taj Mahal ( TAHJ mə-HAHL; lit. 'Crown of the Palace') is ...' - they break
    sentence splitting and read badly on a slide. Short ones like '(AI)' stay."""
    return ASIDE.sub(lambda m: "" if (";" in m.group(0) or "lit." in m.group(0)
                                      or re.match(r"\s*\((?:r|c|b|d|fl)\.\s", m.group(0))
                                      or m.group(0).lstrip().startswith("( ")
                                      or len(m.group(0)) > 60) else m.group(0), text)


def parse_detailed(text):
    """Plain-text article -> sections with their own text and sub-sections."""
    text = strip_asides(text)
    sections = [{"title": "Introduction", "text": "", "subs": []}]
    for line in text.splitlines():
        m = re.match(r"^(={2,4})\s*(.+?)\s*\1\s*$", line)
        if m and len(m.group(1)) == 2:
            sections.append({"title": m.group(2), "text": "", "subs": []})
        elif m:
            sections[-1]["subs"].append({"title": m.group(2), "text": ""})
        elif sections[-1]["subs"]:
            sections[-1]["subs"][-1]["text"] += line + "\n"
        else:
            sections[-1]["text"] += line + "\n"
    return sections


def is_list(text):
    """Sections that are mostly lists (awards, works, namesakes) are not prose."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 4:
        return False
    loose = sum(1 for l in lines if not re.search(r"[.!?\"\u201d)]$", l))
    return loose / len(lines) > 0.5


def prose(text):
    """Keep only lines that end like sentences: list items (no full stop) would otherwise
    run together into one long fake sentence."""
    return "\n".join(l for l in text.splitlines() if re.search(r"[.!?\"”)]\s*$", l))


def see_also(text):
    m = re.search(r"^==\s*See also\s*==\s*$(.*?)(?=^==[^=]|\Z)", text, re.M | re.S)
    if not m:
        return []
    items = [re.split(r",\s|\s[–-]\s", l.strip(" *-\t"))[0] for l in m.group(1).splitlines()]
    return [i for i in items if 2 < len(i) < 80 and not i.startswith("=")]


def intros(titles):
    """Intro extracts for up to 20 titles in one API call."""
    if not titles:
        return {}
    data = api_get({"action": "query", "prop": "extracts|pageprops", "exintro": 1,
                    "explaintext": 1, "exlimit": "max", "titles": "|".join(titles[:20]),
                    "redirects": 1})
    out = {}
    for p in data.get("query", {}).get("pages", []):
        if p.get("missing") or "disambiguation" in p.get("pageprops", {}):
            continue
        if p.get("extract"):
            out[p["title"]] = p["extract"]
    return out


def cosine_docs(a, b):
    M = tfidf_matrix([a, b])
    return float(M[0] @ M[1])


# --------------------------------------------------------------------------
# Content mining
# --------------------------------------------------------------------------
NUMBER_PATTERNS = [
    r"[$€£¥]\s?\d[\d,.]*\s?(?:trillion|billion|million|thousand)?",
    r"\d[\d,.]*\s?(?:per ?cent|%)",
    r"\d[\d,.]*\s(?:trillion|billion|million|thousand)(?:\s[a-zA-Z]+)?",
    r"\d[\d,.]*\s?(?:GW|TW|MW|TWh|GWh|km|kilometres|kilometers|metres|meters|tonnes|tons|"
    r"species|people|users|languages|countries|workers|jobs)\b",
]


def big_number(sentence):
    m = re.search(r"from\s+[\d.,]+\s?%\s+to\s+([\d.,]+\s?%)", sentence)
    if m:
        return m.group(1).replace(" ", "")
    for pat in NUMBER_PATTERNS:
        m = re.search(pat, sentence, re.I)
        if m:
            value = m.group(0).strip().rstrip(".,")
            value = re.sub(r"\s?per ?cent", "%", value, flags=re.I)
            return value
    return None


def event_year(sentence):
    """The year an event sentence is about (first plausible year)."""
    m = re.match(r"^(?:In|By|At the (?:end|start|beginning) of|During|Around|On|As of)\s+"
                 r"(?:\w+\s+){0,2}?(?:the\s+)?(?:early\s+|late\s+|mid-)?(1\d{3}|20[0-2]\d)\b(?!s)",
                 sentence)
    if m:
        y = int(m.group(1))
        if 1000 <= y <= YEAR_NOW:
            return y
    return None


def strip_leading_date(text):
    return re.sub(r"^(?:in|by|at the (?:end|start|beginning) of|during|around|on|as of)\s+"
                  r"(?:\w+\s+){0,2}?(?:the\s+)?(?:early\s+|late\s+|mid-)?\d{4}(?:\s?[–-]\s?\d{2,4})?,?\s*",
                  "", text, flags=re.I).strip()


CITATION = re.compile(r",\s*(?:1\d{3}|20\d\d)\.?$|^[A-Z][\w.]+ [A-Z][\w.]+, [A-Z][^.]*\b"
                      r"(?:1\d{3}|20\d\d)\b")          # "Author Name, Book Title, 1996"
PRONOUN = re.compile(r"\b(?:he|she|her|his|him|their|they|it|its|this|these)\b", re.I)
JUNK_TERM_WORDS = {"whose", "already", "also", "including", "known", "called", "named", "became",
                   "later", "first", "however", "although", "would", "could", "many", "several",
                   "old", "years", "year", "ago", "one", "two", "ten"}
ENDS_OPEN = re.compile(r"\b(?:with|of|the|a|an|and|or|to|for|in|on|by|from|that|which|as|"
                       r"at|its|their|his|her)$", re.I)
OPENING_CLAUSE = re.compile(r"^(?:following|after|having|being|given|due to)\b", re.I)
CONTEXT = re.compile(r"\b(?:the|this|that) (?:country|company|city|state|nation|region|"
                     r"province|government)\b(?! of)|\b(?:above|below|aforementioned)\b", re.I)


def capitalise(s):
    return s[0].upper() + s[1:] if s else s


# --------------------------------------------------------------------------
# The agent
# --------------------------------------------------------------------------
class PresentationAgent:
    def __init__(self, topic, n_slides=15, theme="ocean", accent=None, max_sources=3,
                 images=True, verbose=True):
        self.topic, self.n_slides, self.theme, self.accent = topic, n_slides, theme, accent
        self.max_sources, self.images = max_sources, images
        self.log = Log(verbose)

    # ---- 1. plan ------------------------------------------------------------
    def plan(self):
        title = find_article(self.topic)
        self.main = fetch_article(title)
        self.name = clean_heading(self.main["title"])
        self.log("PLAN", f"Topic '{self.topic}' -> main article '{self.main['title']}' "
                         f"({len(self.main['text'].split()):,} words).")
        # fixed slides: title, agenda, overview, statement, facts, timeline, related,
        # takeaways, conclusion, sources = 10; the rest of the budget goes to sections
        self.n_sections = max(2, min(8, self.n_slides - 10))
        self.log("PLAN", f"Slide budget {self.n_slides}: up to {self.n_sections} section slides "
                         f"plus overview, facts, timeline, related topics, takeaways and conclusion.")

    # ---- 2. research --------------------------------------------------------
    def research(self):
        main_intro = self.main["text"].split("\n==")[0]
        candidates = see_also(self.main["text"])
        self.log("RESEARCH", f"Found {len(candidates)} 'See also' links in the main article.")
        hits = api_get({"action": "query", "list": "search", "srsearch": self.main["title"],
                        "srlimit": 10})["query"]["search"]
        candidates += [h["title"] for h in hits]
        seen, unique = {self.main["title"].lower()}, []
        for c in candidates:
            if c.lower() not in seen and not c.lower().startswith(("list of", "outline of",
                                                                   "index of", "glossary of")):
                seen.add(c.lower())
                unique.append(c)
        texts = intros(unique[:20])
        scored = sorted(((cosine_docs(main_intro, t), title) for title, t in texts.items()),
                        reverse=True)
        self.sources = [self.main]
        for score, title in scored:
            if len(self.sources) > self.max_sources:
                break
            if score >= 0.75:
                self.log("RESEARCH", f"Rejected '{title}': near-duplicate of the main article "
                                     f"(similarity {score:.2f}).")
                continue
            if score < 0.08:
                break
            art = fetch_article(title, image_px=600)
            if len(art["text"].split()) < 300:
                self.log("RESEARCH", f"Rejected '{title}': too short.")
                continue
            art["relevance"] = score
            self.sources.append(art)
            self.log("RESEARCH", f"Added source '{title}' (relevance {score:.2f}, "
                                 f"{len(art['text'].split()):,} words).")
        rejected = [t for s, t in scored if s < 0.08][:3]
        if rejected:
            self.log("RESEARCH", f"Rejected as off-topic: {', '.join(rejected)}.")
        self.log("RESEARCH", f"Research set: {len(self.sources)} sources, "
                             f"{sum(len(s['text'].split()) for s in self.sources):,} words in total.")

    # ---- 3. analyse ---------------------------------------------------------
    def analyse(self):
        self.sents, self.meta = [], []           # meta: (source, section, subsection)
        self.structure = []
        for si, src in enumerate(self.sources):
            secs = parse_detailed(src["text"])
            if si == 0:
                self.structure = secs
            for ki, sec in enumerate(secs):
                if sec["title"].lower() in SKIP or sec["title"].lower().startswith("list of"):
                    continue
                parts = [(None, sec["text"])] + [(j, s["text"]) for j, s in enumerate(sec["subs"])]
                for sub, text in parts:
                    if is_list(text):
                        continue
                    for sent in split_sentences(prose(text)):
                        if good_sentence(sent) and not CITATION.search(sent):
                            self.sents.append(sent)
                            self.meta.append((si, ki, sub))
        self.M = tfidf_matrix(self.sents)
        rank = textrank(self.M)
        main_idx = [i for i, m in enumerate(self.meta) if m[0] == 0]
        centroid = self.M[main_idx].mean(0)
        centroid /= np.linalg.norm(centroid) or 1
        self.relevance = self.M @ centroid
        readable = np.array([0.35 if DANGLING.match(s) else (0.75 if len(s.split()) > 30 else 1.0)
                             for s in self.sents])
        self.score = (0.6 * rank + 0.4 * self.relevance / max(self.relevance.max(), 1e-9)) * readable
        self.log("ANALYSE", f"{len(self.sents):,} usable sentences ranked with TextRank "
                            f"+ relevance to the topic.")
        self.facts = self._facts()
        self.events = self._timeline()
        self.log("ANALYSE", f"Mined {len(self.facts)} facts & figures and {len(self.events)} "
                            f"dated events for the timeline.")

    def _facts(self, k=4):
        cands = []
        order = sorted(range(len(self.sents)),
                       key=lambda i: -self.score[i] * (1.0 if self.meta[i][0] == 0 else 0.6))
        for i in order:
            s = self.sents[i]
            num = big_number(s)
            if not num or self.relevance[i] < 0.08 or DANGLING.match(s) or CONTEXT.search(s):
                continue
            caption = to_bullet(s, 26)
            if len(caption.split()) < 6 or self._fragment(i, 26):
                continue
            if big_number(caption) != num:         # the figure must survive compression
                continue
            cands.append((i, num, caption))
            if len(cands) >= 30:
                break
        picked, numbers = [], set()
        for i, num, cap in cands:
            if num in numbers or any(float(self.M[i] @ self.M[j]) > 0.4 for j, _, _ in picked):
                continue
            picked.append((i, num, cap))
            numbers.add(num)
            if len(picked) == k:
                break
        return [{"value": n, "caption": c, "source": self.sources[self.meta[i][0]]["title"]}
                for i, n, c in picked]

    def _timeline(self, k=6):
        events = {}
        for i in np.argsort(-self.score):
            if self.meta[i][0] != 0 or self.relevance[i] < 0.05:
                continue
            y = event_year(self.sents[i])
            if y is None or y in events:
                continue
            whole = strip_leading_date(self.sents[i]).rstrip(".")
            if len(whole.split()) > 24:            # timeline events stay whole sentences
                continue
            text = capitalise(whole)
            if ("…" in text or len(text.split()) < 5 or DANGLING.match(text)
                    or CONTEXT.search(text) or SUBORDINATE.match(text)):
                continue
            events[y] = text
            if len(events) >= 12:
                break
        years = sorted(events)
        if len(years) > k:                       # keep the spread: first, last and evenly between
            idx = np.linspace(0, len(years) - 1, k).round().astype(int)
            years = [years[j] for j in sorted(set(idx))]
        return [{"year": y, "text": events[y]} for y in years]

    # ---- helpers for organising --------------------------------------------
    def _best(self, pool, k, used, max_words=24):
        pool = [i for i in pool if not DANGLING.match(self.sents[i])]
        ranked = mmr_pick(pool, self.M, self.score, k + 6)
        ok = [i for i in ranked if to_bullet(self.sents[i], max_words) not in used
              and not self._fragment(i, max_words)]
        whole = [i for i in ok if "…" not in to_bullet(self.sents[i], max_words)]
        clipped = [i for i in ok if i not in whole]
        chosen = (whole + clipped)[:k]
        return sorted(chosen, key=ranked.index)

    def _fragment(self, i, max_words=24):
        """A bullet that compression cut down to a stub (e.g. 'In 2018, the firm, X')."""
        b = to_bullet(self.sents[i], max_words)
        n, full = len(b.split()), len(self.sents[i].split())
        return (n < 5 or (n < 10 and full > 2 * n) or bool(ENDS_OPEN.search(b))
                or (n < full and bool(SUBORDINATE.match(b) or OPENING_CLAUSE.match(b))))

    def _pool(self, src, sec, sub="any"):
        return [i for i, m in enumerate(self.meta)
                if m[0] == src and m[1] == sec and (sub == "any" or m[2] == sub)]

    # ---- 4. organise --------------------------------------------------------
    def organise(self):
        used, slides = set(), []
        name = self.name

        def add_bullets(idx):
            items = [to_bullet(self.sents[i]) for i in idx]
            used.update(items)
            return items, " ".join(self.sents[i] for i in idx)

        first = next((s for s in split_sentences(self.structure[0]["text"]) if good_sentence(s)), "")
        statement = to_bullet(first, 34) if first else ""
        used.add(statement)
        used.add(to_bullet(first))
        intro_idx = self._best(self._pool(0, 0), 4, used)
        items, notes = add_bullets(intro_idx)
        desc = self.main["description"]
        q = "Who was" if re.search(r"\(\s*\d{3,4}\s*[–-]\s*\d{3,4}\s*\)", desc) else "What is"
        slides.append({"layout": "bullets_image", "title": f"{q} {name}?", "kicker": "Overview",
                       "items": items, "notes": notes})
        if statement:
            slides.append({"layout": "statement", "title": f"{name} in one sentence",
                           "text": statement, "notes": first})

        # section slides from the main article, chosen by importance, kept in order
        cands = []
        for ki, sec in enumerate(self.structure[1:], start=1):
            if sec["title"].lower() in SKIP:
                continue
            pool = self._pool(0, ki)
            if len(pool) >= 3:
                top = sorted((self.score[i] for i in pool), reverse=True)[:3]
                cands.append((float(np.mean(top)) + 0.05 * math.log(len(pool)), ki))
        chosen = sorted(k for _, k in sorted(cands, reverse=True)[:self.n_sections])
        sections = []
        for ki in chosen:
            sec = self.structure[ki]
            title = clean_heading(sec["title"])
            subs = [(j, s) for j, s in enumerate(sec["subs"]) if len(self._pool(0, ki, j)) >= 3]
            if len(subs) >= 2:
                best2 = sorted(subs, key=lambda t: -np.mean(sorted(
                    (self.score[i] for i in self._pool(0, ki, t[0])), reverse=True)[:2]))[:2]
                best2.sort()
                cols = []
                for j, s in best2:
                    items, notes = add_bullets(self._best(self._pool(0, ki, j), 3, used, 20))
                    cols.append((clean_heading(s["title"]), items, notes))
                slides.append({"layout": "two_column", "title": title, "kicker": "Section",
                               "left": cols[0][:2], "right": cols[1][:2],
                               "notes": cols[0][2] + " " + cols[1][2]})
            else:
                items, notes = add_bullets(self._best(self._pool(0, ki), 4, used))
                slides.append({"layout": "bullets", "title": title, "kicker": "Section",
                               "items": items, "notes": notes})
            sections.append(title)

        if len(self.facts) >= 3:
            slides.append({"layout": "stats", "title": "Facts & figures", "facts": self.facts})
        if len(self.events) >= 4:
            slides.append({"layout": "timeline", "title": "Timeline", "events": self.events})

        related = []
        for si, src in enumerate(self.sources[1:], start=1):
            idx = self._best([i for i, m in enumerate(self.meta) if m[0] == si and m[1] == 0], 1,
                             used, 22)
            if idx:
                related.append((clean_heading(src["title"]), to_bullet(self.sents[idx[0]], 22)))
                used.add(related[-1][1])
        if len(related) >= 2:
            slides.append({"layout": "cards", "title": "Related topics", "kicker": "Beyond the topic",
                           "cards": related[:4]})

        used.update(f["caption"] for f in self.facts)
        topic_words = set(words_of(self.main["title"]))

        def takeaway_ok(i):
            b = to_bullet(self.sents[i], 20)
            if (self.meta[i][0] != 0 or "…" in b or len(b.split()) < 8 or SUBORDINATE.match(b)
                    or CONTEXT.search(b) or PRONOUN.search(b) or self._fragment(i, 20)
                    or self.relevance[i] < 0.12):
                return False
            v = tfidf_matrix(list(used) + [b])
            return float((v[:-1] @ v[-1]).max()) <= 0.5

        take = []                       # one point from each main section, in deck order
        for ki in chosen:
            pool = [i for i in self._pool(0, ki) if takeaway_ok(i)]
            pool.sort(key=lambda i: -self.score[i] * (1.3 if topic_words & set(
                words_of(self.sents[i])) else 1.0))
            if pool:
                take.append(to_bullet(self.sents[pool[0]], 20))
                used.add(take[-1])
            if len(take) == 4:
                break
        if len(take) < 3:
            fill = [i for i in np.argsort(-self.score)[:400] if takeaway_ok(i)]
            take += [to_bullet(self.sents[i], 20) for i in self._best(fill, 3 - len(take), used, 20)]
        main_prose = " ".join(self.sents[i] for i, m in enumerate(self.meta) if m[0] == 0)
        terms = [t for t in key_terms(main_prose, topic_words, k=10)
                 if not set(t.lower().split()) & JUNK_TERM_WORDS][:6]
        slides.append({"layout": "takeaways", "title": "Key takeaways", "cards": take,
                       "terms": terms[:6]})
        slides.append({"layout": "conclusion", "title": name,
                       "text": f"{name}: {', '.join(sections[:4]).lower()} and more."
                       if sections else name})
        self.slides, self.sections, self.chosen = slides, sections, chosen
        if len(self.facts) < 3:
            self.log("ORGANISE", "Skipped the facts & figures slide: too few reliable numbers.")
        if len(self.events) < 4:
            self.log("ORGANISE", "Skipped the timeline: too few dated events.")
        self.log("ORGANISE", f"Draft deck: {len(slides) + 3} slides "
                             f"({', '.join(s['layout'] for s in slides)}).")

    # ---- 5. review ----------------------------------------------------------
    def review(self):
        fixes = 0
        seen = []
        for s in list(self.slides):
            texts = s.get("items") or [c if isinstance(c, str) else c[1] for c in s.get("cards", [])]
            if s["layout"] == "two_column":
                texts = s["left"][1] + s["right"][1]
            if s["layout"] == "statement":
                seen.append(s["text"])
            seen += [f["caption"] for f in s.get("facts", [])] + [e["text"] for e in s.get("events", [])]
            # 1) duplicate points across slides
            for t in list(texts):
                if seen:
                    M = tfidf_matrix([t] + seen)
                    if float((M[1:] @ M[0]).max()) > 0.8:
                        self._remove(s, t)
                        fixes += 1
                        self.log("REVIEW", f"Removed a near-duplicate point on '{s['title']}'.")
                        continue
                seen.append(t)
            # 2) over-long or context-dependent bullets
            for t in list(s.get("items", [])):
                if len(t.split()) > 26 or DANGLING.match(t):
                    self._remove(s, t)
                    fixes += 1
                    self.log("REVIEW", f"Dropped a weak bullet on '{s['title']}' "
                                       f"('{' '.join(t.split()[:6])}...').")
            # 3) thin slides
            n = len(s.get("items", s.get("cards", s.get("facts", s.get("events", [1, 1, 1])))))
            if s["layout"] == "two_column":
                n = min(len(s["left"][1]), len(s["right"][1]))
            if s["layout"] in ("bullets", "bullets_image", "two_column", "cards") and n < 2:
                self.slides.remove(s)
                fixes += 1
                self.log("REVIEW", f"Removed thin slide '{s['title']}' (fewer than 2 points).")
        # 4) under budget? split rich sections: give unused sub-sections their own slide
        added = 0
        while len(self.slides) + 3 < self.n_slides:
            extra = self._extra_subsection()
            if not extra:
                break
            pos, slide = extra
            self.slides.insert(pos, slide)
            added += 1
            self.log("REPAIR", f"Deck under budget: added a slide for sub-section "
                               f"'{slide['title']}'.")
        fixes += added
        # 5) timeline order and section list for the agenda
        for s in self.slides:
            if s["layout"] == "timeline":
                years = [e["year"] for e in s["events"]]
                assert years == sorted(years), "timeline out of order"
        self.sections = [s["title"] for s in self.slides
                         if s.get("kicker") == "Section" and "parent" not in s]
        self.log("REVIEW", f"Self-check complete: {fixes} issue(s) fixed; "
                           f"{len(self.slides) + 3} slides pass all checks.")

    def _extra_subsection(self):
        used = {t for s in self.slides for t in s.get("items", [])}
        used |= {t for s in self.slides if s["layout"] == "two_column"
                 for t in s["left"][1] + s["right"][1]}
        titled = {s["title"] for s in self.slides}
        titled |= {s[side][0] for s in self.slides if s["layout"] == "two_column"
                   for side in ("left", "right")}
        best = None
        for ki in self.chosen:
            for j, sub in enumerate(self.structure[ki]["subs"]):
                name = clean_heading(sub["title"])
                pool = self._pool(0, ki, j)
                if name in titled or len(pool) < 4:
                    continue
                strength = float(np.mean(sorted((self.score[i] for i in pool), reverse=True)[:3]))
                if not best or strength > best[0]:
                    best = (strength, ki, j, name)
        if not best:
            return None
        _, ki, j, name = best
        idx = self._best(self._pool(0, ki, j), 4, used)
        if len(idx) < 3:
            self.structure[ki]["subs"][j]["title"] += " "        # don't try it again
            return None
        parent = clean_heading(self.structure[ki]["title"])
        # after the parent slide and any earlier sub-sections, so the article's order is kept
        pos = max(k for k, s in enumerate(self.slides)
                  if s["title"] == parent or (s.get("parent") == parent and s["sub"] < j)) + 1
        return pos, {"layout": "bullets", "title": name, "kicker": "Section", "parent": parent,
                     "sub": j,
                     "items": [to_bullet(self.sents[i]) for i in idx],
                     "notes": " ".join(self.sents[i] for i in idx)}

    @staticmethod
    def _remove(slide, text):
        if slide["layout"] == "two_column":
            for side in ("left", "right"):
                if text in slide[side][1]:
                    slide[side][1].remove(text)
        elif "items" in slide and text in slide["items"]:
            slide["items"].remove(text)
        elif "cards" in slide:
            slide["cards"] = [c for c in slide["cards"]
                              if (c if isinstance(c, str) else c[1]) != text]

    # ---- 6. build -----------------------------------------------------------
    def build(self, out=None):
        deck = AgentDeck(self.theme, self.name, self.accent)
        image = download_image(self.main["image"]) if self.images else None
        deck.title_slide(self.name, self.main["description"] or f"An overview of {self.name}", image)
        deck.agenda_slide(self.sections + ["Key takeaways"])
        n = 0
        for s in self.slides:
            lay = s["layout"]
            if lay == "bullets_image":
                deck.content_slide(s["title"], s["items"], s["notes"], s["kicker"], image)
            elif lay == "bullets" and s.get("parent"):            # a sub-section added in repair
                deck.content_slide(s["title"], s["items"], s["notes"], f"Section {n} · {s['parent']}")
            elif lay == "bullets":
                n += 1
                deck.content_slide(s["title"], s["items"], s["notes"], f"Section {n}")
            elif lay == "two_column":
                n += 1
                deck.two_column_slide(s["title"], s["left"], s["right"], s["notes"], f"Section {n}")
            elif lay == "statement":
                deck.statement_slide(s["title"], s["text"], s["notes"])
            elif lay == "stats":
                deck.stats_slide(s["title"], s["facts"])
            elif lay == "timeline":
                deck.timeline_slide(s["title"], s["events"])
            elif lay == "cards":
                deck.cards_slide(s["title"], s["cards"], s.get("kicker"))
            elif lay == "takeaways":
                deck.takeaways_slide(s["title"], s["cards"], s["terms"])
            elif lay == "conclusion":
                deck.conclusion_slide(s["text"])
        deck.sources_slide_multi(self.sources, image is not None)
        safe = re.sub(r"[^A-Za-z0-9]+", "_", self.name).strip("_")
        out = Path(out) if out else OUT_DIR / f"{safe}.pptx"
        deck.save(out)
        log_path = out.with_suffix(".agent_log.md")
        self.log("BUILD", f"Exported {deck.count} slides to {out.name} with the '"
                          f"{self.accent or self.theme}' theme; agent log saved to {log_path.name}.")
        log_path.write_text(self.log.markdown(self.topic), encoding="utf-8")
        return out, deck.count

    def run(self, out=None):
        self.plan()
        self.research()
        self.analyse()
        self.organise()
        self.review()
        return self.build(out)


# --------------------------------------------------------------------------
# Custom slide layouts
# --------------------------------------------------------------------------
class AgentDeck(Deck):
    @staticmethod
    def lines_needed(text, width_in, size_pt):
        """Slightly more cautious than the base estimate, so narrow columns never overlap."""
        chars_per_line = max(10, int(width_in * 72 / (size_pt * 0.51)))
        return sum(max(1, math.ceil(len(part) / chars_per_line)) for part in text.split("\n"))

    def __init__(self, theme, topic_label, accent=None):
        super().__init__(theme, topic_label)
        if accent:                                    # custom brand colour
            a = accent.lstrip("#")
            self.c["accent"] = self.rgb(a)
            r, g, b = (int(a[i:i + 2], 16) for i in (0, 2, 4))
            self.c["primary"] = self.rgb("%02X%02X%02X" % (r * 2 // 5, g * 2 // 5, b * 2 // 5))
            self.c["soft"] = self.rgb("%02X%02X%02X" % tuple(255 - (255 - v) // 9 for v in (r, g, b)))

    def statement_slide(self, title, text, notes=""):
        s = self.new_slide(notes)
        self.box(s, 0, 0, self.W, self.H, self.c["soft"])
        self.text(s, 0.9, 0.9, 11, 0.5, title.upper(), 14, self.c["accent"], bold=True)
        self.text(s, 0.8, 1.2, 1.2, 1.4, "“", 120, self.c["accent"], bold=True, font="Georgia")
        size = 34 if len(text) < 140 else 28 if len(text) < 220 else 24
        self.text(s, 1.6, 2.3, 10.4, 3.8, text, size, self.c["primary"], bold=True, anchor="middle")
        self.footer(s)

    def two_column_slide(self, title, left, right, notes, kicker):
        s = self.new_slide(notes)
        self.header(s, title, kicker)
        for x, (sub, items) in ((0.9, left), (6.95, right)):
            self.box(s, x, 1.95, 5.5, 0.55, self.c["soft"])
            self.text(s, x + 0.2, 2.0, 5.1, 0.45, sub, 18, self.c["primary"], bold=True,
                      anchor="middle")
            self.bullets(s, items, x + 0.1, 2.75, 5.3, 3.95, size=18)
        self.box(s, 6.62, 2.0, 0.02, 4.6, self.c["soft"])
        self.footer(s)

    def stats_slide(self, title, facts):
        s = self.new_slide("Facts and figures: " + " ".join(f["caption"] for f in facts))
        self.header(s, title, "By the numbers")
        n = len(facts)
        w = (self.W - 1.8 - 0.3 * (n - 1)) / n
        for k, f in enumerate(facts):
            x = 0.9 + k * (w + 0.3)
            self.box(s, x, 2.0, w, 4.55, self.c["soft"], shape=5)
            size = 40 if len(f["value"]) <= 7 else 30 if len(f["value"]) <= 12 else 24
            self.text(s, x + 0.25, 2.3, w - 0.5, 1.3, f["value"], size, self.c["accent"], bold=True,
                      anchor="middle")
            self.box(s, x + 0.25, 3.7, 0.8, 0.05, self.c["accent"])
            cap = f["caption"]
            csize = next(z for z in (18, 17, 16, 15, 14, 13)
                         if self.lines_needed(cap, w - 0.5, z) * z * 1.25 / 72 <= 2.4 or z == 13)
            self.text(s, x + 0.25, 3.9, w - 0.5, 2.5, cap, csize, self.c["text"])
        self.footer(s)

    def timeline_slide(self, title, events):
        s = self.new_slide("Timeline: " + " ".join(f"{e['year']}: {e['text']}" for e in events))
        self.header(s, title, "Over time")
        n = len(events)
        x0, x1, y = 1.2, self.W - 1.2, 4.0
        self.box(s, x0, y - 0.03, x1 - x0, 0.06, self.c["accent"])
        step = (x1 - x0) / max(n - 1, 1)
        w = min(2.6, step * 1.9)
        for k, e in enumerate(events):
            cx = x0 + k * step
            self.box(s, cx - 0.16, y - 0.16, 0.32, 0.32, self.c["accent"], shape=9)
            up = k % 2 == 0
            lx = min(max(cx - w / 2, 0.5), self.W - 0.5 - w)       # keep labels on the slide
            self.text(s, lx, (y - 1.05) if up else (y + 0.35), w, 0.5, str(e["year"]),
                      22, self.c["primary"], bold=True, align="center",
                      anchor="bottom" if up else "top")
            size = 13 if self.lines_needed(e["text"], w, 13) <= 5 else 12
            self.text(s, lx, (y - 2.55) if up else (y + 0.9), w, 1.45, e["text"], size,
                      self.c["text"], align="center", anchor="bottom" if up else "top")
        self.footer(s)

    def cards_slide(self, title, cards, kicker=None):
        s = self.new_slide(" ".join(f"{h}: {t}" for h, t in cards))
        self.header(s, title, kicker)
        n = len(cards)
        w = (self.W - 1.8 - 0.3 * (n - 1)) / n
        for k, (head, body) in enumerate(cards):
            x = 0.9 + k * (w + 0.3)
            self.box(s, x, 2.0, w, 4.55, self.c["soft"], shape=5)
            self.box(s, x, 2.0, w, 0.12, self.c["accent"])
            self.text(s, x + 0.3, 2.35, w - 0.6, 0.9, head, 20, self.c["primary"], bold=True)
            size = next(z for z in (19, 18, 17, 16, 15)
                        if self.lines_needed(body, w - 0.6, z) * z * 1.25 / 72 <= 3.0 or z == 15)
            self.text(s, x + 0.3, 3.3, w - 0.6, 3.1, body, size, self.c["text"])
        self.footer(s)

    def takeaways_slide(self, title, points, terms):
        s = self.new_slide("Key takeaways: " + " ".join(points))
        self.header(s, title, "Summary")
        gap = 1.15 if len(points) <= 3 else 1.1
        for k, p in enumerate(points):
            y = 2.0 + k * gap
            circ = self.box(s, 0.9, y, 0.7, 0.7, self.c["accent"], shape=9)
            circ.text_frame.text = str(k + 1)
            self.style_shape_text(circ, 20, self.rgb("FFFFFF"))
            size = 18 if self.lines_needed(p, 7.0, 18) <= 2 else 16
            self.text(s, 1.85, y - 0.05, 7.0, 1.0, p, size, self.c["text"], anchor="middle")
        if terms:
            self.box(s, 9.3, 1.95, 3.4, 4.6, self.c["soft"], shape=5)
            self.text(s, 9.55, 2.1, 3.0, 0.4, "Key terms", 16, self.c["accent"], bold=True)
            for k, t in enumerate(terms):
                pill = self.box(s, 9.55, 2.65 + k * 0.62, 2.9, 0.46, self.rgb("FFFFFF"), shape=5)
                pill.text_frame.text = t
                self.style_shape_text(pill, 12, self.c["primary"])
        self.footer(s)

    def conclusion_slide(self, text):
        s = self.new_slide("Conclusion. " + text)
        self.box(s, 0, 0, self.W, self.H, self.c["primary"])
        self.text(s, 0.9, 1.7, 11.5, 1.0, "Thank you", 54, self.rgb("FFFFFF"), bold=True)
        self.box(s, 0.9, 2.95, 1.6, 0.08, self.c["accent"])
        self.text(s, 0.9, 3.3, 11.5, 1.6, text, 22, self.rgb("DDE6EE"))
        self.text(s, 0.9, 5.4, 11.5, 0.6, "Questions?", 28, self.c["accent"], bold=True)

    def sources_slide_multi(self, sources, used_image):
        s = self.new_slide()
        self.header(s, "Sources")
        lines = [f"Wikipedia contributors, \"{src['title']}\", Wikipedia, The Free Encyclopedia. "
                 f"{src['url']}" for src in sources]
        lines.append(f"Retrieved {dt.date.today():%d %B %Y}. Text adapted under CC BY-SA 4.0.")
        if used_image:
            lines.append("Images: lead images from Wikimedia Commons; see each file page for its "
                         "author and licence.")
        lines.append("Researched, organised and checked automatically by an NLP agent "
                     "(TextRank ranking, keyword extraction).")
        self.bullets(s, lines, 0.9, 2.0, self.W - 1.8, 4.7, size=15)
        self.footer(s)


def main():
    if hasattr(sys.stdout, "reconfigure"):              # Windows consoles: names like "Joliot-Curie"
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Autonomous agent that researches a topic and builds a deck")
    p.add_argument("topic", nargs="*")
    p.add_argument("--slides", type=int, default=15, help="target number of slides (12-18)")
    p.add_argument("--theme", choices=list(THEMES), default="ocean")
    p.add_argument("--accent", help="custom accent colour, e.g. C9A227")
    p.add_argument("--sources", type=int, default=3, help="extra related sources to research (0-5)")
    p.add_argument("--no-images", action="store_true")
    p.add_argument("-o", "--output", help="output .pptx path")
    args = p.parse_args()
    topic = " ".join(args.topic).strip() or input("Presentation topic: ").strip()
    if not topic:
        sys.exit("Please give a topic.")
    if args.accent and not re.fullmatch(r"#?[0-9A-Fa-f]{6}", args.accent):
        sys.exit("--accent must be a hex colour like C9A227")
    agent = PresentationAgent(topic, min(max(args.slides, 12), 18), args.theme, args.accent,
                              min(max(args.sources, 0), 5), images=not args.no_images)
    out, count = agent.run(args.output)
    print(f"\nDone: {count} slides -> {out}")


if __name__ == "__main__":
    main()
