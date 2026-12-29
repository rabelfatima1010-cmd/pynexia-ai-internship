"""
AI-Driven Resume Personality Analyzer - core engine.

    resume (PDF / DOCX / TXT)
        -> read + anonymise (name, e-mail, phone, links removed)
        -> linguistic features (word-category frequencies, action verbs,
           quantified achievements, career structure, pronouns, style)
        -> ML model (TF-IDF n-grams + engineered features -> Ridge regression,
           one output per Big-5 trait)
        -> Big-5 percentiles + the evidence behind each score
        -> hiring insights: role fit, team-culture fit, strengths, watch-outs
           and interview questions.

The model is trained on a synthetic labelled corpus (synthetic_resumes.py);
train_model.py trains, evaluates and saves it. Scores are a screening aid
to start a conversation, not a psychological assessment.
"""
import io
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

from synthetic_resumes import TRAITS, SHORT

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "personality_model.joblib"

# --------------------------------------------------------------------------
# Reading and anonymising
# --------------------------------------------------------------------------
def read_resume(filename, data):
    """File bytes -> plain text (PDF, Word .docx or text)."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts)
    return data.decode("utf-8", errors="ignore")


def candidate_name(text):
    first = next((l.strip() for l in text.splitlines() if l.strip()), "")
    if 2 <= len(first.split()) <= 4 and not re.search(r"[@\d|:,]", first):
        if not re.match(r"(?i)(summary|profile|resume|curriculum|experience)\b", first):
            return first
    return ""


def anonymise(text):
    """Remove details that say nothing about personality but could bias a
    model or a reader: name line, e-mail, phone numbers, links, addresses."""
    name = candidate_name(text)
    if name:
        text = text.replace(name, " ", 1)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " ", text)
    text = re.sub(r"(?i)\b(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S*", " ", text)
    text = re.sub(r"\+?\(?\d[\d\s().-]{8,}\d", " ", text)
    text = re.sub(r"(?im)^\s*(?:address|phone|email|e-mail|mobile|dob|date of birth|gender|"
                  r"nationality|marital status|religion)\s*:.*$", " ", text)
    return text


# --------------------------------------------------------------------------
# Linguistic features
# --------------------------------------------------------------------------
# Word categories (LIWC-style). Stems end with '*'.
LEXICON = {
    "novelty": "new novel innovat* creativ* creative idea* explor* experiment* prototyp* research* "
               "invent* curious curiosity imaginat* original reimagin* moderni* alternativ* emerging "
               "learn* self-taught taught design-thinking unconventional fresh insight* discover* "
               "pioneer* concept* vision* artistic art arts music poetry philosophy",
    "order": "plan planned planning schedul* deadline* on-time ahead checklist* document* organi?ed "
             "organi?ation structured systematic* precis* accura* thorough* detail* meticulous* "
             "audit* standardi?* procedur* prioriti?* milestone* goal* tracked tracking punctual "
             "methodical disciplined reliable consistent* compliance accountable",
    "social": "led lead leader* leadership presented present* pitch* hosted host* spoke speak* "
              "network* event* workshop* stakeholder* client* persuad* represent* conference* "
              "outgoing energetic enthusias* communicator* public meetup* rallied negotiat* "
              "toastmasters team-building audience* charismatic",
    "solitary": "independent* solo alone remote* quiet* behind-the-scenes individual* own "
                "back-office reserved reflective solitary self-directed",
    "prosocial": "mentor* coach* help* support* collaborat* together volunteer* empath* listen* "
                 "inclusive friendly shar* partner* train* caring care charity community "
                 "kind* patient* encourag* cooperat* teamwork",
    "competitive": "competitive compet* aggressive* challeng* pushed firm* insist* outperform* "
                   "won win winning ranked rank tough unpopular direct results-driven beat "
                   "demanding dominat* tough-minded",
    "calm": "calm* composure composed steady resilien* confident* confidence positive crisis "
            "recover* balanc* stable stability even-tempered relaxed",
    "stress": "stress* anxious anxiety worr* struggl* overwhelm* frustrat* difficult tense "
              "nervous afraid fear* upset panic* burnout exhausted",
    "tentative": "tried try trying attempt* hopefully somewhat maybe perhaps hoped might "
                 "possibly fairly",
    "vague": "various stuff etc things thing ad-hoc involved responsible misc miscellaneous",
    "achievement": "achiev* deliver* improv* increas* reduc* sav* award* exceed* grew grow* "
                   "launch* success* accomplish* boost*",
}
PHRASES = {  # multi-word cues mapped onto the categories above
    "order": ["on time", "ahead of schedule", "zero missed", "step by step", "to-do"],
    "social": ["team of", "public speaking", "social event", "trade fair", "trade fairs"],
    "solitary": ["behind the scenes", "on my own", "minimal supervision", "back office"],
    "prosocial": ["helped teammates", "shared credit", "new hires", "team member"],
    "competitive": ["pushed back", "individual targets", "unpopular calls", "my own approach"],
    "calm": ["under pressure", "with composure", "without escalation"],
    "stress": ["very stressful", "at times"],
    "vague": ["when needed", "as needed", "among other things", "as things came up",
              "helped with", "responsible for", "worked on", "ad hoc", "and stuff"],
}


def _compile(words):
    parts = []
    for w in words.split():
        w = re.escape(w).replace(r"\?", "[sz]").replace(r"\*", r"\w*").replace(r"\-", r"[- ]")
        parts.append(w)
    return re.compile(r"(?<![a-z])(?:" + "|".join(parts) + r")(?![a-z])")


LEX_RE = {k: _compile(v) for k, v in LEXICON.items()}
PHRASE_RE = {k: re.compile(r"\b(?:" + "|".join(re.escape(p) for p in v) + r")\b") for k, v in PHRASES.items()}

ACTION_VERBS = set("""achieved administered advised analysed analyzed architected audited automated
built championed coached collaborated completed conducted consolidated coordinated created cut
debugged decreased delivered deployed designed developed devised directed documented doubled drove
engineered established evaluated exceeded executed expanded facilitated founded generated grew guided
handled hosted identified implemented improved increased initiated innovated installed introduced
invented launched led maintained managed mentored migrated modernised modernized monitored
negotiated optimised optimized organised organized oversaw partnered pioneered pitched planned
presented prioritised prioritized produced programmed proposed prototyped published raised
re-designed rebuilt recruited redesigned reduced refactored researched resolved restructured
revamped saved scaled secured simplified spearheaded standardised standardized streamlined
strengthened supervised supported taught tested trained transformed tripled tracked upgraded
volunteered won wrote""".split())
WEAK_OPENERS = re.compile(r"(?i)^(?:helped|assisted|worked|was|did|took part|responsible|involved|"
                          r"tried|attempted|handled|participated|duties included)\b")

INTEREST_CUES = {
    "interests_open": r"paint|art\b|music|piano|guitar|poetry|philosophy|photograph|travel|languages?|"
                      r"japanese|french|chinese|museum|writing|theatre|film",
    "interests_social": r"football|cricket team|basketball|team sports?|toastmasters|public speaking|"
                        r"drama|dance|dancing|salsa|organising|organizing|club|events",
    "interests_caring": r"volunteer|charity|tutoring|fundrais|shelter|community|mentoring|ngo",
    "interests_solitary": r"reading|chess|solo|puzzle|jigsaw|gaming|knitting",
}

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
                                      "oct", "nov", "dec"])}
DATE_RANGE = re.compile(
    r"(?i)\b(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?((?:19|20)\d{2})\s*"
    r"(?:-|–|—|to)\s*(?:(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?"
    r"((?:19|20)\d{2})|(present|current|now|date))")

BULLET = re.compile(r"^\s*(?:[-*•–▪●◦]|\d+[.)])\s+(.*\S)")

FEATURE_INFO = {  # name -> readable label for explanations and the dashboard
    "novelty": "novelty & learning words", "order": "planning & detail words",
    "social": "social & leadership words", "solitary": "independent-work words",
    "prosocial": "helping & teamwork words", "competitive": "competitive words",
    "calm": "calm & resilience words", "stress": "stress & negative-emotion words",
    "tentative": "tentative / hedging words", "vague": "vague words",
    "achievement": "achievement words",
    "action_verb_ratio": "bullets opening with a strong action verb",
    "weak_opener_ratio": "bullets opening weakly (helped, worked on ...)",
    "quantified_ratio": "bullets with measurable results",
    "n_roles": "roles", "avg_tenure": "average years per role",
    "short_stints": "roles shorter than a year", "career_gaps": "gaps between roles",
    "experience_years": "years of experience",
    "i_rate": "'I / my' per 100 words", "we_rate": "'we / our' per 100 words",
    "lexical_diversity": "vocabulary variety", "avg_bullet_words": "words per bullet",
    "lowercase_bullets": "bullets starting in lower case",
    "punctuation_consistency": "consistent bullet punctuation",
    "domains": "different career fields",
    "interests_open": "creative / cultural interests", "interests_social": "group / social interests",
    "interests_caring": "volunteering interests", "interests_solitary": "solitary interests",
    "log_words": "resume length",
}
FEATURE_NAMES = list(FEATURE_INFO)

FIELD_WORDS = {  # rough career-field detection for the 'domains' feature
    "software": r"software|developer|engineer|devops|frontend|backend|full-stack|programmer",
    "data": r"data (?:analyst|scientist)|machine learning|bi developer|analytics",
    "marketing": r"marketing|brand|content|social media|seo",
    "finance": r"account|financ|audit|credit analyst|tax",
    "health": r"nurse|clinical|pharmac|physio|lab tech|patient",
    "education": r"teacher|lecturer|curriculum|teaching|academic",
    "design": r"designer|ux|ui\b|graphic",
    "operations": r"operations|supply chain|logistics|procurement|office manager",
}


MONTH_WORD = re.compile(r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b\.?")


def content_text(text):
    """Text for the word (TF-IDF) model: drops job-header lines (title |
    company | dates), section headings and month names, so the model learns
    from how people describe their work - not from employer names or dates."""
    keep = []
    for line in text.splitlines():
        s = line.strip()
        if not s or DATE_RANGE.search(s) or (s.isupper() and len(s.split()) <= 4):
            continue
        keep.append(MONTH_WORD.sub(" ", s))
    return "\n".join(keep)


def tokens(text):
    return re.findall(r"[a-z][a-z'-]*", text.lower())


def _ym(month, year):
    return int(year) + (MONTHS[month[:3].lower()] if month else 0) / 12


def career(text):
    """Role date ranges -> count, average tenure, short stints, gaps."""
    spans = []
    now = date.today().year + (date.today().month - 1) / 12
    for m1, y1, m2, y2, open_end in DATE_RANGE.findall(text):
        start = _ym(m1, y1)
        end = now if open_end else _ym(m2, y2) + (1 / 12 if m2 else 0.99)  # end month included
        if start <= end <= now + 1 and end - start < 45:
            spans.append((start, end))
    if not spans:
        return {"n_roles": 0, "avg_tenure": 0, "short_stints": 0, "career_gaps": 0,
                "experience_years": 0}
    spans.sort()
    gaps = sum(1 for (s0, e0), (s1, _) in zip(spans, spans[1:]) if s1 - e0 > 0.34)
    tenures = [e - s for s, e in spans]
    total = max(e for _, e in spans) - min(s for s, _ in spans)
    return {"n_roles": len(spans), "avg_tenure": float(np.mean(tenures)),
            "short_stints": sum(t < 0.95 for t in tenures), "career_gaps": gaps,
            "experience_years": float(total)}


def bullets(text):
    out, in_bullet = [], False
    for line in text.splitlines():
        m = BULLET.match(line)
        if m:
            out.append(m.group(1).strip())
            in_bullet = True
        elif in_bullet and line.strip() and (line[:1].isspace() or line.strip()[:1].islower()) \
                and not DATE_RANGE.search(line):
            out[-1] += " " + line.strip()          # a bullet wrapped onto the next line (PDFs)
        else:
            in_bullet = False
    if len(out) < 3:
        out = _line_items(text)
    return out


def _line_items(text):
    """Bullets for resumes whose markers are missing - common in PDFs, where the
    '•' glyph is often lost on extraction. Every content line is an item; a
    line that starts in lower case or is indented by 2+ spaces continues the
    previous one (wrapped text). Headings, job headers and contact lines are skipped."""
    heading = re.compile(r"(?i)^(?:professional\s+|work\s+|career\s+)?(experience|work history|employment|"
                         r"projects|history|summary|profile|about me|skills|education|interests|hobbies|"
                         r"certifications|languages|awards|references)\b.{0,20}$")
    work = re.compile(r"(?i)experience|history|employment|projects")
    has_work = any(heading.match(l.strip()) and work.search(l) for l in text.splitlines())
    out, prev_ok, in_work = [], False, not has_work
    for line in text.splitlines():
        s = line.strip()
        hm = heading.match(s)
        if hm or (s.isupper() and len(s.split()) <= 4):
            in_work = not has_work or bool(work.search(s))
            prev_ok = False
            continue
        if not in_work or not s or DATE_RANGE.search(s) or "@" in s or "|" in s:
            prev_ok = False
            continue
        if out and prev_ok and (line.startswith("  ") or s[:1].islower()):
            out[-1] += " " + s
        elif len(s.split()) >= 4:
            out.append(s)
            prev_ok = True
        else:
            prev_ok = False
    return out


def first_word(b):
    w = re.sub(r"^(?:i|we)\s+", "", b.strip().lower())
    return (re.findall(r"[a-z-]+", w) or [""])[0]


def extract_features(text):
    """Text -> (feature dict, evidence dict category -> matched words)."""
    low = text.lower()
    toks = tokens(text)
    n = max(len(toks), 1)
    per100 = 100 / n
    feats, evidence = {}, {}
    for cat, rx in LEX_RE.items():
        found = rx.findall(low)
        if cat in PHRASE_RE:
            found += PHRASE_RE[cat].findall(low)
        feats[cat] = len(found) * per100
        evidence[cat] = Counter(found)

    bl = bullets(text)
    nb = max(len(bl), 1)
    fw = [first_word(b) for b in bl]
    feats["action_verb_ratio"] = sum(w in ACTION_VERBS for w in fw) / nb
    feats["weak_opener_ratio"] = sum(bool(WEAK_OPENERS.match(re.sub(r"(?i)^(i|we)\s+", "", b)))
                                     for b in bl) / nb
    # a percentage, an amount of money, a number of 2+ digits, or "<number> <things>"
    # (5 engineers, 3 markets) - but not durations such as "2 years"
    quant = re.compile(r"\d+(?:\.\d+)?\s*%|[$€£]\s?\d|\b\d{2,}\b|\b\d+(?:\.\d+)?\s*[km]\b|"
                       r"\b\d+\s+(?:[a-z-]+\s+)?(?!years?\b|months?\b|weeks?\b|days?\b)[a-z]+s\b")
    q_bullets = [b for b in bl if quant.search(re.sub(DATE_RANGE, "", b))]
    feats["quantified_ratio"] = len(q_bullets) / nb
    evidence["quantified"] = q_bullets[:5]

    feats.update(career(text))
    feats["i_rate"] = sum(t in ("i", "my", "me", "myself") for t in toks) * per100
    feats["we_rate"] = sum(t in ("we", "our", "us", "ourselves") for t in toks) * per100
    # moving-average type/token ratio (length-independent vocabulary variety)
    w = 50
    ttrs = [len(set(toks[i:i + w])) / w for i in range(0, max(1, len(toks) - w), 10)] if len(toks) > w \
        else [len(set(toks)) / n]
    feats["lexical_diversity"] = float(np.mean(ttrs))
    feats["avg_bullet_words"] = float(np.mean([len(b.split()) for b in bl])) if bl else 0
    feats["lowercase_bullets"] = sum(b[:1].islower() for b in bl) / nb
    ends = [b[-1] in ".!?" for b in bl]
    feats["punctuation_consistency"] = max(sum(ends), len(ends) - sum(ends)) / nb if bl else 1
    feats["domains"] = sum(bool(re.search(rx, low)) for rx in FIELD_WORDS.values())

    interest_part = re.split(r"(?im)^\s*(?:interests|hobbies|activities|extracurricular)[^\n]*$", text)
    tail = interest_part[-1].lower() if len(interest_part) > 1 else ""
    for k, rx in INTEREST_CUES.items():
        found = re.findall(rx, tail)
        feats[k] = len(found)
        evidence[k] = Counter(found)
    feats["log_words"] = math.log(n)
    return {k: float(feats[k]) for k in FEATURE_NAMES}, evidence


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class PersonalityModel:
    """TF-IDF word/bigram features + scaled linguistic features -> one ridge
    regression per trait (sklearn RidgeCV with a separate alpha per trait)."""

    def __init__(self, numeric_weight=1.0, use_text=True, use_features=True):
        self.numeric_weight = numeric_weight
        self.use_text, self.use_features = use_text, use_features

    def _matrix(self, texts, fit=False):
        from scipy import sparse
        blocks = []
        clean = [anonymise(t) for t in texts]
        if self.use_text:
            words = [content_text(t) for t in clean]
            if fit:
                from sklearn.feature_extraction.text import TfidfVectorizer
                self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=6000,
                                             sublinear_tf=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]+\b")
                blocks.append(self.tfidf.fit_transform(words))
            else:
                blocks.append(self.tfidf.transform(words))
        if self.use_features:
            F = np.array([[f[k] for k in FEATURE_NAMES] for f, _ in map(extract_features, clean)])
            if fit:
                from sklearn.preprocessing import StandardScaler
                self.scaler = StandardScaler().fit(F)
            blocks.append(sparse.csr_matrix(self.scaler.transform(F) * self.numeric_weight))
        return sparse.hstack(blocks).tocsr()

    def fit(self, texts, y):
        from sklearn.linear_model import RidgeCV
        X = self._matrix(texts, fit=True)
        self.ridge = RidgeCV(alphas=[0.3, 1, 3, 10, 30], alpha_per_target=True).fit(X, y)
        self.x_mean = np.asarray(X.mean(axis=0)).ravel()
        # Plain correlation of every input with every trait. explain() only
        # reports drivers whose model weight agrees with it, which hides
        # side effects between overlapping inputs (suppressor effects).
        y = np.asarray(y, float)
        ex2 = np.asarray(X.multiply(X).mean(axis=0)).ravel()
        sx = np.sqrt(np.maximum(ex2 - self.x_mean ** 2, 1e-12))
        cov = (np.asarray(X.T @ y) / X.shape[0]).T - np.outer(y.mean(0), self.x_mean)
        self.corr = cov / (sx * y.std(0)[:, None])
        names = list(self.tfidf.get_feature_names_out()) if self.use_text else []
        self.columns = [("word", w) for w in names] + \
            ([("feature", k) for k in FEATURE_NAMES] if self.use_features else [])
        return self

    def predict(self, texts):
        """Percentiles. Linear models overshoot on resumes packed with cues, so
        scores beyond 85 / below 15 are eased towards 97 / 3 instead of being cut off
        (a smooth, order-preserving squash that avoids false certainty)."""
        raw = self.ridge.predict(self._matrix(texts))
        hi, lo, room = 85.0, 15.0, 12.0
        out = np.where(raw > hi, hi + room * (1 - np.exp(-(raw - hi) / room)), raw)
        out = np.where(out < lo, lo - room * (1 - np.exp(-(lo - out) / room)), out)
        return out

    def explain(self, text, top=6):
        """Per trait: the inputs that pushed the score up / down the most,
        relative to an average resume (coefficient x (value - mean))."""
        x = self._matrix([text]).toarray().ravel()
        out = {}
        for i, trait in enumerate(TRAITS):
            contrib = self.ridge.coef_[i] * (x - self.x_mean)
            # words count only when they appear in this resume (single words read
            # better than two-word fragments, which still count in the score)
            shown = np.array([kind == "feature" or (x[j] > 0 and " " not in name)
                              for j, (kind, name) in enumerate(self.columns)])
            shown &= (np.sign(self.ridge.coef_[i]) == np.sign(self.corr[i])) & (np.abs(self.corr[i]) >= 0.05)
            contrib = np.where(shown, contrib, 0)
            order = np.argsort(contrib)
            ups = [j for j in order[::-1] if contrib[j] > 0.3][:top]
            downs = [j for j in order if contrib[j] < -0.3][:top]

            def label(j):
                kind, name = self.columns[j]
                if kind == "word":
                    return f'uses "{name}"'
                more = x[j] > self.x_mean[j]
                if name in ("avg_tenure", "experience_years", "lexical_diversity", "log_words",
                            "avg_bullet_words", "punctuation_consistency"):
                    return ("higher " if more else "lower ") + FEATURE_INFO[name]
                return ("more " if more else "fewer ") + FEATURE_INFO[name]
            out[trait] = {"up": [(label(j), float(contrib[j])) for j in ups],
                          "down": [(label(j), float(contrib[j])) for j in downs]}
        return out

    def save(self, path=MODEL_PATH):
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=MODEL_PATH):
        import joblib
        return joblib.load(path)


def load_or_train(path=MODEL_PATH, n=4000, verbose=True):
    """Load the saved model; train (about a minute) and save it on first run."""
    if Path(path).exists():
        try:
            return PersonalityModel.load(path)
        except Exception:
            pass
    from synthetic_resumes import make_corpus
    if verbose:
        print(f"Training the personality model on {n} synthetic resumes ...")
    texts, y = make_corpus(n, seed=7)
    model = PersonalityModel().fit(texts, y)
    model.save(path)
    return model


# --------------------------------------------------------------------------
# Hiring insights
# --------------------------------------------------------------------------
DESCRIPTIONS = {
    "Openness": ("Curious and inventive: looks for new ideas, learns quickly and is comfortable with change.",
                 "Practical and consistent: prefers proven methods and familiar routines."),
    "Conscientiousness": ("Organised and dependable: plans ahead, tracks details and delivers on time.",
                          "Flexible and spontaneous: adapts easily but may need structure and clear deadlines."),
    "Extraversion": ("Outgoing and energetic: gains energy from people, presents and persuades with ease.",
                     "Reserved and independent: does focused, deep work and prefers written communication."),
    "Agreeableness": ("Cooperative and supportive: helps others, builds trust and avoids conflict.",
                      "Direct and competitive: challenges ideas, negotiates firmly and focuses on results."),
    "Emotional Stability": ("Calm and resilient: stays steady under pressure and recovers quickly from setbacks.",
                            "Sensitive to stress: cares deeply about outcomes but may need support in high-pressure periods."),
}
MODERATE = {
    "Openness": "Balanced: open to new ideas when they are useful, but also values proven methods.",
    "Conscientiousness": "Balanced: organised when it matters while staying flexible with plans.",
    "Extraversion": "Balanced: comfortable with people and presenting, and also with independent work.",
    "Agreeableness": "Balanced: cooperative and supportive, but willing to push back when needed.",
    "Emotional Stability": "Balanced: generally steady, with normal reactions to high-pressure periods.",
}


def describe(trait, score):
    lv = level(score)
    return MODERATE[trait] if lv == "Moderate" else DESCRIPTIONS[trait][0 if lv == "High" else 1]


QUESTIONS = {
    "Openness": ("Tell us about an idea of yours that changed how your team works.",
                 "How do you respond when a process you know well is replaced by a new one?"),
    "Conscientiousness": ("How do you keep track of many deadlines at once?",
                          "Describe a time a detail slipped. What system do you use now to prevent it?"),
    "Extraversion": ("Describe a presentation where you had to win over a sceptical audience.",
                     "How do you make sure your work is visible to stakeholders?"),
    "Agreeableness": ("Tell us about a time you disagreed with a teammate. How was it resolved?",
                      "How do you balance hitting your own targets with helping colleagues?"),
    "Emotional Stability": ("What is the most stressful situation you handled at work, and how?",
                            "What helps you stay effective during high-pressure periods?"),
}

# Target profile (0-100) and importance weight per trait, order O C E A S
ROLES = {
    "Software Engineer":        ([70, 75, 45, 55, 65], [1.0, 1.4, 0.5, 0.7, 0.9]),
    "Data Scientist / Analyst": ([80, 75, 40, 50, 60], [1.4, 1.2, 0.4, 0.5, 0.8]),
    "Sales / Business Development": ([55, 60, 85, 50, 75], [0.6, 0.8, 1.5, 0.5, 1.2]),
    "Project Manager":          ([55, 85, 65, 65, 75], [0.6, 1.5, 1.0, 0.9, 1.1]),
    "Customer Support":         ([45, 65, 60, 85, 75], [0.4, 0.9, 0.8, 1.5, 1.2]),
    "UX / Creative Designer":   ([88, 60, 50, 60, 55], [1.5, 0.8, 0.6, 0.8, 0.6]),
    "HR / People Partner":      ([60, 70, 70, 80, 70], [0.6, 0.9, 1.0, 1.4, 1.0]),
    "Finance / Operations":     ([40, 88, 45, 55, 70], [0.5, 1.5, 0.5, 0.7, 1.0]),
}

CULTURES = {
    "Innovative start-up": ([80, 55, 65, 55, 65], [1.4, 0.6, 1.0, 0.7, 1.0],
                            "fast-moving, experimental, comfortable with ambiguity"),
    "Structured corporate": ([45, 85, 55, 60, 70], [0.6, 1.5, 0.6, 0.8, 1.0],
                             "clear processes, quality and compliance first"),
    "Collaborative team": ([60, 65, 65, 85, 65], [0.7, 0.8, 1.0, 1.5, 0.8],
                           "shared goals, mentoring and consensus"),
    "Research / deep-work": ([85, 75, 35, 55, 65], [1.5, 1.1, 0.8, 0.6, 0.8],
                             "independent, focused, evidence-driven"),
    "Client-facing, high-pressure": ([55, 65, 80, 60, 85], [0.6, 0.9, 1.3, 0.8, 1.5],
                                     "deadlines, clients and quick decisions"),
}


def level(score):
    return "High" if score >= 65 else "Low" if score <= 35 else "Moderate"


def fit_score(scores, target, weights):
    """0-100. Falling short of a target counts fully; exceeding it counts a
    quarter (being calmer or more organised than needed is rarely a problem)."""
    s, t, w = map(np.asarray, (scores, target, weights))
    gap = np.where(s < t, t - s, 0.25 * (s - t))
    return float(max(0.0, 100 - (w * gap).sum() / w.sum() * 2.5))


def role_fit(scores):
    return sorted(((r, fit_score(scores, t, w)) for r, (t, w) in ROLES.items()),
                  key=lambda x: -x[1])


def culture_fit(scores, team=None):
    out = [(c, fit_score(scores, t, w), d) for c, (t, w, d) in CULTURES.items()]
    if team is not None:
        out.append(("Your team (average)", fit_score(scores, team, [1] * 5), "the current team's profile"))
    return sorted(out, key=lambda x: -x[1])


def team_complement(scores, team):
    """Where the candidate would add balance to a team (team = trait averages)."""
    notes = []
    for trait, s, t in zip(TRAITS, scores, team):
        if s - t >= 20:
            notes.append(f"brings more {trait.lower()} than the team average ({s:.0f} vs {t:.0f})")
        elif t - s >= 20:
            notes.append(f"is lower in {trait.lower()} than the team ({s:.0f} vs {t:.0f})")
    return notes


def confidence(text, features):
    words = math.exp(features["log_words"])
    if words < 100:
        return "Low", f"only {int(words)} words - add more detail for a reliable profile"
    if words < 220 or features["n_roles"] == 0:
        return "Medium", f"{int(words)} words" + ("; no dated roles found" if features["n_roles"] == 0 else "")
    return "High", f"{int(words)} words, {int(features['n_roles'])} dated roles"


def evidence_snippets(text, trait, limit=3):
    """Resume lines that show the trait (high or low), for recruiters to read."""
    cats = {"Openness": (["novelty"], []), "Conscientiousness": (["order"], ["vague"]),
            "Extraversion": (["social"], ["solitary"]), "Agreeableness": (["prosocial"], ["competitive"]),
            "Emotional Stability": (["calm"], ["stress", "tentative"])}[trait]
    up, down = [], []
    for line in bullets(anonymise(text)):
        low = line.lower()
        hits_up = sum(len(LEX_RE[c].findall(low)) + (len(PHRASE_RE[c].findall(low)) if c in PHRASE_RE else 0)
                      for c in cats[0])
        hits_dn = sum(len(LEX_RE[c].findall(low)) + (len(PHRASE_RE[c].findall(low)) if c in PHRASE_RE else 0)
                      for c in cats[1])
        if hits_up > hits_dn:
            up.append((hits_up, line))
        elif hits_dn > hits_up:
            down.append((hits_dn, line))
    if trait == "Conscientiousness":
        q = re.compile(r"\d+\s*%|[$€£]\s?\d")
        up += [(1, l) for l in bullets(anonymise(text)) if q.search(l) and (1, l) not in up]
    up.sort(key=lambda x: -x[0]); down.sort(key=lambda x: -x[0])
    return [l for _, l in up[:limit]], [l for _, l in down[:limit]]


def analyse(text, model, role=None, culture=None, team=None):
    """Full analysis of one resume -> dict used by the CLI, app and notebook."""
    scores = model.predict([text])[0]
    feats, ev = extract_features(anonymise(text))
    traits = {}
    for i, t in enumerate(TRAITS):
        up, down = evidence_snippets(text, t)
        traits[t] = {"score": float(scores[i]), "level": level(scores[i]),
                     "description": describe(t, scores[i]),
                     "evidence_for": up, "evidence_against": down,
                     "question": QUESTIONS[t][0 if scores[i] >= 50 else 1]}
    roles = role_fit(scores)
    cultures = culture_fit(scores, team)
    strengths = [t for t in TRAITS if traits[t]["score"] >= 65]
    watch = [t for t in TRAITS if traits[t]["score"] <= 35]
    conf = confidence(text, feats)
    word_freq = {FEATURE_INFO[k]: round(feats[k] * 10, 1) for k in LEXICON}  # per 1,000 words
    result = {
        "name": candidate_name(text) or "Candidate",
        "scores": dict(zip(TRAITS, map(float, scores))),
        "traits": traits, "features": feats, "word_frequency": word_freq,
        "action_verbs": sorted({first_word(b) for b in bullets(text)} & ACTION_VERBS),
        "achievements": ev["quantified"],
        "explanation": model.explain(text),
        "roles": roles, "cultures": cultures,
        "strengths": strengths, "watch_outs": watch, "confidence": conf,
        "team_notes": team_complement(scores, team) if team is not None else [],
    }
    if role:
        result["selected_role"] = (role, dict(roles)[role])
    if culture:
        result["selected_culture"] = (culture, next(s for c, s, _ in cultures if c == culture))
    result["summary"] = summary_text(result)
    return result


def summary_text(r):
    top_role, top_score = r["roles"][0]
    s = r["scores"]
    high = sorted(r["strengths"], key=lambda t: -s[t])
    parts = []
    if high:
        parts.append("Stands out for " + " and ".join(t.lower() for t in high[:2]) + ".")
    else:
        parts.append("Shows a balanced profile with no extreme traits.")
    if r["watch_outs"]:
        parts.append("Lower " + " and ".join(t.lower() for t in r["watch_outs"][:2]) +
                     " - worth exploring in the interview.")
    parts.append(f"Closest role match: {top_role} ({top_score:.0f}/100).")
    if "selected_role" in r:
        role, sc = r["selected_role"]
        verdict = "strong" if sc >= 80 else "good" if sc >= 65 else "partial" if sc >= 50 else "weak"
        parts.append(f"Fit for {role}: {sc:.0f}/100 ({verdict}).")
    return " ".join(parts)


def report_markdown(r):
    """Recruiter report as Markdown (also used for the download button)."""
    L = [f"# Personality profile - {r['name']}", "",
         f"**Summary:** {r['summary']}", "",
         f"**Confidence:** {r['confidence'][0]} ({r['confidence'][1]})", "",
         "## Big-5 traits", "", "| Trait | Score | Level | What it suggests |", "|---|---|---|---|"]
    for t in TRAITS:
        d = r["traits"][t]
        L.append(f"| {t} | {d['score']:.0f} | {d['level']} | {d['description']} |")
    L += ["", "## Evidence from the resume", ""]
    for t in TRAITS:
        d = r["traits"][t]
        L.append(f"**{t}**")
        for e in d["evidence_for"]:
            L.append(f"- (+) {e}")
        for e in d["evidence_against"]:
            L.append(f"- (-) {e}")
        drivers = r["explanation"][t]
        if drivers["up"]:
            L.append("- Model drivers up: " + ", ".join(n for n, _ in drivers["up"][:4]))
        if drivers["down"]:
            L.append("- Model drivers down: " + ", ".join(n for n, _ in drivers["down"][:4]))
        L.append("")
    f = r["features"]
    L += ["## Linguistic features", "",
          f"- Bullets opening with a strong action verb: {f['action_verb_ratio']:.0%}",
          f"- Bullets with measurable results: {f['quantified_ratio']:.0%}",
          f"- Roles found: {f['n_roles']:.0f}, average {f['avg_tenure']:.1f} years each, "
          f"{f['experience_years']:.1f} years in total",
          f"- Action verbs used: {', '.join(r['action_verbs'][:15]) or 'none detected'}", "",
          "| Word category | per 1,000 words |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in r["word_frequency"].items()]
    L += ["", "## Role alignment", "", "| Role | Fit |", "|---|---|"]
    L += [f"| {role} | {sc:.0f} |" for role, sc in r["roles"]]
    L += ["", "## Team-culture alignment", "", "| Culture | Fit | Style |", "|---|---|---|"]
    L += [f"| {c} | {sc:.0f} | {d} |" for c, sc, d in r["cultures"]]
    if r["team_notes"]:
        L += ["", "**Against the current team:** " + "; ".join(r["team_notes"]) + "."]
    L += ["", "## Suggested interview questions", ""]
    L += [f"- *{t}:* {r['traits'][t]['question']}" for t in TRAITS]
    L += ["", "---", "*Screening aid only. Scores are estimated from writing style and content, "
                     "not from a validated psychometric test. Use them to guide the interview, never "
                     "as the sole reason for a hiring decision. Names and contact details are removed "
                     "before analysis.*"]
    return "\n".join(L)


# --------------------------------------------------------------------------
# Command line:  python personality_engine.py resume.pdf [--role "Project Manager"]
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Predict Big-5 personality traits from a resume.")
    ap.add_argument("resume", nargs="+", help="PDF, DOCX or TXT file(s)")
    ap.add_argument("--role", choices=list(ROLES))
    ap.add_argument("--culture", choices=list(CULTURES))
    ap.add_argument("--report", help="folder to write a Markdown report per resume")
    a = ap.parse_args()
    model = load_or_train()
    for path in a.resume:
        p = Path(path)
        r = analyse(read_resume(p.name, p.read_bytes()), model, a.role, a.culture)
        print(f"\n=== {p.name} ({r['name']}) ===")
        for t in TRAITS:
            bar = "#" * int(r["scores"][t] / 5)
            print(f"  {t:<20} {r['scores'][t]:5.1f}  {bar}")
        print("  " + r["summary"])
        if a.report:
            out = Path(a.report); out.mkdir(parents=True, exist_ok=True)
            (out / (p.stem + "_report.md")).write_text(report_markdown(r), encoding="utf-8")
