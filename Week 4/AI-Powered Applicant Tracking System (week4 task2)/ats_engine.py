"""
AI-Powered Applicant Tracking System: core engine (no UI).

    Resume parsing   PDF / Word (.docx) / text -> text -> contact details,
                     skills, years of experience, education
    AI matching      score 0-100 of a resume against a job description:
                       50%  required-skill coverage (skills dictionary with
                            synonyms, e.g. "ML" = "machine learning")
                       35%  TF-IDF cosine similarity of resume and job text
                            (words + word pairs, stop words removed)
                       15%  experience fit (years found vs. years required)
                     with the matched and missing skills that explain it
    Lifecycle        Applied -> Interview -> Selected / Rejected, validated,
                     with a timestamped history of every change
    Recommendations  best candidates to interview for each job, and
                     candidates who fit another open job better
    Deadlines        application deadlines, interview dates and decisions
                     that are overdue, turned into alerts
    Storage          SQLite database (data/ats.db)
"""

import io
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "data" / "ats.db"

STATUSES = ["Applied", "Interview", "Selected", "Rejected"]
TRANSITIONS = {"Applied": {"Interview", "Rejected"},
               "Interview": {"Selected", "Rejected"},
               "Selected": set(), "Rejected": set()}          # final decisions
STRONG, POSSIBLE = 70, 50                                      # score bands
REVIEW_AFTER_DAYS = 7          # an "Applied" candidate untouched this long needs review
DECIDE_AFTER_DAYS = 3          # days after the interview to make a decision
CLOSING_SOON_DAYS = 3

# --------------------------------------------------------------------------
# Skills dictionary: canonical name -> spellings found in resumes / job ads
# --------------------------------------------------------------------------
SKILLS = {
    "Python": ["python"], "Java": ["java"], "JavaScript": ["javascript", "js", "es6"],
    "TypeScript": ["typescript"], "C++": ["c\\+\\+", "cpp"], "C#": ["c#", "c sharp"],
    "SQL": ["sql"], "MySQL": ["mysql"], "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo"], "React": ["react", "react\\.js", "reactjs"],
    "Next.js": ["next\\.js", "nextjs"], "Node.js": ["node\\.js", "nodejs"],
    "Vue": ["vue", "vue\\.js"], "Angular": ["angular"], "HTML": ["html", "html5"],
    "CSS": ["css", "css3"], "Tailwind CSS": ["tailwind", "tailwind css"],
    "Redux": ["redux"], "REST APIs": ["rest api", "rest apis", "restful"],
    "GraphQL": ["graphql"], "Django": ["django"], "Flask": ["flask"], "FastAPI": ["fastapi"],
    "Machine Learning": ["machine learning", "ml"], "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision", "image processing"],    # not "CV" (= resume)
    "TensorFlow": ["tensorflow", "keras"], "PyTorch": ["pytorch", "torch"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"], "Pandas": ["pandas"],
    "NumPy": ["numpy"], "OpenCV": ["opencv"], "LLMs": ["llm", "llms", "large language models",
                                                      "gpt", "generative ai", "genai"],
    "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "MLOps": ["mlops", "model deployment"], "Statistics": ["statistics", "statistical"],
    "Data Analysis": ["data analysis", "data analytics", "analytics"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboards",
                           "dashboard"],
    "Power BI": ["power bi", "powerbi"], "Tableau": ["tableau"], "Excel": ["excel",
                                                                          "spreadsheets"],
    "Docker": ["docker"], "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"], "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"], "Git": ["git", "github", "gitlab"], "Linux": ["linux"],
    "CI/CD": ["ci/cd", "continuous integration", "github actions"],
    "Testing": ["unit testing", "jest", "pytest", "testing", "cypress"],
    "Figma": ["figma"], "UI/UX": ["ui/ux", "ux", "user experience", "ui design"],
    "Accessibility": ["accessibility", "wcag", "a11y"],
    "Communication": ["communication", "presentation skills"],
    "Teamwork": ["teamwork", "collaboration", "team player"],
    "Leadership": ["leadership", "led a team", "team lead", "mentoring", "mentored"],
    "Agile": ["agile", "scrum", "kanban", "jira"], "Problem Solving": ["problem solving",
                                                                       "problem-solving"],
}
_SKILL_RE = {name: re.compile(r"(?<![a-z0-9])(?:" + "|".join(alias) + r")(?![a-z0-9])", re.I)
             for name, alias in SKILLS.items()}

STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the to
was were will with you your we our they their this these those i me my he she his her them
us not but if into than then so such can could should would may might must also more most
other some any all each about over under up out new using use used work worked working
experience year years skills skill strong good knowledge ability team role job candidate
including etc per via within across well""".split())


def extract_skills(text):
    return sorted(name for name, rx in _SKILL_RE.items() if rx.search(text or ""))


def job_skills(description):
    """(required, preferred) skills of a job description. Anything after a
    'nice to have' / 'preferred' / 'bonus' heading counts as preferred."""
    parts = re.split(r"\b(?:nice to have|nice-to-have|preferred|bonus|plus points?)\b\s*:?",
                     description, maxsplit=1, flags=re.I)
    required = extract_skills(parts[0])
    preferred = [s for s in extract_skills(parts[1])] if len(parts) > 1 else []
    return required, [s for s in preferred if s not in required]


# --------------------------------------------------------------------------
# Resume parsing
# --------------------------------------------------------------------------
def read_resume(filename, data):
    """Uploaded file bytes -> plain text (PDF, Word .docx or text)."""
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


def years_of_experience(text):
    """Explicit 'N years' mentions, else the total length of date ranges."""
    t = text.lower()
    explicit = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", t)]
    explicit = [y for y in explicit if y <= 45]
    if explicit:
        return max(explicit)
    total, this_year = 0.0, date.today().year
    for start, end in re.findall(r"\b((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2}|present|"
                                 r"current|now)\b", t):
        end_year = this_year if not end[0].isdigit() else int(end)
        if int(start) <= end_year:
            total += end_year - int(start)
    return min(total, 45.0)


DEGREES = [("PhD", r"\b(ph\.?\s?d|doctorate)\b"),
           ("Master's", r"\b(master'?s?|m\.?\s?sc|m\.?s\.?(?=\s+(in|of)\b)|mba|m\.?phil|m\.?tech|mscs)\b"),
           ("Bachelor's", r"\b(bachelor'?s?|b\.?\s?sc|b\.?s\.?(?=\s+(in|of)\b)|b\.?e\.?(?=\s+(in|of)\b)|"
                          r"b\.?tech|bscs|bsse|bba|b\.?a\.?(?=\s+(in|of)\b))\b"),
           ("Diploma", r"\b(diploma|associate degree)\b")]


def education(text):
    for label, rx in DEGREES:
        if re.search(rx, text, re.I):
            return label
    return "Not stated"


def find_phone(text):
    """First run of 7-15 digits written like a phone number (not a year range)."""
    for m in re.finditer(r"\+?\(?\d[\d\s().-]{5,}\d", text):
        candidate = m.group(0).strip()
        digits = re.sub(r"\D", "", candidate)
        if 7 <= len(digits) <= 15 and not re.fullmatch(r"(19|20)\d{2}\s*[-–]\s*(19|20)\d{2}",
                                                       candidate):
            return candidate
    return ""


def parse_resume(text):
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = find_phone(text)
    first_line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    name = first_line if 2 <= len(first_line.split()) <= 4 and not re.search(r"[@\d]", first_line) \
        else ""
    return {"name": name, "email": email.group(0) if email else "", "phone": phone,
            "skills": extract_skills(text), "experience_years": years_of_experience(text),
            "education": education(text)}


# --------------------------------------------------------------------------
# AI matching
# --------------------------------------------------------------------------
def _terms(text):
    words = [w for w in re.findall(r"[a-z][a-z+#.]*[a-z+#]|[a-z]", text.lower())
             if w not in STOPWORDS and len(w) > 1]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class TfidfModel:
    """TF-IDF fitted on all job descriptions and resumes in the system."""

    def __init__(self, documents):
        docs = [Counter(_terms(d)) for d in documents]
        df = Counter(t for d in docs for t in d)
        n = max(len(docs), 1)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}

    def vector(self, text):
        v = {t: (1 + math.log(c)) * self.idf.get(t, math.log(2) + 1)
             for t, c in Counter(_terms(text)).items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def cosine(self, a, b):
        va, vb = self.vector(a), self.vector(b)
        return sum(x * vb.get(t, 0.0) for t, x in va.items())


def match(resume_text, job, tfidf):
    """Score one resume against one job. Returns a dict with the breakdown."""
    required, preferred = job["skills"], job.get("preferred", [])
    have = set(extract_skills(resume_text))
    matched = [s for s in required + preferred if s in have]
    missing = [s for s in required if s not in have]                 # required gaps
    missing_nice = [s for s in preferred if s not in have]
    req_cov = sum(s in have for s in required) / len(required) if required else 0.0
    if preferred:
        pref_cov = sum(s in have for s in preferred) / len(preferred)
        skill_score = 0.8 * req_cov + 0.2 * pref_cov
    else:
        skill_score = req_cov
    cos = tfidf.cosine(resume_text, job["description"])
    text_score = min(1.0, cos / 0.30)                 # cosine 0.30+ already means a close match
    years = years_of_experience(resume_text)
    need = job["min_experience"] or 0
    exp_score = 1.0 if need == 0 else min(1.0, years / need)
    total = round(100 * (0.50 * skill_score + 0.35 * text_score + 0.15 * exp_score), 1)
    band = "Strong match" if total >= STRONG else "Possible match" if total >= POSSIBLE \
        else "Weak match"
    return {"score": total, "skill_score": round(skill_score, 3), "text_similarity": round(cos, 3),
            "exp_score": round(exp_score, 3), "experience_years": years,
            "matched": matched, "missing": missing, "missing_nice": missing_nice, "band": band}


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, department TEXT, description TEXT NOT NULL,
    skills TEXT NOT NULL, preferred TEXT DEFAULT '[]', min_experience REAL DEFAULT 0,
    deadline TEXT, openings INTEGER DEFAULT 1, status TEXT DEFAULT 'Open', created TEXT);
CREATE TABLE IF NOT EXISTS applicants (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT, phone TEXT, job_id INTEGER NOT NULL,
    resume_text TEXT, resume_file TEXT, skills TEXT, experience_years REAL, education TEXT,
    score REAL, skill_score REAL, text_similarity REAL, exp_score REAL, matched TEXT, missing TEXT,
    missing_nice TEXT DEFAULT '[]', band TEXT, status TEXT DEFAULT 'Applied', applied_date TEXT, interview_date TEXT,
    notes TEXT DEFAULT '', FOREIGN KEY(job_id) REFERENCES jobs(id));
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY, applicant_id INTEGER, from_status TEXT, to_status TEXT, at TEXT,
    note TEXT);
"""


class ATS:
    def __init__(self, path=DB_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def reset(self):
        """Remove all jobs, applicants and history (keeps the database file, which
        Windows won't let us delete while the dashboard has it open)."""
        self.db.executescript("DELETE FROM history; DELETE FROM applicants; DELETE FROM jobs;")
        self.db.commit()

    # ---- jobs --------------------------------------------------------------
    def add_job(self, title, description, department="", skills=None, preferred=None,
                min_experience=0, deadline=None, openings=1):
        auto_req, auto_pref = job_skills(description)
        skills = skills or auto_req
        preferred = preferred if preferred is not None else auto_pref
        cur = self.db.execute(
            "INSERT INTO jobs (title, department, description, skills, preferred, min_experience,"
            " deadline, openings, created) VALUES (?,?,?,?,?,?,?,?,?)",
            (title, department, description, json.dumps(skills), json.dumps(preferred),
             min_experience, str(deadline) if deadline else None, openings,
             date.today().isoformat()))
        self.db.commit()
        self.rescore_all()                     # a new job description changes the TF-IDF space
        return cur.lastrowid

    def jobs(self):
        rows = [dict(r) for r in self.db.execute("SELECT * FROM jobs ORDER BY id")]
        for r in rows:
            r["skills"] = json.loads(r["skills"])
            r["preferred"] = json.loads(r.get("preferred") or "[]")
        return rows

    def job(self, job_id):
        return next((j for j in self.jobs() if j["id"] == job_id), None)

    def set_job_status(self, job_id, status):
        self.db.execute("UPDATE jobs SET status=? WHERE id=?", (status, job_id))
        self.db.commit()

    def set_job_deadline(self, job_id, deadline):
        self.db.execute("UPDATE jobs SET deadline=? WHERE id=?", (str(deadline), job_id))
        self.db.commit()

    # ---- applicants --------------------------------------------------------
    def _tfidf(self):
        docs = [j["description"] for j in self.jobs()] + \
            [r[0] for r in self.db.execute("SELECT resume_text FROM applicants")]
        return TfidfModel(docs)

    def add_applicant(self, name, job_id, resume_text, email="", phone="", resume_file="",
                      applied_date=None):
        job = self.job(job_id)
        if job is None:
            raise ValueError("Unknown job")
        info = parse_resume(resume_text)
        cur = self.db.execute(
            "INSERT INTO applicants (name, email, phone, job_id, resume_text, resume_file, skills,"
            " experience_years, education, status, applied_date) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (name or info["name"] or "Unnamed applicant", email or info["email"],
             phone or info["phone"], job_id, resume_text, resume_file, json.dumps(info["skills"]),
             info["experience_years"], info["education"], "Applied",
             str(applied_date or date.today())))
        aid = cur.lastrowid
        self._log(aid, None, "Applied", "Application received",
                  at=applied_date if applied_date and applied_date != date.today() else None)
        self.rescore_all()
        return aid

    def rescore_all(self):
        """Recompute every match score (the TF-IDF vocabulary depends on all documents)."""
        tfidf, jobs = self._tfidf(), {j["id"]: j for j in self.jobs()}
        for a in self.db.execute("SELECT id, job_id, resume_text FROM applicants").fetchall():
            m = match(a["resume_text"], jobs[a["job_id"]], tfidf)
            self.db.execute(
                "UPDATE applicants SET score=?, skill_score=?, text_similarity=?, exp_score=?,"
                " matched=?, missing=?, missing_nice=?, band=?, experience_years=? WHERE id=?",
                (m["score"], m["skill_score"], m["text_similarity"], m["exp_score"],
                 json.dumps(m["matched"]), json.dumps(m["missing"]),
                 json.dumps(m["missing_nice"]), m["band"], m["experience_years"], a["id"]))
        self.db.commit()

    def applicants(self, job_id=None, statuses=None, min_score=0, search=""):
        rows = [dict(r) for r in self.db.execute(
            "SELECT a.*, j.title AS job_title FROM applicants a JOIN jobs j ON j.id = a.job_id"
            " ORDER BY a.score DESC")]
        for r in rows:
            for k in ("skills", "matched", "missing", "missing_nice"):
                r[k] = json.loads(r[k] or "[]")
        out = []
        for r in rows:
            if job_id and r["job_id"] != job_id:
                continue
            if statuses and r["status"] not in statuses:
                continue
            if (r["score"] or 0) < min_score:
                continue
            if search and search.lower() not in (r["name"] + " " + r["email"] + " " +
                                                 " ".join(r["skills"])).lower():
                continue
            out.append(r)
        return out

    def applicant(self, aid):
        return next((a for a in self.applicants() if a["id"] == aid), None)

    # ---- lifecycle ---------------------------------------------------------
    def _log(self, aid, old, new, note="", at=None):
        when = str(at) if at else datetime.now().strftime("%Y-%m-%d %H:%M")
        self.db.execute("INSERT INTO history (applicant_id, from_status, to_status, at, note)"
                        " VALUES (?,?,?,?,?)", (aid, old, new, when, note))
        self.db.commit()

    def move(self, aid, new_status, note="", interview_date=None, at=None):
        a = self.applicant(aid)
        if new_status not in TRANSITIONS[a["status"]]:
            allowed = ", ".join(sorted(TRANSITIONS[a["status"]])) or "none (final decision)"
            raise ValueError(f"Can't move from {a['status']} to {new_status}. Allowed: {allowed}.")
        if new_status == "Interview":
            if not interview_date:
                raise ValueError("Pick an interview date.")
            self.db.execute("UPDATE applicants SET interview_date=? WHERE id=?",
                            (str(interview_date), aid))
        self.db.execute("UPDATE applicants SET status=? WHERE id=?", (new_status, aid))
        self.db.commit()
        self._log(aid, a["status"], new_status,
                  note or (f"Interview on {interview_date}" if interview_date else ""), at=at)

    def reschedule(self, aid, interview_date):
        self.db.execute("UPDATE applicants SET interview_date=? WHERE id=?", (str(interview_date), aid))
        self.db.commit()
        self._log(aid, "Interview", "Interview", f"Rescheduled to {interview_date}")

    def set_notes(self, aid, notes):
        self.db.execute("UPDATE applicants SET notes=? WHERE id=?", (notes, aid))
        self.db.commit()

    def history(self, aid):
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM history WHERE applicant_id=? ORDER BY id", (aid,))]

    def delete_applicant(self, aid):
        self.db.execute("DELETE FROM history WHERE applicant_id=?", (aid,))
        self.db.execute("DELETE FROM applicants WHERE id=?", (aid,))
        self.db.commit()

    # ---- recommendations ---------------------------------------------------
    def recommend_for_job(self, job_id, top=3):
        """Best-scoring candidates still waiting in 'Applied' (strong or possible matches)."""
        pool = [a for a in self.applicants(job_id=job_id, statuses=["Applied"])
                if a["score"] >= POSSIBLE]
        return pool[:top]

    def better_fit_elsewhere(self, margin=10):
        """Applicants who would score clearly higher for another open job."""
        tfidf, out = self._tfidf(), []
        open_jobs = [j for j in self.jobs() if j["status"] == "Open"]
        for a in self.applicants(statuses=["Applied"]):
            best = max(((match(a["resume_text"], j, tfidf), j) for j in open_jobs
                        if j["id"] != a["job_id"]), key=lambda t: t[0]["score"], default=None)
            if best and best[0]["score"] >= a["score"] + margin and best[0]["score"] >= POSSIBLE:
                out.append({"applicant": a["name"], "id": a["id"], "applied_for": a["job_title"],
                            "current_score": a["score"], "suggested_job": best[1]["title"],
                            "suggested_score": best[0]["score"]})
        return out

    # ---- deadlines and alerts ---------------------------------------------
    def deadline_alerts(self, today=None):
        today = today or date.today()
        alerts = []
        for j in self.jobs():
            if j["status"] != "Open" or not j["deadline"]:
                continue
            left = (date.fromisoformat(j["deadline"]) - today).days
            if left < 0:
                alerts.append(("danger", f"Applications for **{j['title']}** closed "
                                         f"{-left} day(s) ago: close the job or extend the deadline."))
            elif left <= CLOSING_SOON_DAYS:
                alerts.append(("warning", f"**{j['title']}** applications close in {left} day(s) "
                                          f"({j['deadline']})."))
        for a in self.applicants(statuses=["Interview"]):
            if not a["interview_date"]:
                continue
            d = (date.fromisoformat(a["interview_date"]) - today).days
            if d == 0:
                alerts.append(("info", f"Interview **today** with {a['name']} ({a['job_title']})."))
            elif 0 < d <= 2:
                alerts.append(("info", f"Interview with {a['name']} ({a['job_title']}) in {d} day(s)."))
            elif -d > DECIDE_AFTER_DAYS:
                alerts.append(("danger", f"Decision overdue: {a['name']} was interviewed {-d} days ago "
                                         f"for {a['job_title']}."))
        for a in self.applicants(statuses=["Applied"]):
            waiting = (today - date.fromisoformat(a["applied_date"])).days
            if waiting > REVIEW_AFTER_DAYS:
                alerts.append(("warning", f"{a['name']} has waited {waiting} days for review "
                                          f"({a['job_title']}, score {a['score']:.0f})."))
        order = {"danger": 0, "warning": 1, "info": 2}
        return sorted(alerts, key=lambda t: order[t[0]])

    def job_deadline_status(self, job, today=None):
        today = today or date.today()
        if job["status"] != "Open":
            return "Closed"
        if not job["deadline"]:
            return "No deadline"
        left = (date.fromisoformat(job["deadline"]) - today).days
        return "Past deadline" if left < 0 else f"Closing soon ({left}d)" \
            if left <= CLOSING_SOON_DAYS else f"Open ({left}d left)"

    # ---- summary -----------------------------------------------------------
    def summary(self):
        rows = self.applicants()
        counts = Counter(r["status"] for r in rows)
        return {"total": len(rows), **{s: counts.get(s, 0) for s in STATUSES},
                "avg_score": round(float(np.mean([r["score"] for r in rows])), 1) if rows else 0,
                "open_jobs": sum(1 for j in self.jobs() if j["status"] == "Open")}
