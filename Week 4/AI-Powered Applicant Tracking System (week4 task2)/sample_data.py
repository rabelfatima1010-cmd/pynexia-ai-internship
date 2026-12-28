"""
Demo data: 3 job openings and 14 FICTIONAL applicants (made-up names, example.com
emails, 555 phone numbers). Dates are relative to today so the deadline
tracking always has something to show. Also writes three extra resumes as
PDF, Word and text files to try the upload form with.

    python sample_data.py            reset the database with the demo data
"""

from datetime import date, timedelta
from pathlib import Path

from ats_engine import ATS, DB_PATH

HERE = Path(__file__).resolve().parent

JOBS = [
    dict(title="Machine Learning Engineer", department="AI", min_experience=2, openings=1,
         deadline_in=10, description="""We are hiring a Machine Learning Engineer to build and deploy
production machine learning models. You will train deep learning models with PyTorch or
TensorFlow, work on NLP and computer vision features, build REST APIs with FastAPI for model
serving, and package models with Docker. Required: Python, Machine Learning, Deep Learning,
PyTorch, scikit-learn, Pandas, NLP, SQL, Docker, Git. 2+ years of experience building and
deploying ML models. Nice to have: LLMs, RAG, AWS, MLOps."""),
    dict(title="Frontend Developer (React)", department="Engineering", min_experience=1, openings=2,
         deadline_in=2, description="""Frontend Developer to build fast, accessible web applications.
You will develop user interfaces in React with TypeScript and JavaScript, style them with HTML,
CSS and Tailwind CSS, manage state with Redux, connect to REST APIs, write tests with Jest, and
collaborate with designers in Figma. Required: React, JavaScript, TypeScript, HTML, CSS, REST APIs,
Git, Testing. 1+ year of experience. Nice to have: Next.js, accessibility, UI/UX."""),
    dict(title="Data Analyst", department="Business Intelligence", min_experience=1, openings=1,
         deadline_in=-1, description="""Data Analyst to turn business data into decisions. You will
write SQL queries, clean and analyse data with Python and Pandas, build dashboards in Power BI
or Tableau, run statistical analysis, and present findings to stakeholders. Required: SQL,
Excel, Python, Pandas, Data Analysis, Data Visualization, Power BI, Statistics, Communication.
1+ year of experience."""),
]

# (job index, days since applied, status, interview offset in days or None, resume)
APPLICANTS = [
    (0, 3, "Applied", None, """Ayesha Malik
ayesha.malik@example.com | +1-555-0101
Machine Learning Engineer with 3 years of experience building and deploying ML models.
Skills: Python, PyTorch, TensorFlow, scikit-learn, Pandas, NumPy, SQL, Docker, Git, FastAPI, AWS.
- Trained deep learning models for NLP (text classification, named entity recognition) and
  computer vision (object detection) and served them through REST APIs built with FastAPI.
- Built an LLM-based RAG assistant over company documents; deployed with Docker on AWS.
Education: MS in Computer Science."""),
    (0, 6, "Interview", 1, """Daniel Okafor
daniel.okafor@example.com | +1-555-0102
Data Scientist, 4 years of experience in machine learning and deep learning.
Python, PyTorch, scikit-learn, Pandas, statistics, SQL, NLP, MLOps, Git, Docker.
Built churn prediction and recommendation models; productionised models with MLflow and Docker.
Education: BSc in Mathematics."""),
    (0, 9, "Applied", None, """Sana Qureshi
sana.qureshi@example.com | +1-555-0103
Junior AI developer (1 year of experience). Python, machine learning with scikit-learn and Pandas,
basic deep learning with Keras. Built a computer vision project with OpenCV. Git, Linux.
Education: BS in Software Engineering."""),
    (0, 12, "Interview", -5, """Marco Rossi
marco.rossi@example.com | +1-555-0104
Machine Learning Engineer, 5 years of experience. Python, TensorFlow, PyTorch, deep learning,
computer vision, NLP, scikit-learn, Pandas, SQL, Docker, Kubernetes, Git, AWS, MLOps.
Led a team that deployed real-time vision models; mentored junior engineers.
Education: MSc in Artificial Intelligence."""),
    (0, 4, "Rejected", None, """Hira Baig
hira.baig@example.com | +1-555-0105
Content writer and social media marketer with 2 years of experience. Strong communication,
SEO, copywriting, Canva, social media analytics. Education: BA in English."""),
    (1, 2, "Applied", None, """Liam Chen
liam.chen@example.com | +1-555-0106
Frontend Developer, 2 years of experience. React, TypeScript, JavaScript (ES6), Redux, HTML5, CSS3,
Tailwind CSS, Next.js, REST APIs, Jest and Cypress testing, Git, Figma, accessibility (WCAG).
Built a design-system component library and a dashboard used by 20k users.
Education: BS in Computer Science."""),
    (1, 5, "Interview", 0, """Fatima Noor
fatima.noor@example.com | +1-555-0107
Web developer with 3 years of experience: React, JavaScript, HTML, CSS, REST APIs, Git, Agile/Scrum,
UI/UX collaboration in Figma. Converted a legacy jQuery site to React; improved page load by 40%.
Education: BSCS."""),
    (1, 8, "Selected", -6, """Omar Siddiqui
omar.siddiqui@example.com | +1-555-0108
Senior Frontend Engineer, 6 years of experience. React, Next.js, TypeScript, JavaScript, Redux,
GraphQL, REST APIs, HTML, CSS, Tailwind CSS, Jest testing, CI/CD, Git, accessibility, mentoring.
Education: BE in Software Engineering."""),
    (1, 1, "Applied", None, """Priya Sharma
priya.sharma@example.com | +1-555-0109
Backend developer, 2 years of experience. Java, Spring Boot, SQL, PostgreSQL, REST APIs, Docker, Git,
Linux. Some JavaScript and HTML for internal tools. Education: BTech in IT."""),
    (1, 3, "Applied", None, """Noah Williams
noah.williams@example.com | +1-555-0110
UI designer, 1 year of experience. Figma, UI/UX design, user research, prototyping, HTML, CSS,
basic JavaScript. Education: Diploma in Graphic Design."""),
    (2, 10, "Applied", None, """Zainab Hussain
zainab.hussain@example.com | +1-555-0111
Data Analyst with 2 years of experience. SQL, Excel, Python, Pandas, Power BI, Tableau,
statistics, data analysis and data visualization; built weekly sales dashboards and presented
insights to managers. Strong communication. Education: BBA with a minor in analytics."""),
    (2, 6, "Interview", -1, """Ethan Brooks
ethan.brooks@example.com | +1-555-0112
Business analyst, 3 years of experience. Excel, SQL, Power BI, data analysis, stakeholder
communication, Agile. Education: Bachelor's in Economics."""),
    (2, 3, "Applied", None, """Mariam Tariq
mariam.tariq@example.com | +1-555-0113
Machine learning researcher, 2 years of experience. Python, PyTorch, deep learning, NLP, LLMs, RAG,
Pandas, NumPy, SQL, statistics, Docker, Git. Published work on transformer models.
Education: MS in Data Science."""),
    (2, 2, "Rejected", None, """Lucas Martin
lucas.martin@example.com | +1-555-0114
Customer support specialist with 4 years of experience. Communication, teamwork, CRM tools, Excel.
Education: Diploma in Business."""),
]

UPLOAD_SAMPLES = {
    "Bilal_Ahmed_resume.pdf": """Bilal Ahmed
bilal.ahmed@example.com | +1-555-0120
Machine Learning Engineer with 2 years of experience. Python, PyTorch, scikit-learn, Pandas, NumPy,
NLP with Hugging Face transformers, SQL, Docker, Git, FastAPI.
Deployed a sentiment analysis REST API; fine-tuned LLMs for customer support (RAG).
Education: BS in Computer Science.""",
    "Grace_Kim_resume.docx": """Grace Kim
grace.kim@example.com | +1-555-0121
Frontend Developer, 2018 - present. React, TypeScript, JavaScript, HTML, CSS, Redux, REST APIs,
Jest testing, Git, Figma, accessibility.
Education: Bachelor's in Information Systems.""",
    "Usman_Farooq_resume.txt": """Usman Farooq
usman.farooq@example.com | +1-555-0122
Data analyst (1 year of experience). SQL, Excel, Python, Pandas, Tableau, statistics,
data visualization, communication. Education: BSc Statistics.""",
}


def write_upload_samples(folder=HERE / "sample_resumes"):
    """Create the three resumes as real PDF / Word / text files."""
    folder.mkdir(exist_ok=True)
    for name, text in UPLOAD_SAMPLES.items():
        path = folder / name
        if name.endswith(".txt"):
            path.write_text(text, encoding="utf-8")
        elif name.endswith(".docx"):
            import docx
            d = docx.Document()
            for line in text.splitlines():
                d.add_paragraph(line)
            d.save(path)
        elif name.endswith(".pdf"):
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib.backends.backend_pdf import PdfPages
            import matplotlib.pyplot as plt
            with PdfPages(path) as pdf:
                fig = plt.figure(figsize=(8.27, 11.69))            # A4
                for k, line in enumerate(text.splitlines()):
                    fig.text(0.08, 0.92 - k * 0.03, line, fontsize=11 if k else 16,
                             family="DejaVu Sans", weight="bold" if k == 0 else "normal")
                pdf.savefig(fig)
                plt.close(fig)
    return folder


def seed(path=DB_PATH, reset=True, ats=None):
    ats = ats or ATS(path)
    if reset:
        ats.reset()
    today = date.today()
    job_ids = [ats.add_job(j["title"], j["description"], j["department"],
                           min_experience=j["min_experience"], openings=j["openings"],
                           deadline=today + timedelta(days=j["deadline_in"])) for j in JOBS]
    for job_idx, days_ago, status, interview_in, resume in APPLICANTS:
        applied = today - timedelta(days=days_ago)
        aid = ats.add_applicant(resume.splitlines()[0], job_ids[job_idx], resume, applied_date=applied)
        reviewed = min(applied + timedelta(days=1), today)          # realistic history dates
        if status in ("Interview", "Selected"):
            ats.move(aid, "Interview", interview_date=today + timedelta(days=interview_in),
                     at=reviewed)
        if status == "Selected":
            ats.move(aid, "Selected", note="Offer extended",
                     at=min(today + timedelta(days=interview_in + 1), today))
        if status == "Rejected":
            ats.move(aid, "Rejected", note="Skills don't match the role", at=reviewed)
    write_upload_samples()
    return ats


if __name__ == "__main__":
    ats = seed()
    s = ats.summary()
    print(f"Demo data loaded: {len(ats.jobs())} jobs, {s['total']} applicants "
          f"({', '.join(f'{k} {s[k]}' for k in ('Applied', 'Interview', 'Selected', 'Rejected'))})")
