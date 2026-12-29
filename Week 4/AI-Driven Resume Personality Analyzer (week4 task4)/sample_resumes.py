"""
Five hand-written, fictional resumes used to test the model on text it was
NOT trained on (different wording, layout and bullet style from the synthetic
corpus). Each one is written to show a clear personality, listed in EXPECTED
as the traits that should come out high or low.

    python sample_resumes.py      # writes them to sample_resumes/ as TXT, DOCX and PDF
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent

RESUMES = {
"Ayesha_Raza_UX_Designer.pdf": """Ayesha Raza
ayesha.raza@example.com | +92 300 0000001 | Lahore
PROFILE
Curious product designer who loves turning messy ideas into simple, human experiences. I learn something
new every month and enjoy working side by side with researchers, engineers and users.
WORK HISTORY
Senior Product Designer, Kite Studio (Mar 2022 - Present)
• Reimagined the onboarding journey after interviewing 40 users; sign-ups rose 27%.
• Introduced design-thinking workshops and taught the method to colleagues from marketing and support.
• Prototyped an experimental voice interface and explored generative illustration styles.
• Mentored two junior designers and shared credit with the whole squad at every review.
Product Designer, Bluepeak Labs (Jan 2019 - Feb 2022)
• Explored new interaction patterns for the booking app and tested original concepts with customers.
• Collaborated with engineers to create an inclusive, accessible design system.
• Volunteered to support the customer-care team by redesigning their help pages together.
EDUCATION
BA in Graphic Design, National College of Arts
SKILLS
Figma, Prototyping, User Research, Illustration, Motion Design
INTERESTS
Watercolour painting, learning Japanese, travelling to new countries, volunteering at a children's art charity
""",

"Daniel_Brooks_Sales_Manager.docx": """Daniel Brooks
daniel.brooks@example.com
SUMMARY
Confident, energetic sales leader who thrives in front of clients and stays calm when the quarter is on the line.
Competitive, direct and driven by targets.
EXPERIENCE
Regional Sales Manager - Orbit Retail - Jun 2020 - Present
* Led a team of 14 account executives and pitched to over 300 prospects at trade fairs and conferences.
* Presented quarterly results to the board and persuaded leadership to enter two new markets.
* Negotiated hard with distributors and pushed back on discount requests, protecting margins.
* Ranked first nationally on individual targets three years in a row and won the President's Club award.
* Stayed calm under pressure while closing a $2M deal in the final week of the year.
Account Executive - Meridian Group - Aug 2015 - May 2020
* Hosted client events and networking dinners that generated 120 new leads.
* Spoke at industry meetups and represented the company at the national expo.
* Outperformed peers on the competitive leaderboard every quarter.
* Handled tough negotiations with composure and recovered key accounts after a pricing crisis.
EDUCATION
BBA in Marketing
INTERESTS
Team football, public speaking at Toastmasters, poker tournaments
""",

"Hina_Malik_Auditor.txt": """Hina Malik
hina.malik@example.com | +92 321 0000003
PROFESSIONAL SUMMARY
Methodical, detail-oriented chartered accountant with 9 years of experience in audit and compliance.
Reliable, disciplined and calm when deadlines are tight. I prefer to work independently with precise
documentation.
EXPERIENCE
Senior Audit Associate | Sapphire Finance | Jan 2019 - Present
- Planned and completed 35 statutory audits, all delivered on time and within budget.
- Built a structured checklist for the monthly close that cut reconciliation errors by 40%.
- Documented every control and kept audit files meticulously organised for regulators.
- Followed established IFRS procedures and the standard audit methodology on every engagement.
- Worked independently on complex files with minimal supervision.
- Stayed steady during the year-end crisis and resolved findings without escalation.
Audit Associate | Atlas Partners | Jul 2014 - Dec 2018
- Tracked deadlines for 12 clients and met every filing milestone on time.
- Audited expense claims thoroughly and standardised the review procedure.
- Maintained the fixed-asset register following existing guidelines.
- Prepared detailed written reports rather than presentations for management.
EDUCATION
BCom in Accounting and Finance; ACCA
SKILLS
IFRS, Auditing, Excel, SAP, Internal Controls
INTERESTS
Reading, chess, keeping a daily budget journal
""",

"Omar_Siddiqui_Developer.txt": """Omar Siddiqui
omar.s@example.com
about me
junior developer, looking for a new opportunity. i have worked at a few places
experience
Web Developer, Indus Solutions, Feb 2025 - Present
- helped with the website and various other tasks
- worked on bug fixes when needed etc
- tried to cope with stressful release deadlines, it was difficult at times
Frontend Developer, Juniper Tech, Jun 2024 - Dec 2024
- responsible for some react pages and stuff
- i was involved in the testing at times
- struggled with the pressure around the launch but hopefully improved
Intern, Vertex Logistics, Jan 2024 - Apr 2024
- assisted with the database on an ad hoc basis
- did some work on reports among other things
Freelance, Sep 2023 - Dec 2023
- worked on small websites as things came up
skills
html, css, javascript, react
education
BS Computer Science (in progress)
""",

"Sara_Lee_Nurse_Lead.txt": """Sara Lee
sara.lee@example.com
SUMMARY
Compassionate, organised charge nurse with 11 years of experience. Calm in emergencies, patient with
families and dedicated to my team.
EXPERIENCE
Charge Nurse, Riverbank Clinic, Mar 2017 - Present
• Supported and mentored 9 new nurses, encouraging each of them through their first year.
• Listened to patients and families with empathy and improved satisfaction scores by 22%.
• Planned the ward schedule weekly and kept medication records accurate and organised.
• Remained calm and composed during emergencies and recovered quickly after difficult shifts.
• Collaborated with doctors and pharmacists to deliver care together as one team.
• Created an infection-control checklist that reduced incidents by 30%.
Staff Nurse, Lumen Health, Jan 2013 - Feb 2017
• Helped colleagues during busy shifts and volunteered for the community health camp.
• Followed detailed procedures and documented patient care thoroughly.
• Handled high-pressure situations with composure and a positive attitude.
EDUCATION
BSc in Nursing
INTERESTS
Volunteering at the community kitchen, yoga, meditation
""",
}

# Traits each resume was written to show (H = high, L = low)
EXPECTED = {
    "Ayesha_Raza_UX_Designer.pdf": {"Openness": "H", "Agreeableness": "H"},
    "Daniel_Brooks_Sales_Manager.docx": {"Extraversion": "H", "Emotional Stability": "H",
                                         "Agreeableness": "L"},
    "Hina_Malik_Auditor.txt": {"Conscientiousness": "H", "Extraversion": "L", "Openness": "L"},
    "Omar_Siddiqui_Developer.txt": {"Conscientiousness": "L", "Emotional Stability": "L"},
    "Sara_Lee_Nurse_Lead.txt": {"Agreeableness": "H", "Emotional Stability": "H",
                                "Conscientiousness": "H"},
}


def write_samples(folder=HERE / "sample_resumes"):
    """Write each resume in its file format (PDF, Word or text)."""
    folder.mkdir(exist_ok=True)
    for name, text in RESUMES.items():
        path = folder / name
        if name.endswith(".txt"):
            path.write_text(text, encoding="utf-8")
        elif name.endswith(".docx"):
            import docx
            d = docx.Document()
            for line in text.strip().splitlines():
                d.add_paragraph(line)
            d.save(path)
        elif name.endswith(".pdf"):
            import textwrap
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_pdf import PdfPages
            lines = []
            for line in text.strip().splitlines():
                lines += textwrap.wrap(line, 95, subsequent_indent="   ") or [""]
            with PdfPages(path) as pdf:
                fig = plt.figure(figsize=(8.27, 11.69))  # A4
                for k, line in enumerate(lines):
                    fig.text(0.07, 0.95 - k * 0.024, line, fontsize=14 if k == 0 else 9.5,
                             family="DejaVu Sans", weight="bold" if k == 0 or line.isupper() else "normal")
                pdf.savefig(fig)
                plt.close(fig)
    return folder


if __name__ == "__main__":
    print("Wrote samples to", write_samples())
