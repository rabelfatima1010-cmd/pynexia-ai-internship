"""
Synthetic, labelled resume corpus for training the personality model.

There is no public dataset of resumes labelled with Big-5 scores, so this
module creates one. Each fictional candidate gets a hidden Big-5 profile
(drawn with realistic correlations between traits), and the resume text is then
written *from* that profile:

  * every experience bullet is drawn from phrase pools tied to a trait and a
    direction (high / low), with the probability of a "high" phrase rising with
    the trait score - so the signal is statistical, never one-to-one;
  * a share of bullets are neutral (trait-free) so the model has to look past
    noise;
  * structure also follows the profile: conscientious people quantify results,
    emotionally stable people stay longer in each role, extraverts list team
    sports and public speaking, open people mix domains and hobbies, etc.;
  * domain (software, marketing, finance, ...) is chosen independently of
    personality, so the model cannot cheat by learning "engineers are X".

The hidden profile is the label. Because the text is generated from known
labels, held-out accuracy measures how well the model recovers personality
from language - see train_model.py for the evaluation and its limits.
"""
import random

import numpy as np

TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Emotional Stability"]
SHORT = ["O", "C", "E", "A", "S"]

# Mild correlations seen in Big-5 research (e.g. C-S and E-A are positively related)
CORR = np.array([
    [1.00, 0.05, 0.20, 0.10, 0.05],
    [0.05, 1.00, 0.10, 0.15, 0.30],
    [0.20, 0.10, 1.00, 0.20, 0.20],
    [0.10, 0.15, 0.20, 1.00, 0.20],
    [0.05, 0.30, 0.20, 0.20, 1.00],
])

DOMAINS = {
    "software": {
        "titles": ["Software Engineer", "Backend Developer", "Frontend Developer", "QA Engineer",
                   "DevOps Engineer", "Full-Stack Developer"],
        "things": ["the payments API", "the mobile app", "the deployment pipeline", "the test suite",
                   "the customer portal", "the reporting service", "the database layer",
                   "the authentication module"],
        "skills": ["Python", "Java", "JavaScript", "React", "SQL", "Docker", "AWS", "Git", "Linux",
                   "REST APIs", "Kubernetes", "TypeScript"],
        "degree": "BS in Computer Science",
    },
    "data": {
        "titles": ["Data Analyst", "Data Scientist", "BI Developer", "Machine Learning Engineer"],
        "things": ["the sales dashboard", "the churn model", "the data warehouse", "the forecasting model",
                   "the KPI reports", "the ETL jobs", "the A/B testing framework"],
        "skills": ["Python", "SQL", "Pandas", "Power BI", "Tableau", "scikit-learn", "Statistics",
                   "Excel", "Spark", "TensorFlow"],
        "degree": "MS in Data Science",
    },
    "marketing": {
        "titles": ["Marketing Executive", "Digital Marketing Specialist", "Brand Manager",
                   "Content Strategist", "Social Media Manager"],
        "things": ["the product launch campaign", "the email newsletter", "the brand guidelines",
                   "the social media calendar", "the SEO strategy", "the trade-show booth",
                   "the influencer programme"],
        "skills": ["SEO", "Google Analytics", "Content Writing", "HubSpot", "Social Media",
                   "Copywriting", "Canva", "Market Research", "Email Marketing"],
        "degree": "BBA in Marketing",
    },
    "finance": {
        "titles": ["Accountant", "Financial Analyst", "Audit Associate", "Finance Officer",
                   "Credit Analyst"],
        "things": ["the monthly close", "the budget model", "the audit file", "the expense policy",
                   "the cash-flow forecast", "the vendor payments", "the tax returns"],
        "skills": ["Excel", "IFRS", "QuickBooks", "SAP", "Financial Modelling", "Auditing",
                   "Budgeting", "Power BI"],
        "degree": "BCom in Accounting and Finance",
    },
    "healthcare": {
        "titles": ["Staff Nurse", "Clinical Coordinator", "Pharmacist", "Physiotherapist",
                   "Lab Technologist"],
        "things": ["the patient intake process", "the ward schedule", "the medication records",
                   "the infection-control checklist", "the outpatient clinic", "the lab samples"],
        "skills": ["Patient Care", "EMR Systems", "BLS/CPR", "Clinical Documentation",
                   "Infection Control", "Phlebotomy"],
        "degree": "BSc in Nursing",
    },
    "education": {
        "titles": ["Teacher", "Lecturer", "Curriculum Developer", "Academic Coordinator",
                   "Teaching Assistant"],
        "things": ["the Grade 9 science course", "the exam timetable", "the lesson plans",
                   "the after-school programme", "the online course", "the parent meetings"],
        "skills": ["Curriculum Design", "Classroom Management", "Google Classroom", "Assessment",
                   "Lesson Planning", "Moodle"],
        "degree": "BEd in Science Education",
    },
    "design": {
        "titles": ["Graphic Designer", "UX Designer", "Product Designer", "UI Designer",
                   "Visual Designer"],
        "things": ["the checkout flow", "the design system", "the onboarding screens", "the brand identity",
                   "the marketing website", "the app icons"],
        "skills": ["Figma", "Adobe Illustrator", "Photoshop", "User Research", "Prototyping",
                   "Wireframing", "Typography"],
        "degree": "BA in Graphic Design",
    },
    "operations": {
        "titles": ["Operations Coordinator", "Supply Chain Officer", "Logistics Analyst",
                   "Office Manager", "Procurement Officer"],
        "things": ["the warehouse layout", "the inventory system", "the delivery routes",
                   "the supplier contracts", "the office move", "the purchase orders"],
        "skills": ["Inventory Management", "ERP", "Excel", "Procurement", "Logistics",
                   "Vendor Management", "Lean"],
        "degree": "BBA in Supply Chain Management",
    },
}

# {t} = a domain "thing". Each pool is (high phrases, low phrases).
POOLS = {
    "O": (
        ["Experimented with a new approach to {t} that the team later adopted",
         "Prototyped an unconventional redesign of {t} after studying ideas from other industries",
         "Explored emerging tools and introduced a creative solution for {t}",
         "Proposed an original idea to reimagine {t} and piloted it",
         "Taught myself design thinking and applied it to {t}",
         "Researched novel methods and wrote an internal article on rethinking {t}",
         "Combined insights from psychology and analytics to improve {t}",
         "Volunteered for an innovation sprint and invented a fresh concept for {t}",
         "Learned a new framework in my own time to modernise {t}",
         "Questioned long-held assumptions about {t} and tested alternatives"],
        ["Maintained {t} following established procedures",
         "Applied the standard, proven method for {t}",
         "Followed existing guidelines to keep {t} consistent with past practice",
         "Kept {t} running in line with the traditional workflow",
         "Used the same reliable process for {t} each quarter",
         "Preserved the familiar structure of {t} without unnecessary changes",
         "Handled routine updates to {t} according to the manual",
         "Stuck to tried-and-tested practices for {t}"]),
    "C": (
        ["Planned and delivered {t} two weeks ahead of schedule",
         "Created a detailed checklist for {t} that eliminated recurring errors",
         "Documented every step of {t} and kept records meticulously organised",
         "Tracked deadlines for {t} and met all milestones on time",
         "Audited {t} thoroughly and fixed every inconsistency found",
         "Built a structured weekly plan to manage {t} with zero missed deadlines",
         "Standardised {t} with clear procedures and precise documentation",
         "Prioritised tasks systematically to complete {t} within budget",
         "Double-checked {t} for accuracy before each release",
         "Set measurable goals for {t} and reviewed progress every week"],
        ["Helped with {t} and various other tasks",
         "Worked on {t} when needed",
         "Responsible for {t} and stuff like that",
         "Did some work on {t}, etc",
         "Assisted with {t} on an ad hoc basis",
         "Was involved in {t} at times",
         "Handled {t} among other things",
         "Took part in {t} as things came up"]),
    "E": (
        ["Led a team of {n} people to relaunch {t}",
         "Presented {t} to senior leadership and over {n0} conference attendees",
         "Pitched {t} to new clients and won their business",
         "Hosted weekly stand-ups and networking events around {t}",
         "Spoke at industry meetups about {t}",
         "Built strong relationships with stakeholders while championing {t}",
         "Organised a company-wide social event to launch {t}",
         "Represented the company at trade fairs, promoting {t} to visitors",
         "Ran energetic workshops for colleagues on {t}",
         "Persuaded management to invest in {t} through a live demo"],
        ["Worked independently on {t} with minimal supervision",
         "Focused on deep, solo analysis of {t}",
         "Handled {t} quietly behind the scenes",
         "Preferred written reports over meetings when updating {t}",
         "Completed {t} working remotely on my own",
         "Concentrated on individual research for {t}",
         "Supported {t} from a back-office role",
         "Wrote detailed documentation for {t} rather than presenting it"]),
    "A": (
        ["Mentored {n} junior colleagues while improving {t}",
         "Collaborated closely with other departments to support {t}",
         "Helped teammates resolve problems with {t} and shared credit for the results",
         "Volunteered to train new hires on {t}",
         "Listened to user feedback with empathy and improved {t} for them",
         "Mediated disagreements within the team during {t}",
         "Partnered with colleagues across teams to deliver {t} together",
         "Supported a struggling team member to complete {t}",
         "Built a friendly, inclusive culture around {t}",
         "Coached peers and encouraged everyone to contribute ideas on {t}"],
        ["Challenged colleagues' assumptions aggressively during {t}",
         "Negotiated hard with vendors to win on {t}",
         "Drove {t} with a competitive, results-first mindset",
         "Pushed back firmly on other teams' requests about {t}",
         "Outperformed peers on individual targets for {t}",
         "Made tough, unpopular calls to fix {t}",
         "Insisted on my own approach to {t} despite objections",
         "Ranked first in the competitive leaderboard for {t}"]),
    "S": (
        ["Stayed calm under pressure and resolved a critical incident with {t}",
         "Handled a high-pressure deadline for {t} with composure",
         "Remained steady and positive while {t} went through major changes",
         "Managed {t} through a crisis without escalation",
         "Kept a consistent, confident approach to {t} during a difficult quarter",
         "Recovered {t} quickly and calmly after an unexpected failure",
         "Balanced multiple urgent priorities on {t} with resilience",
         "Welcomed critical feedback on {t} and adjusted calmly"],
        ["Tried to cope with stressful deadlines on {t}",
         "Struggled at times with the pressure around {t} but hopefully improved",
         "Found {t} difficult and worried about the outcome",
         "Attempted to manage {t} despite feeling overwhelmed",
         "Somewhat managed {t} during a tense, stressful period",
         "Hoped to fix {t} although it was frustrating",
         "Tried to stay on top of {t} amid anxiety about the results",
         "Dealt with {t} even though it was a very stressful time"]),
}

NEUTRAL = ["Maintained {t}", "Prepared reports on {t}", "Updated {t}", "Reviewed {t}",
           "Supported the rollout of {t}", "Coordinated {t} with the operations team",
           "Monitored {t}", "Delivered {t}", "Managed day-to-day work on {t}"]

METRICS = [", reducing costs by {p}%", ", improving efficiency by {p}%", ", cutting errors by {p}%",
           ", increasing satisfaction scores by {p}%", ", saving {h} hours per month",
           ", growing revenue by ${k}K", ", serving {k},000 users"]

SUMMARY = {
    "O": (["curious", "creative", "imaginative", "innovative", "open-minded"],
          ["practical", "down-to-earth", "conventional", "traditional"]),
    "C": (["organised", "disciplined", "detail-oriented", "reliable", "methodical"],
          ["flexible", "spontaneous", "easy-going"]),
    "E": (["energetic", "outgoing", "persuasive", "enthusiastic", "confident communicator"],
          ["reserved", "independent", "quiet", "reflective"]),
    "A": (["collaborative", "supportive", "empathetic", "friendly", "team-oriented"],
          ["competitive", "direct", "results-driven", "tough-minded"]),
    "S": (["calm", "resilient", "composed", "even-tempered", "steady"],
          ["sensitive", "cautious", "self-critical", "anxious perfectionist"]),
}

INTERESTS = {
    "O": (["oil painting", "learning Japanese", "travelling to new countries", "poetry",
           "philosophy books", "playing jazz piano", "photography"],
          ["watching cricket", "gardening", "following the news"]),
    "E": (["team football", "public speaking at Toastmasters", "organising community events",
           "drama club", "salsa dancing"],
          ["reading", "chess", "solo hiking", "jigsaw puzzles"]),
    "A": (["volunteering at an animal shelter", "tutoring children for free",
           "charity fundraising", "helping at the community kitchen"],
          ["competitive debating", "poker tournaments"]),
    "C": (["marathon training plans", "keeping a daily journal", "budget planning"], []),
    "S": (["meditation", "yoga", "long-distance cycling"], []),
}

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
COMPANIES = ["Nordwind Systems", "Bluepeak Labs", "Crescent Analytics", "Harbor & Pine", "Lumen Health",
             "Orbit Retail", "Sapphire Finance", "Greenfield Schools", "Vertex Logistics", "Kite Studio",
             "Indus Solutions", "Meridian Group", "Atlas Partners", "Juniper Tech", "Riverbank Clinic"]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _phrase(rng, trait, z, thing):
    high = rng.random() < sigmoid(1.7 * z)
    pool = POOLS[trait][0 if high else 1]
    s = rng.choice(pool).format(t=thing, n=rng.randint(3, 12), n0=rng.choice([50, 100, 200, 300]))
    return s, high


def generate_resume(z, rng, current_year=2026):
    """Text of one resume written from the hidden trait vector z (5 z-scores)."""
    zd = dict(zip(SHORT, z))
    domain_names = list(DOMAINS)
    domain = DOMAINS[rng.choice(domain_names)]
    # Open candidates sometimes switch fields
    second = DOMAINS[rng.choice(domain_names)] if rng.random() < 0.15 + 0.25 * sigmoid(2 * zd["O"]) else domain

    # Career structure: stability and conscientiousness -> longer tenures
    career_years = rng.uniform(2, 14)
    mean_tenure = max(0.6, 1.8 + 1.0 * zd["S"] + 0.4 * zd["C"] + rng.gauss(0, 0.5))
    roles, end = [], current_year + rng.random() * 0.9
    while career_years > 0.3 and len(roles) < 6:
        tenure = max(0.4, min(career_years, rng.gauss(mean_tenure, mean_tenure * 0.25)))
        start = end - tenure
        roles.append((start, end))
        gap = max(0.0, rng.gauss(0.1 - 0.25 * zd["S"], 0.2)) if rng.random() < 0.5 else 0
        end = start - gap
        career_years -= tenure + gap

    def fmt(t, present=False):
        if present:
            return "Present"
        y = int(t)
        return f"{MONTHS[min(11, int((t - y) * 12))]} {y}"

    lines = []
    # Summary built from the most distinctive traits
    order = sorted(SHORT, key=lambda k: -abs(zd[k]))[:3]
    adjectives = []
    for k in order:
        if rng.random() < 0.8:
            hi = rng.random() < sigmoid(1.7 * zd[k])
            pool = SUMMARY[k][0 if hi else 1]
            if pool:
                adjectives.append(rng.choice(pool))
    title = rng.choice(domain["titles"])
    if adjectives:
        lines += ["SUMMARY", f"{', '.join(adjectives).capitalize()} {title.lower()} with "
                             f"{int(sum(e - s for s, e in roles)) or 1} years of experience."]
    else:
        lines += ["SUMMARY", f"{title} with {int(sum(e - s for s, e in roles)) or 1} years of experience."]

    lines += ["", "EXPERIENCE"]
    first_person = sigmoid(-1.2 * (zd["E"] + zd["A"]) / 2)  # reserved / independent people write "I"
    for i, (s, e) in enumerate(roles):
        dom = domain if rng.random() < 0.7 else second
        lines.append(f"{rng.choice(dom['titles'])} | {rng.choice(COMPANIES)} | "
                     f"{fmt(s)} - {fmt(e, present=(i == 0))}")
        for _ in range(rng.randint(3, 5)):
            thing = rng.choice(dom["things"])
            if rng.random() < 0.3:
                bullet = rng.choice(NEUTRAL).format(t=thing)
            else:
                trait = rng.choice(SHORT)
                bullet, _ = _phrase(rng, trait, zd[trait], thing)
            if rng.random() < 0.15 + 0.55 * sigmoid(1.8 * zd["C"]):
                bullet += rng.choice(METRICS).format(p=rng.randint(5, 45), h=rng.randint(4, 60),
                                                     k=rng.randint(10, 900))
            if rng.random() < 0.25:
                bullet = ("I " + bullet[0].lower() + bullet[1:]) if rng.random() < first_person \
                    else ("We " + bullet[0].lower() + bullet[1:] + " as a team")
            if rng.random() < 0.25 * sigmoid(-1.5 * zd["C"]):   # careless formatting
                bullet = bullet.lower()
            lines.append(f"- {bullet}{'' if rng.random() < sigmoid(-1.5 * zd['C']) * 0.6 else '.'}")
        lines.append("")

    lines += ["SKILLS", ", ".join(rng.sample(domain["skills"], k=min(len(domain["skills"]),
                                                                    rng.randint(4, 7)))), ""]
    lines += ["EDUCATION", f"{domain['degree']}, {rng.choice(['University of Lahore', 'NUST', 'FAST-NU', 'LUMS', 'University of Karachi', 'COMSATS'])}", ""]

    interests = []
    for k, (hi, lo) in INTERESTS.items():
        if rng.random() < 0.5:
            pool = hi if rng.random() < sigmoid(1.7 * zd[k]) else lo
            if pool:
                interests.append(rng.choice(pool))
    if interests:
        lines += ["INTERESTS", ", ".join(dict.fromkeys(interests))]
    return "\n".join(lines)


def make_corpus(n=3000, seed=7):
    """n synthetic resumes and their labels (Big-5 percentiles 0-100)."""
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    Z = nrng.multivariate_normal(np.zeros(5), CORR, size=n)
    from scipy.stats import norm
    texts = [generate_resume(z, rng) for z in Z]
    labels = norm.cdf(Z) * 100
    return texts, labels


if __name__ == "__main__":
    texts, labels = make_corpus(2, seed=1)
    for t, y in zip(texts, labels):
        print(dict(zip(TRAITS, y.round())))
        print(t, "\n" + "=" * 70)
