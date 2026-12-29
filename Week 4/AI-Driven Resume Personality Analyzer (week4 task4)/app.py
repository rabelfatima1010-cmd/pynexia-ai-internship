"""
Recruiter dashboard for the AI-Driven Resume Personality Analyzer.

    streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from personality_engine import (CULTURES, ROLES, TRAITS, analyse, load_or_train, read_resume,
                                report_markdown)
from sample_resumes import RESUMES

HERE = Path(__file__).resolve().parent
COLORS = ["#2f6fdb", "#e07a2f", "#2a9d8f", "#9b5de5", "#d62839", "#6c757d"]
PLOT_CFG = {"displayModeBar": False}
LEVEL_COLOR = {"High": "#2a9d8f", "Moderate": "#6c757d", "Low": "#e07a2f"}

st.set_page_config(page_title="Resume Personality Analyzer", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Loading the personality model (first run trains it, about a minute) ...")
def get_model():
    return load_or_train(verbose=False)


model = get_model()


def radar(profiles, height=380):
    fig = go.Figure()
    for k, (name, scores) in enumerate(profiles):
        vals = [scores[t] for t in TRAITS]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=TRAITS + TRAITS[:1], fill="toself",
                                      name=name, opacity=0.55 if len(profiles) > 1 else 0.7,
                                      line=dict(color=COLORS[k % len(COLORS)], width=2)))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75])),
                      height=height, margin=dict(l=90, r=90, t=40, b=40),
                      showlegend=len(profiles) > 1, legend=dict(orientation="h", y=-0.12))
    return fig


def hbar(labels, values, height=300, highlight=None, color="#2f6fdb"):
    colors = ["#2a9d8f" if l == highlight else color for l in labels]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v:.0f}" for v in values], textposition="outside"))
    fig.update_layout(height=height, margin=dict(l=10, r=30, t=10, b=10),
                      xaxis=dict(range=[0, 108], showgrid=False), yaxis=dict(autorange="reversed"))
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🧭 Hiring context")
role = st.sidebar.selectbox("Role you are hiring for", list(ROLES), index=3)
culture = st.sidebar.selectbox("Team culture", list(CULTURES), index=2)
team = None
with st.sidebar.expander("Your current team's profile (optional)"):
    st.caption("Average Big-5 scores of the team the candidate would join.")
    use_team = st.checkbox("Compare with my team")
    if use_team:
        team = [st.slider(t, 0, 100, 50, key=f"team_{t}") for t in TRAITS]
st.sidebar.markdown("---")
st.sidebar.caption("Names, e-mails, phone numbers and links are removed before analysis. "
                   "Scores are a screening aid, not a psychometric test.")

st.title("AI-Driven Resume Personality Analyzer")
st.caption("Machine-learning estimate of Big-5 personality traits from resume language, "
           "with evidence and hiring insights for recruiters.")

tab_one, tab_compare, tab_how = st.tabs(["Analyze a resume", "Compare candidates", "How it works"])

# ---------------------------------------------------------------- single resume
with tab_one:
    source = st.radio("Resume source", ["Sample resume", "Upload a file", "Paste text"], horizontal=True)
    text, label = "", ""
    if source == "Sample resume":
        label = st.selectbox("Sample (fictional candidates)", list(RESUMES),
                             format_func=lambda n: n.rsplit(".", 1)[0].replace("_", " "))
        text = RESUMES[label]
    elif source == "Upload a file":
        up = st.file_uploader("PDF, Word (.docx) or text file", type=["pdf", "docx", "txt"])
        if up:
            label, text = up.name, read_resume(up.name, up.getvalue())
    else:
        text = st.text_area("Paste the resume text", height=220)
        label = "Pasted resume"

    if text.strip():
        r = analyse(text, model, role, culture, team)
        conf, why = r["confidence"]
        st.subheader(r["name"])
        st.markdown(f"**Summary:** {r['summary']}")
        st.caption(f"Confidence: **{conf}** ({why})")

        c1, c2 = st.columns([1, 1.15])
        with c1:
            st.plotly_chart(radar([(r["name"], r["scores"])]), use_container_width=True, config=PLOT_CFG)
        with c2:
            for t in TRAITS:
                d = r["traits"][t]
                st.markdown(f"**{t}** — {d['score']:.0f}/100 "
                            f"<span style='color:{LEVEL_COLOR[d['level']]};font-weight:600'>"
                            f"({d['level']})</span>", unsafe_allow_html=True)
                st.progress(int(d["score"]) / 100)
                st.caption(d["description"])

        st.markdown("### Hiring insights")
        k1, k2, k3, k4 = st.columns(4)
        sel_role, sel_fit = r["selected_role"]
        sel_cult, cult_fit = r["selected_culture"]
        k1.metric(f"Fit: {sel_role}", f"{sel_fit:.0f}/100")
        k2.metric(f"Culture: {sel_cult}", f"{cult_fit:.0f}/100")
        k3.markdown(f"<div style='font-size:0.85rem;opacity:.75'>Best-matching role</div>"
                    f"<div style='font-size:1.25rem;font-weight:600'>{r['roles'][0][0]}</div>"
                    f"<div style='opacity:.75'>{r['roles'][0][1]:.0f}/100</div>", unsafe_allow_html=True)
        k4.markdown(f"<div style='font-size:0.85rem;opacity:.75'>Strengths</div>"
                    f"<div style='font-size:1.05rem;font-weight:600'>"
                    f"{'<br>'.join(r['strengths']) or 'Balanced profile'}</div>", unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Role alignment**")
            st.plotly_chart(hbar([x for x, _ in r["roles"]], [s for _, s in r["roles"]], highlight=role),
                            use_container_width=True, config=PLOT_CFG)
        with g2:
            st.markdown("**Team-culture alignment**")
            st.plotly_chart(hbar([c for c, _, _ in r["cultures"]], [s for _, s, _ in r["cultures"]],
                                 height=260, highlight=culture, color="#9b5de5"),
                            use_container_width=True, config=PLOT_CFG)
            for c, _, d in r["cultures"][:3]:
                st.caption(f"**{c}:** {d}")
        if r["team_notes"]:
            st.info("Against your current team, this candidate " + "; ".join(r["team_notes"]) + ".")

        q1, q2 = st.columns(2)
        with q1:
            st.markdown("**Watch-outs to explore**")
            if r["watch_outs"]:
                for t in r["watch_outs"]:
                    st.markdown(f"- **{t}** is low: {r['traits'][t]['description']}")
            else:
                st.markdown("- No trait is notably low.")
        with q2:
            st.markdown("**Suggested interview questions**")
            for t in TRAITS:
                st.markdown(f"- *{t}:* {r['traits'][t]['question']}")

        st.markdown("### Why these scores")
        for t in TRAITS:
            d, e = r["traits"][t], r["explanation"][t]
            with st.expander(f"{t}: {d['score']:.0f} ({d['level']})"):
                a, b = st.columns(2)
                with a:
                    st.markdown("**Raised the score**")
                    for n, v in e["up"][:5]:
                        st.markdown(f"- {n} (+{v:.1f})")
                    for line in d["evidence_for"]:
                        st.caption(f"✔ {line}")
                with b:
                    st.markdown("**Lowered the score**")
                    for n, v in e["down"][:5]:
                        st.markdown(f"- {n} ({v:.1f})")
                    for line in d["evidence_against"]:
                        st.caption(f"✘ {line}")

        st.markdown("### Linguistic features")
        f = r["features"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Strong action-verb bullets", f"{f['action_verb_ratio']:.0%}")
        m2.metric("Bullets with measurable results", f"{f['quantified_ratio']:.0%}")
        m3.metric("Roles found", f"{f['n_roles']:.0f}")
        m4.metric("Average years per role", f"{f['avg_tenure']:.1f}")
        w1, w2 = st.columns([1.2, 1])
        with w1:
            st.markdown("**Word-choice frequency** (per 1,000 words)")
            wf = r["word_frequency"]
            st.plotly_chart(hbar(list(wf), list(wf.values()), height=360, color="#e07a2f")
                            .update_layout(xaxis=dict(range=[0, max(wf.values()) * 1.25 + 1])),
                            use_container_width=True, config=PLOT_CFG)
        with w2:
            st.markdown("**Action verbs used**")
            st.write(", ".join(r["action_verbs"]) or "None detected")
            st.markdown("**Achievements with numbers**")
            for a in r["achievements"] or ["None detected"]:
                st.caption("• " + a)

        st.download_button("⬇ Download recruiter report (Markdown)", report_markdown(r),
                           file_name=f"{Path(label).stem or 'resume'}_personality_report.md")
        with st.expander("Resume text (as read)"):
            st.text(text)
    else:
        st.info("Choose a sample, upload a resume or paste its text to begin.")

# ---------------------------------------------------------------- comparison
with tab_compare:
    st.markdown(f"Rank several candidates for **{role}** in a **{culture.lower()}** culture.")
    picks = st.multiselect("Sample candidates", list(RESUMES), default=list(RESUMES)[:4],
                           format_func=lambda n: n.rsplit(".", 1)[0].replace("_", " "))
    uploads = st.file_uploader("Add resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True,
                               key="multi")
    docs = [(n, RESUMES[n]) for n in picks] + [(u.name, read_resume(u.name, u.getvalue())) for u in uploads or []]
    if docs:
        results = [analyse(t, model, role, culture, team) for _, t in docs]
        rows = []
        for (n, _), r in zip(docs, results):
            rows.append({"Candidate": r["name"], **{t: round(r["scores"][t]) for t in TRAITS},
                         f"Fit: {role}": round(r["selected_role"][1]),
                         f"Culture fit": round(r["selected_culture"][1]),
                         "Best role": r["roles"][0][0], "Confidence": r["confidence"][0]})
        df = pd.DataFrame(rows).sort_values(f"Fit: {role}", ascending=False).reset_index(drop=True)
        df.index += 1
        best = df.iloc[0]
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.plotly_chart(radar([(r["name"], r["scores"]) for r in results], height=420),
                            use_container_width=True, config=PLOT_CFG)
        with c2:
            st.success(f"Strongest alignment with {role}: **{best['Candidate']}** "
                       f"({best[f'Fit: {role}']}/100).")
            st.plotly_chart(hbar(list(df["Candidate"]), list(df[f"Fit: {role}"]),
                                 height=60 + 45 * len(df), highlight=best["Candidate"]),
                            use_container_width=True, config=PLOT_CFG)
            avg = [sum(r["scores"][t] for r in results) / len(results) for t in TRAITS]
            st.caption("Group average: " + ", ".join(f"{t} {a:.0f}" for t, a in zip(TRAITS, avg)))
        st.dataframe(df, use_container_width=True)
        st.download_button("⬇ Download comparison (CSV)", df.to_csv(index_label="Rank"),
                           file_name="candidate_comparison.csv")

# ---------------------------------------------------------------- method
with tab_how:
    st.markdown("""
**Pipeline:** resume → anonymise (name, e-mail, phone, links removed) → linguistic features →
ML model → Big-5 percentiles → evidence → role & culture alignment.

**Linguistic features (31):** word-category frequencies (novelty, planning & detail, social & leadership,
independent work, helping & teamwork, competitive, calm, stress, hedging, vague, achievement words),
action-verb and weak-opener ratios, quantified achievements, career structure (roles, tenure, gaps,
experience), *I* vs *we* pronouns, vocabulary variety, bullet length and formatting consistency, and interests.

**Model:** TF-IDF word and bigram frequencies + the scaled features → ridge regression with a separate
regularisation strength per trait (scikit-learn `RidgeCV`). Explanations show each input's contribution
(weight × difference from an average resume), keeping only drivers that agree with the input's
plain correlation with the trait.

**Training data:** no public dataset pairs resumes with Big-5 scores, so the model learns from thousands of
synthetic resumes written from known personality profiles (`synthetic_resumes.py`), then is tested on
new synthetic resumes and on hand-written resumes in a different style.

**Role & culture fit:** each role and culture has a target profile and trait weights. Falling short of a
target counts fully; exceeding it counts a quarter.
""")
    ev = HERE / "examples" / "evaluation.md"
    if ev.exists():
        md = ev.read_text(encoding="utf-8").replace("![evaluation](evaluation.png)", "")
        st.markdown(md)
        img = HERE / "examples" / "evaluation.png"
        if img.exists():
            st.image(str(img))
    st.warning("Use responsibly: personality estimates from text are uncertain and can reflect writing "
               "habits, language background or resume coaching. Treat them as prompts for a structured "
               "interview, never as the sole basis for a hiring decision.")
