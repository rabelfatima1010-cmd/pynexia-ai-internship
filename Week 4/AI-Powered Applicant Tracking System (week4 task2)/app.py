"""
AI-Powered Applicant Tracking System: Streamlit dashboard.

    streamlit run app.py

Pages: Dashboard (KPIs, pipeline, scores, deadline alerts, recommendations),
Applicants (filters, ranked table, candidate profile, status changes),
Jobs (deadlines, add / close jobs) and Add Applicant (resume upload + AI match).
The first start loads fictional demo data; use the sidebar to reset it.
"""

from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

import ats_engine as eng
from ats_engine import ATS, DB_PATH, POSSIBLE, STATUSES, STRONG, TRANSITIONS, read_resume

st.set_page_config(page_title="AI Applicant Tracking System", page_icon="🧭", layout="wide")

STATUS_COLORS = {"Applied": "#4C78A8", "Interview": "#F58518", "Selected": "#54A24B",
                 "Rejected": "#9D9DA3"}


@st.cache_resource
def get_ats():
    ats = ATS()
    if not ats.jobs():                                   # first run: load the demo data
        import sample_data
        ats = sample_data.seed(DB_PATH)
    return ats


ats = get_ats()


def score_badge(score):
    color = "#2e7d32" if score >= STRONG else "#ef6c00" if score >= POSSIBLE else "#9e9e9e"
    return f"<span style='background:{color};color:white;padding:2px 10px;border-radius:12px;" \
           f"font-weight:600'>{score:.0f}</span>"


def chips(items, color):
    return " ".join(f"<span style='background:{color};padding:1px 8px;border-radius:10px;"
                    f"margin:2px;display:inline-block;font-size:0.85em'>{s}</span>" for s in items) \
        or "<i>none</i>"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🧭 AI Applicant Tracking")
page = st.sidebar.radio("Go to", ["Dashboard", "Applicants", "Jobs", "Add applicant"])
st.sidebar.divider()
st.sidebar.caption(
    f"**AI match score** = 50% required-skill coverage (nice-to-have skills count 20% of that) "
    f"+ 35% TF-IDF text similarity + 15% experience fit.  \n"
    f"Strong match ≥ {STRONG}, possible ≥ {POSSIBLE}.")
if st.sidebar.button("Reset demo data", help="Deletes everything and reloads the fictional demo"):
    import sample_data
    sample_data.seed(ats=ats)                            # reuse the open database connection
    st.rerun()

# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.title("Hiring dashboard")
    s = ats.summary()
    c = st.columns(6)
    c[0].metric("Open jobs", s["open_jobs"])
    c[1].metric("Applicants", s["total"])
    c[2].metric("Applied", s["Applied"])
    c[3].metric("Interview", s["Interview"])
    c[4].metric("Selected", s["Selected"])
    c[5].metric("Avg. match score", f"{s['avg_score']:.0f}")

    alerts = ats.deadline_alerts()
    st.subheader(f"Deadlines & alerts ({len(alerts)})")
    if not alerts:
        st.success("Nothing urgent. All deadlines are on track.")
    for level, text in alerts:
        {"danger": st.error, "warning": st.warning, "info": st.info}[level](text)

    df = pd.DataFrame(ats.applicants())
    left, right = st.columns(2)
    with left:
        st.subheader("Pipeline by job")
        pipe = df.groupby(["job_title", "status"]).size().reset_index(name="applicants")
        fig = px.bar(pipe, x="applicants", y="job_title", color="status", orientation="h",
                     color_discrete_map=STATUS_COLORS, category_orders={"status": STATUSES})
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="",
                          legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("AI match scores")
        fig = px.strip(df, x="score", y="job_title", color="status", hover_name="name",
                       color_discrete_map=STATUS_COLORS, category_orders={"status": STATUSES})
        fig.add_vline(x=STRONG, line_dash="dot", line_color="green")
        fig.add_vline(x=POSSIBLE, line_dash="dot", line_color="orange")
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="",
                          xaxis_range=[0, 105], legend_title="")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recommended next steps")
    cols = st.columns(len(ats.jobs()) or 1)
    for col, job in zip(cols, ats.jobs()):
        with col:
            st.markdown(f"**{job['title']}**  \n<small>{ats.job_deadline_status(job)}</small>",
                        unsafe_allow_html=True)
            recs = ats.recommend_for_job(job["id"])
            if not recs:
                st.caption("No strong or possible matches waiting for review.")
            for r in recs:
                st.markdown(f"{score_badge(r['score'])} **{r['name']}**: invite to interview  \n"
                            f"<small>{r['band']} · has {', '.join(r['matched'][:4])}</small>",
                            unsafe_allow_html=True)
    moves = ats.better_fit_elsewhere()
    if moves:
        st.markdown("**Better fit for another role**")
        for m in moves:
            st.markdown(f"- **{m['applicant']}** applied for *{m['applied_for']}* "
                        f"(score {m['current_score']:.0f}) but matches **{m['suggested_job']}** "
                        f"(score {m['suggested_score']:.0f}).")

# ---------------------------------------------------------------------------
# Applicants
# ---------------------------------------------------------------------------
elif page == "Applicants":
    st.title("Applicants")
    jobs = ats.jobs()
    f1, f2, f3, f4 = st.columns([2, 2, 1.3, 2])
    job_pick = f1.selectbox("Job", ["All jobs"] + [j["title"] for j in jobs])
    statuses = f2.multiselect("Status", STATUSES, default=STATUSES)
    min_score = f3.slider("Min. score", 0, 100, 0, 5)
    search = f4.text_input("Search name, email or skill")
    job_id = next((j["id"] for j in jobs if j["title"] == job_pick), None)
    rows = ats.applicants(job_id=job_id, statuses=statuses, min_score=min_score, search=search)

    if not rows:
        st.info("No applicants match these filters.")
    else:
        table = pd.DataFrame([{
            "Name": r["name"], "Job": r["job_title"], "Status": r["status"],
            "AI score": r["score"], "Match": r["band"], "Experience (yrs)": r["experience_years"],
            "Education": r["education"], "Missing required skills": ", ".join(r["missing"]) or "-",
            "Applied": r["applied_date"], "Interview": r["interview_date"] or ""} for r in rows])
        st.dataframe(table, hide_index=True, use_container_width=True, column_config={
            "AI score": st.column_config.ProgressColumn("AI score", min_value=0, max_value=100,
                                                        format="%.0f")})
        st.download_button("Download as CSV", table.to_csv(index=False).encode("utf-8"),
                           "applicants.csv", "text/csv")

        st.divider()
        options = {f"{r['name']} · {r['job_title']} ({r['status']})": r["id"] for r in rows}
        pick = st.selectbox("Open a candidate profile", list(options))
        a = ats.applicant(options[pick])
        job = ats.job(a["job_id"])

        top = st.columns([3, 2])
        with top[0]:
            st.markdown(f"## {a['name']} {score_badge(a['score'])}", unsafe_allow_html=True)
            st.markdown(f"**{a['job_title']}** · {a['band']} · status **{a['status']}**  \n"
                        f"📧 {a['email'] or '-'} · 📞 {a['phone'] or '-'} · 🎓 {a['education']} · "
                        f"🕑 {a['experience_years']:g} yrs (job asks {job['min_experience']:g}+)")
            st.markdown("**Matched skills:** " + chips(a["matched"], "#d7f0d9"), unsafe_allow_html=True)
            st.markdown("**Missing required skills:** " + chips(a["missing"], "#fde2e1"),
                        unsafe_allow_html=True)
            if a["missing_nice"]:
                st.markdown("**Missing nice-to-have:** " + chips(a["missing_nice"], "#fff3cd"),
                            unsafe_allow_html=True)
            b = pd.DataFrame({"part": ["Skill coverage (50%)", "Text similarity (35%)",
                                       "Experience fit (15%)"],
                              "points": [50 * a["skill_score"],
                                         35 * min(1, a["text_similarity"] / 0.30),
                                         15 * a["exp_score"]]})
            fig = px.bar(b, x="points", y="part", orientation="h", text_auto=".0f",
                         range_x=[0, 50], color="part",
                         color_discrete_sequence=["#4C78A8", "#72B7B2", "#F58518"])
            fig.update_layout(height=170, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                              yaxis_title="", xaxis_title="points towards the score")
            st.plotly_chart(fig, use_container_width=True)
        with top[1]:
            st.markdown("#### Move in the pipeline")
            allowed = sorted(TRANSITIONS[a["status"]], key=STATUSES.index)
            if not allowed:
                st.success(f"Final decision: **{a['status']}**")
            else:
                target = st.radio("New status", allowed, horizontal=True, key=f"t{a['id']}")
                when = None
                if target == "Interview":
                    when = st.date_input("Interview date", date.today() + timedelta(days=2),
                                         key=f"d{a['id']}")
                note = st.text_input("Note (optional)", key=f"n{a['id']}")
                if st.button(f"Move to {target}", type="primary", key=f"b{a['id']}"):
                    try:
                        ats.move(a["id"], target, note=note, interview_date=when)
                        st.toast(f"{a['name']} moved to {target}")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
            if a["status"] == "Interview":
                new_day = st.date_input("Reschedule interview",
                                        date.fromisoformat(a["interview_date"]), key=f"r{a['id']}")
                if new_day != date.fromisoformat(a["interview_date"]) and \
                        st.button("Save new date", key=f"rs{a['id']}"):
                    ats.reschedule(a["id"], new_day)
                    st.rerun()
            notes = st.text_area("Recruiter notes", a["notes"], key=f"notes{a['id']}")
            if notes != a["notes"] and st.button("Save notes", key=f"sn{a['id']}"):
                ats.set_notes(a["id"], notes)
                st.toast("Notes saved")
            st.markdown("#### History")
            for h in ats.history(a["id"]):
                arrow = f"{h['from_status']} → {h['to_status']}" if h["from_status"] else h["to_status"]
                st.markdown(f"<small>{h['at']} · **{arrow}** {('· ' + h['note']) if h['note'] else ''}"
                            f"</small>", unsafe_allow_html=True)
        with st.expander("Resume text"):
            st.text(a["resume_text"])

# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
elif page == "Jobs":
    st.title("Jobs & deadlines")
    for job in ats.jobs():
        apps = ats.applicants(job_id=job["id"])
        with st.container(border=True):
            c = st.columns([3, 1.4, 1.2, 1.6])
            c[0].markdown(f"### {job['title']}  \n{job['department']} · {job['openings']} opening(s)"
                          f" · {job['min_experience']:g}+ yrs")
            status = ats.job_deadline_status(job)
            color = "#c62828" if status.startswith(("Past", "Closing")) else \
                "#757575" if status == "Closed" else "#2e7d32"
            c[1].markdown(f"<small>Deadline</small><br><span style='font-size:1.4em;font-weight:600'>"
                          f"{job['deadline'] or '-'}</span><br><span style='color:{color}'>{status}"
                          f"</span>", unsafe_allow_html=True)
            c[2].markdown(f"<small>Applicants</small><br><span style='font-size:1.4em;font-weight:600'>"
                          f"{len(apps)}</span><br>{sum(a['status'] == 'Selected' for a in apps)} selected"
                          f" · {sum(a['status'] == 'Interview' for a in apps)} interviewing",
                          unsafe_allow_html=True)
            with c[3]:
                new_deadline = st.date_input("Change deadline", date.fromisoformat(job["deadline"])
                                             if job["deadline"] else date.today(), key=f"jd{job['id']}")
                b1, b2 = st.columns(2)
                if b1.button("Save", key=f"js{job['id']}"):
                    ats.set_job_deadline(job["id"], new_deadline)
                    st.rerun()
                label = "Close job" if job["status"] == "Open" else "Reopen"
                if b2.button(label, key=f"jc{job['id']}"):
                    ats.set_job_status(job["id"], "Closed" if job["status"] == "Open" else "Open")
                    st.rerun()
            st.markdown("**Required:** " + chips(job["skills"], "#e3ecfa") +
                        ("  \n**Nice to have:** " + chips(job["preferred"], "#f1f1f1")
                         if job["preferred"] else ""), unsafe_allow_html=True)
            with st.expander("Job description"):
                st.write(job["description"])

    st.subheader("Post a new job")
    with st.form("new_job", clear_on_submit=True):
        c = st.columns(4)
        title = c[0].text_input("Job title")
        dept = c[1].text_input("Department")
        exp = c[2].number_input("Min. years of experience", 0.0, 30.0, 1.0, 0.5)
        deadline = c[3].date_input("Application deadline", date.today() + timedelta(days=14))
        desc = st.text_area("Job description (write 'Nice to have:' before optional skills)",
                            height=150)
        if st.form_submit_button("Create job", type="primary"):
            if not title or len(desc.split()) < 10:
                st.error("Please give a title and a description of at least a few sentences.")
            else:
                req, pref = eng.job_skills(desc)
                ats.add_job(title, desc, dept, min_experience=exp, deadline=deadline)
                st.success(f"Created **{title}**. Required skills detected: {', '.join(req) or 'none'}"
                           f"; nice to have: {', '.join(pref) or 'none'}.")

# ---------------------------------------------------------------------------
# Add applicant
# ---------------------------------------------------------------------------
else:
    st.title("Add an applicant")
    jobs = [j for j in ats.jobs() if j["status"] == "Open"]
    if not jobs:
        st.warning("There are no open jobs. Reopen or post a job first.")
        st.stop()
    job = st.selectbox("Applying for", jobs, format_func=lambda j: j["title"])
    up = st.file_uploader("Resume (PDF, Word .docx or .txt)", type=["pdf", "docx", "txt"])
    pasted = st.text_area("...or paste the resume text", height=150)
    text, filename = "", ""
    if up is not None:
        try:
            text, filename = read_resume(up.name, up.getvalue()), up.name
        except Exception as e:
            st.error(f"Couldn't read that file: {e}")
    elif pasted.strip():
        text = pasted
    if text.strip():
        info = eng.parse_resume(text)
        preview = eng.match(text, job, ats._tfidf())
        st.markdown(f"#### Parsed resume {score_badge(preview['score'])} {preview['band']}",
                    unsafe_allow_html=True)
        c = st.columns(3)
        name = c[0].text_input("Name", info["name"])
        email = c[1].text_input("Email", info["email"])
        phone = c[2].text_input("Phone", info["phone"])
        st.markdown(f"🎓 {info['education']} · 🕑 {info['experience_years']:g} years detected")
        st.markdown("**Skills found:** " + chips(info["skills"], "#e3ecfa"), unsafe_allow_html=True)
        st.markdown("**Missing required skills:** " + chips(preview["missing"], "#fde2e1"),
                    unsafe_allow_html=True)
        if st.button("Save applicant", type="primary"):
            if not name.strip():
                st.error("Please enter the applicant's name.")
            else:
                ats.add_applicant(name, job["id"], text, email, phone, filename)
                st.success(f"Saved {name}. They're now in the pipeline as **Applied**.")
    with st.expander("Try it with the sample resumes"):
        st.write("The `sample_resumes` folder has fictional resumes as PDF, Word and text files.")
