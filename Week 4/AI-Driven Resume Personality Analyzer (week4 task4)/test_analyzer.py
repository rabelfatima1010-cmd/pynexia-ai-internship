"""
Checks for the analyzer.      python test_analyzer.py
(Also works with pytest.)
"""
import re
import sys

from personality_engine import (CULTURES, ROLES, TRAITS, analyse, anonymise, bullets, career,
                                extract_features, fit_score, load_or_train, read_resume,
                                report_markdown)
from sample_resumes import EXPECTED, RESUMES, write_samples

MODEL = load_or_train(verbose=False)
FOLDER = write_samples()


def test_anonymise_removes_contact_details():
    text = "Jane Q Doe\njane.doe@mail.com | +92 300 1234567 | linkedin.com/in/jane\nSUMMARY\nCalm engineer."
    out = anonymise(text)
    assert "Jane" not in out and "@" not in out and "1234567" not in out and "linkedin" not in out
    assert "Calm engineer." in out


def test_career_structure():
    c = career("Engineer | A | Jan 2015 - Dec 2017\nEngineer | B | Mar 2018 - Feb 2019\n")
    assert c["n_roles"] == 2 and c["short_stints"] == 0 and 1.0 < c["avg_tenure"] < 3.1


def test_bullets_without_markers_and_wrapped_lines():
    text = ("EXPERIENCE\nAnalyst, X (Jan 2020 - Present)\n Planned the audit calendar for twelve\n"
            "   clients and met every deadline.\n Documented all controls in the shared drive.\n"
            "Built a checklist that cut errors by 20%.\nSKILLS\nExcel, SQL, Power BI, SAP")
    b = bullets(text)
    assert len(b) == 3, b
    assert b[0].endswith("deadline."), b[0]


def test_features_capture_action_verbs_and_numbers():
    f, _ = extract_features("- Led a team of 5 engineers.\n- Reduced costs by 20%.\n- Helped with stuff.")
    assert abs(f["action_verb_ratio"] - 2 / 3) < 1e-6
    assert abs(f["quantified_ratio"] - 2 / 3) < 1e-6
    assert f["vague"] > 0 and f["social"] > 0


def test_hand_written_resumes_match_expected_traits():
    misses = []
    for name, expect in EXPECTED.items():
        p = FOLDER / name
        scores = dict(zip(TRAITS, MODEL.predict([read_resume(p.name, p.read_bytes())])[0]))
        for trait, want in expect.items():
            if (scores[trait] > 50) != (want == "H"):
                misses.append((name, trait, want, round(scores[trait])))
    assert not misses, misses


def test_file_format_does_not_change_scores():
    for name, text in RESUMES.items():
        p = FOLDER / name
        a = MODEL.predict([text])[0]
        b = MODEL.predict([read_resume(p.name, p.read_bytes())])[0]
        assert abs(a - b).max() < 3, (name, a.round(), b.round())


def test_name_and_contact_do_not_change_scores():
    text = RESUMES["Sara_Lee_Nurse_Lead.txt"]
    other = text.replace("Sara Lee", "Ahmed Khan").replace("sara.lee@example.com", "a.khan@test.org")
    assert abs(MODEL.predict([text])[0] - MODEL.predict([other])[0]).max() < 1e-6


def test_scores_in_range_and_insights_complete():
    r = analyse(RESUMES["Hina_Malik_Auditor.txt"], MODEL, "Finance / Operations", "Structured corporate")
    assert all(0 <= s <= 100 for s in r["scores"].values())
    assert len(r["roles"]) == len(ROLES) and len(r["cultures"]) == len(CULTURES)
    assert r["roles"][0][0] == "Finance / Operations"
    md = report_markdown(r)
    assert "## Big-5 traits" in md and "Screening aid only" in md


def test_fit_score_rewards_meeting_targets():
    target, w = [60, 80, 50, 50, 70], [1] * 5
    assert fit_score(target, target, w) == 100
    assert fit_score([60, 40, 50, 50, 70], target, w) < fit_score([60, 95, 50, 50, 70], target, w)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {n}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
