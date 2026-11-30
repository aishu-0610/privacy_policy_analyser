"""Streamlit demo.  Run from the project folder:  streamlit run app/app.py"""
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.analyzer import (CHECKLIST, IMPORTANT, WARN_IF_PRESENT, PolicyAnalyzer,  # noqa: E402
                          highlight_html, text_from_html)
from src.config import REPORTS_DIR, SHORT_NAMES  # noqa: E402

st.set_page_config(page_title="Privacy Policy Analyzer", page_icon="🔐", layout="wide")


@st.cache_resource
def get_analyzer():
    return PolicyAnalyzer()


def fetch_policy(url: str) -> str:
    import requests

    resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 (privacy-policy-analyzer)"})
    resp.raise_for_status()
    return text_from_html(resp.text)


def status_for(cat: str, n: int) -> tuple[str, str]:
    if cat in WARN_IF_PRESENT:
        return ("⚠️", f"Yes, in {n} paragraph(s)") if n else ("✅", "Not mentioned")
    if n:
        return "✅", f"Mentioned in {n} paragraph(s)"
    return ("⚠️", "Not mentioned") if cat in IMPORTANT else ("➖", "Not mentioned")


def report_markdown(r: dict) -> str:
    lines = ["# Privacy policy report", "",
             f"**Risk score:** {r['risk']['score']}/10 ({r['risk']['level']})", ""]
    lines += [f"- {x}" for x in r["risk"]["reasons"]]
    rd, vg = r["readability"], r["vagueness"]
    lines += ["", f"**Reading time:** {rd['reading_minutes']} min, {rd['difficulty']}",
              f"**Vagueness:** {vg['per_100_words']} vague terms per 100 words "
              f"(vaguer than {vg['percentile']:.0f}% of OPP-115 policies)", "", "## What it says"]
    for cat in CHECKLIST:
        icon, msg = status_for(cat, len(r["summary"][cat]))
        lines.append(f"- {icon} **{SHORT_NAMES[cat]}**: {msg}")
    return "\n".join(lines)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("🔐 About")
    st.write("Paste any privacy policy. A classic NLP model (TF-IDF + logistic regression) trained on "
             "**OPP-115** (115 policies labelled by law students) tags every paragraph with one or more "
             "of 12 data practice categories.")
    summary_file = REPORTS_DIR / "test_summary.json"
    if summary_file.exists():
        s = json.loads(summary_file.read_text())
        st.metric("Test micro F1 (unseen policies)", f"{s['micro_f1']:.2f}")
    st.markdown("**Legend**")
    st.markdown('<span style="background:#fff3a8;padding:0 4px">words behind the prediction</span><br>'
                '<span style="text-decoration:underline wavy #d9534f">vague language</span>',
                unsafe_allow_html=True)
    st.caption("Risk score is rule based and explainable. Not legal advice.")

# ---------------- input ----------------
st.title("🔐 Privacy Policy Analyzer")
st.write("Find out what an app does with your data, without reading the whole policy.")

tab_text, tab_link, tab_sample = st.tabs(["📋 Paste text", "🔗 Paste a link", "🧪 Try a sample"])
with tab_text:
    pasted = st.text_area("Privacy policy text", height=220, placeholder="Paste the full policy here...")
    run_text = st.button("Analyze text", type="primary")
with tab_link:
    url = st.text_input("Link to the privacy policy page", placeholder="https://example.com/privacy")
    st.caption("Works for normal web pages. Some sites block automatic fetching; then copy the text instead.")
    run_link = st.button("Fetch and analyze")
with tab_sample:
    sample = (ROOT / "app" / "sample_policy.txt").read_text()
    st.caption("A made up instant loan app policy.")
    st.text(sample[:600] + "...")
    run_sample = st.button("Analyze sample")

text = None
if run_text and pasted.strip():
    text = pasted
elif run_link and url.strip():
    try:
        with st.spinner("Fetching the page..."):
            text = fetch_policy(url.strip())
        if len(text.split()) < 50:
            st.error("Could not find enough text on that page. Please paste the policy text instead.")
            text = None
    except Exception as e:  # network errors, 403s, etc.
        st.error(f"Could not fetch the page ({e}). Please paste the policy text instead.")
elif run_sample:
    text = sample

if text:
    st.session_state["result"] = get_analyzer().analyze(text)

# ---------------- results ----------------
r = st.session_state.get("result")
if r:
    st.divider()
    risk, rd, vg = r["risk"], r["readability"], r["vagueness"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk score", f"{risk['score']}/10", risk["level"], delta_color="off")
    c2.metric("Reading time", f"{rd['reading_minutes']} min", f"{rd['words']} words", delta_color="off")
    c3.metric("Difficulty", rd["difficulty"].split(" (")[0], rd["difficulty"].split("(")[-1].rstrip(")"),
              delta_color="off")
    c4.metric("Vagueness", f"{vg['per_100_words']} / 100 words",
              f"vaguer than {vg['percentile']:.0f}% of policies", delta_color="off")

    with st.expander("Why this risk score?", expanded=True):
        for reason in risk["reasons"] or ["No risk points"]:
            st.write("•", reason)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("What this policy says")
        for cat in CHECKLIST:
            icon, msg = status_for(cat, len(r["summary"][cat]))
            st.write(f"{icon} **{SHORT_NAMES[cat]}**: {msg}")
    with right:
        st.subheader("Most common vague phrases")
        if vg["top_phrases"]:
            for phrase, n in vg["top_phrases"]:
                st.write(f'"{phrase}" × {n}')
        else:
            st.write("None found 🎉")
        st.download_button("⬇️ Download report (Markdown)", report_markdown(r), "privacy_report.md")

    st.subheader("Evidence, paragraph by paragraph")
    for cat in CHECKLIST + ["Practice not covered"]:
        idx = r["summary"][cat]
        if not idx:
            continue
        with st.expander(f"{SHORT_NAMES[cat]}  ({len(idx)})"):
            for i in idx:
                p = r["paragraphs"][i]
                st.markdown(highlight_html(p.text, p.spans.get(cat, []), p.vague), unsafe_allow_html=True)
                st.caption(f"confidence {p.probs[cat]:.0%} · key words: {', '.join(p.evidence.get(cat, []))}")
                st.write("")
