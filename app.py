"""Streamlit UI. Run: streamlit run app.py
Handles the human-in-the-loop pause: when the graph interrupts, the questions are shown as a form and
the answers resume the SAME thread via Command(resume=...)."""
import json
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()
from scout.graph import build_graph  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
st.title("🔎 Talent Market Scout")
st.caption("Turn a hiring request into an evidence-backed talent market brief.")

ss = st.session_state
if "graph" not in ss:                      # one graph + MemorySaver per browser session
    ss.graph = build_graph()
    ss.thread_id = None
    ss.questions = None                    # set while the graph is paused
    ss.result = None
    ss.error = None


def handle(result: dict):
    """Inspect a graph result: either paused (interrupt) or finished."""
    if "__interrupt__" in result:
        ss.questions = result["__interrupt__"][0].value["questions"]
        ss.result = None
    else:
        ss.questions = None
        ss.result = result


def start(request: str):
    ss.thread_id, ss.error, ss.result, ss.questions = str(uuid.uuid4()), None, None, None
    cfg = {"configurable": {"thread_id": ss.thread_id}}
    try:
        with st.spinner("Scouting the market..."):
            handle(ss.graph.invoke({"raw_request": request}, cfg))
    except Exception as e:
        ss.error = f"{type(e).__name__}: {e}"


def resume(answer: str):
    cfg = {"configurable": {"thread_id": ss.thread_id}}
    try:
        with st.spinner("Resuming with your answers..."):
            handle(ss.graph.invoke(Command(resume=answer), cfg))
    except Exception as e:
        ss.error = f"{type(e).__name__}: {e}"


# ---- request form
with st.form("request"):
    c1, c2 = st.columns(2)
    role = c1.text_input("Role", placeholder="Data Analyst")
    loc = c2.text_input("Location", placeholder="Bangalore")
    extra = st.text_input("Optional details", placeholder="senior, remote, currency INR")
    go = st.form_submit_button("Generate brief", type="primary")
if go:
    if not role.strip() or not loc.strip():
        st.warning("Please enter both a role and a location.")
    else:
        start(f"{role.strip()}, {loc.strip()}" + (f". {extra.strip()}" if extra.strip() else ""))

if ss.error:
    st.error(f"Something went wrong: {ss.error}. Check your API keys in .env and try again.")

# ---- the pause: clarifying questions
if ss.questions:
    st.info("I need a bit more information before searching.")
    with st.form("clarify"):
        answers = [st.text_input(f"{i}. {q}", key=f"ans_{i}") for i, q in enumerate(ss.questions, 1)]
        sub = st.form_submit_button("Continue", type="primary")
    if sub:
        resume(" ; ".join(f"{i}) {a}" for i, a in enumerate(answers, 1) if a.strip()) or "No answer given")
        st.rerun()

# ---- the brief
if ss.result:
    brief = ss.result["brief"]
    t1, t2, t3 = st.tabs(["Brief", "Stats", "JSON"])
    with t1:
        st.markdown(ss.result["brief_markdown"])
    with t2:
        s = brief["stats"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Postings analysed", s["demand"]["relevant_postings"])
        m2.metric("Pay disclosed", f"{int(s['salary']['disclosure_rate'] * 100)}%")
        m3.metric("Distinct employers", s["demand"]["distinct_employers"])
        if s["skills"]:
            st.subheader("Top skills (share of postings)")
            st.bar_chart({x["skill"]: x["share"] for x in s["skills"]})
        if s["demand"]["top_employers"]:
            st.subheader("Top hiring employers")
            st.dataframe([{"employer": e, "postings": n} for e, n in s["demand"]["top_employers"]],
                         hide_index=True)
    with t3:
        st.json(brief)
    d1, d2 = st.columns(2)
    d1.download_button("Download Markdown", ss.result["brief_markdown"], "brief.md")
    d2.download_button("Download JSON", json.dumps(brief, indent=2, default=str), "brief.json")
