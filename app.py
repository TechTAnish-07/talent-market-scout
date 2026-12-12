"""Streamlit UI. Run: streamlit run app.py
Handles the human-in-the-loop pause: when the graph interrupts, the questions are shown as a form and
the answers resume the SAME thread via Command(resume=...)."""
import json
import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()
from scout.graph import _PROVIDER_KEY, build_graph, check_env  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
st.title("🔎 Talent Market Scout")
st.caption("Turn a hiring request into an evidence-backed talent market brief.")

ss = st.session_state
if "graph" not in ss:                      # one graph + MemorySaver per browser session
    ss.graph = build_graph()
    ss.server_env = {k: os.environ.get(k) for k in (*_PROVIDER_KEY.values(), "ADZUNA_APP_ID", "ADZUNA_APP_KEY")}
    ss.thread_id = None
    ss.questions = None                    # set while paused at clarify()
    ss.plan = None                         # set while paused at review_plan()
    ss.result = None
    ss.error = None


def apply_ui_keys(llm_key: str, adzuna_id: str, adzuna_key: str) -> None:
    """Apply client-supplied UI keys with priority over server .env keys."""
    provider_var = _PROVIDER_KEY.get(os.getenv("LLM_PROVIDER", "anthropic"), "GOOGLE_API_KEY")
    for env_var, val in ((provider_var, llm_key), ("ADZUNA_APP_ID", adzuna_id), ("ADZUNA_APP_KEY", adzuna_key)):
        cleaned = val.strip()
        if cleaned:
            os.environ[env_var] = cleaned
        elif ss.server_env.get(env_var):
            os.environ[env_var] = ss.server_env[env_var]
        else:
            os.environ.pop(env_var, None)


with st.sidebar:
    st.subheader("🔑 API Keys (Optional)")
    st.caption("Leave blank to use server `.env` keys. Keys entered here take priority.")
    ui_llm_key = st.text_input("LLM API Key", type="password", placeholder="Overrides GOOGLE_API_KEY / provider key")
    ui_adzuna_id = st.text_input("Adzuna App ID", type="password", placeholder="Overrides ADZUNA_APP_ID")
    ui_adzuna_key = st.text_input("Adzuna App Key", type="password", placeholder="Overrides ADZUNA_APP_KEY")
    active = [name for name, val in (("LLM", ui_llm_key), ("Adzuna ID", ui_adzuna_id), ("Adzuna Key", ui_adzuna_key)) if val.strip()]
    st.caption(f"Using UI override for: {', '.join(active)}" if active else "Using server `.env` keys.")


def handle(result: dict):
    """Inspect a graph result: either paused (interrupt) or finished."""
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        ss.questions = payload.get("questions")
        ss.plan = payload.get("plan")
        ss.result = None
    else:
        ss.questions = None
        ss.plan = None
        ss.result = result


def start(request: str):
    ss.thread_id, ss.error, ss.result, ss.questions, ss.plan = str(uuid.uuid4()), None, None, None, None
    cfg = {"configurable": {"thread_id": ss.thread_id}, "max_concurrency": 3}
    try:
        apply_ui_keys(ui_llm_key, ui_adzuna_id, ui_adzuna_key)
        check_env()
        with st.spinner("Scouting the market..."):
            handle(ss.graph.invoke({"raw_request": request}, cfg))
    except Exception as e:
        ss.error = f"{type(e).__name__}: {e}"


def resume(answer):
    cfg = {"configurable": {"thread_id": ss.thread_id}, "max_concurrency": 3}
    try:
        apply_ui_keys(ui_llm_key, ui_adzuna_id, ui_adzuna_key)
        with st.spinner("Resuming..."):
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

# ---- the second pause: plan approval
if ss.plan:
    st.info("Review or edit the search plan before fetching postings.")
    with st.form("review_plan"):
        titles = st.text_input("Title variants (comma-separated)", value=", ".join(ss.plan["title_variants"]))
        where = st.text_input("Location", value=ss.plan["where"])
        days = st.number_input("Max days old", min_value=1, max_value=90, value=int(ss.plan["max_days_old"]))
        ok = st.form_submit_button("Approve & Fetch", type="primary")
    if ok:
        variants = [t.strip() for t in titles.split(",") if t.strip()][:4] or ss.plan["title_variants"]
        resume({"title_variants": variants, "where": where.strip(), "max_days_old": int(days)})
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
