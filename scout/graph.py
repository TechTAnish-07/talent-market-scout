"""LangGraph definition: state, nodes, routing."""
import json
import operator
import os
import re
from typing import Annotated, Optional, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from . import analysis as A
from .schemas import (Brief, BriefDraft, BatchSkills, HiringOutlook, Insight, ParsedRequest,
                      Recommendations, RunNotes, SearchPlan)
from .tools import search_jobs

BATCH_SIZE = 20
MAX_RETRIES = 2


def min_postings() -> int:
    return int(os.getenv("MIN_POSTINGS", "30"))


# ---------------------------------------------------------------- state
class ScoutState(TypedDict, total=False):
    raw_request: str
    # parsed request
    role: str
    location: str
    country: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: str
    # clarification loop
    needs_clarification: bool
    questions: list[str]
    clarifications: list[dict]          # [{"q":..., "a":...}]
    clarify_rounds: int
    # search
    plan: dict
    postings: list[dict]
    retries: int
    broadened: bool
    dup_removed: int
    irrelevant_removed: int
    # analysis (reducers: parallel Send branches append here)
    batch_results: Annotated[list[dict], operator.add]
    stats: dict
    # logs (append-only)
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    # output
    brief: dict
    brief_markdown: str


# ---------------------------------------------------------------- llm helpers
def _llm(model: str, provider: Optional[str]):
    kwargs = {} if provider == "google_genai" else {"temperature": 0}   # Gemini 2.5 ignores temperature
    return init_chat_model(model, model_provider=provider or None, **kwargs)


def _model():
    return _llm(os.getenv("LLM_MODEL", "claude-sonnet-5-5"), os.getenv("LLM_PROVIDER", "anthropic"))


_PROVIDER_KEY = {"google_genai": "GOOGLE_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def check_env() -> None:
    """Fail fast with a clear message naming any missing API key."""
    provider = os.getenv("LLM_PROVIDER", "anthropic")
    required = ["ADZUNA_APP_ID", "ADZUNA_APP_KEY"]
    if provider in _PROVIDER_KEY:
        required.append(_PROVIDER_KEY[provider])
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing required environment variable(s): {', '.join(missing)}")


def structured(schema):
    """Structured output via Pydantic, retried on malformed output, optional fallback model."""
    primary = _model().with_structured_output(schema).with_retry(stop_after_attempt=3)
    fb = os.getenv("FALLBACK_MODEL")
    if fb:
        fallback = _llm(fb, os.getenv("FALLBACK_PROVIDER")).with_structured_output(schema).with_retry(stop_after_attempt=2)
        return primary.with_fallbacks([fallback])
    return primary


# ---------------------------------------------------------------- nodes
def intake(state: ScoutState) -> dict:
    rounds = state.get("clarify_rounds", 0)
    qa = "\n".join(f"Q: {c['q']}\nA: {c['a']}" for c in state.get("clarifications", []))
    system = (
        "You parse hiring requests for a talent-market analysis. Fill the schema. "
        "Mark is_clear=False ONLY if a material ambiguity would change which postings are fetched "
        "(e.g. 'Engineer' with no discipline, or a location that could be several countries). "
        "Ask 1-3 short, specific questions then. Do not ask about things you can reasonably assume."
    )
    if rounds >= 1:
        system += (" The user has already been asked once. Set is_clear=True and make sensible assumptions "
                   "for anything still vague; list each in `assumptions`.")
    human = f"Request: {state['raw_request']}" + (f"\n\nClarifications so far:\n{qa}" if qa else "")
    p: ParsedRequest = structured(ParsedRequest).invoke([SystemMessage(system), HumanMessage(human)])
    needs = (not p.is_clear) and bool(p.questions) and rounds < 1
    return {"role": p.role, "location": p.location, "country": p.country_code.lower(),
            "seniority": p.seniority, "work_mode": p.work_mode,
            "currency": p.currency or A.CURRENCY.get(p.country_code.lower(), "USD"),
            "needs_clarification": needs, "questions": p.questions[:3] if needs else [],
            "assumptions": p.assumptions}


def clarify(state: ScoutState) -> dict:
    """Human-in-the-loop pause. Nothing with side effects before interrupt(): on resume this node re-runs."""
    answer = interrupt({"questions": state["questions"]})
    if isinstance(answer, list):
        pairs = [{"q": q, "a": str(a)} for q, a in zip(state["questions"], answer)]
    else:
        pairs = [{"q": " | ".join(state["questions"]), "a": str(answer)}]
    return {"clarifications": state.get("clarifications", []) + pairs,
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}


def route_after_intake(state: ScoutState) -> str:
    return "clarify" if state.get("needs_clarification") else "plan"


def plan(state: ScoutState) -> dict:
    system = ("Draft a job-postings search plan. Give 2-4 realistic title variants (synonyms, common alternative "
              "titles), the location string for the API, max_days_old (default 30) and target_postings (~100).")
    human = json.dumps({k: state.get(k) for k in ("role", "location", "seniority", "work_mode")})
    sp: SearchPlan = structured(SearchPlan).invoke([SystemMessage(system), HumanMessage(human)])
    return {"plan": sp.model_dump(), "retries": 0, "postings": [], "broadened": False}


def route_after_plan(state: ScoutState) -> str:
    return "fetch" if os.getenv("AUTO_APPROVE_PLAN") == "1" else "review_plan"


def review_plan(state: ScoutState) -> dict:
    """Optional second pause: let the user approve or edit the search plan before fetching."""
    resp = interrupt({"plan": state["plan"]})
    if isinstance(resp, dict):
        merged = {**state["plan"], **{k: v for k, v in resp.items() if v}}
        return {"plan": merged}
    if isinstance(resp, str) and resp.strip() and resp.strip().lower() not in {"ok", "yes", "y", "approve"}:
        variants = [v.strip() for v in resp.split(",") if v.strip()]
        if variants:
            return {"plan": {**state["plan"], "title_variants": variants[:4]}}
    return {}


def fetch(state: ScoutState) -> dict:
    """The model decides how to call search_jobs (one call per title variant); we execute and merge."""
    pl = state["plan"]
    llm = _model().bind_tools([search_jobs])
    msg = llm.invoke([
        SystemMessage("Fetch job postings by calling search_jobs once per title variant in the plan "
                      "(max 4 calls). Use pages=2 normally, pages=3 if the plan targets >150 postings."),
        HumanMessage(json.dumps({**pl, "country": state["country"]})),
    ])
    calls = msg.tool_calls or [{"name": "search_jobs", "args": {"what": v}} for v in pl["title_variants"][:4]]
    new, warns = [], []
    for c in calls[:4]:
        args = {**c["args"], "country": state["country"]}   # guardrail: country comes from the parsed request
        args.setdefault("where", pl["where"]); args.setdefault("max_days_old", pl["max_days_old"])
        res = search_jobs.invoke(args)
        new += res["postings"]
        if res["error"]:
            warns.append(f"Jobs API issue: {res['error']}")
    merged, removed = A.dedupe(state.get("postings", []) + new)
    relevant = [p for p in merged if A.is_relevant(p, pl["title_variants"])]
    return {"postings": relevant, "dup_removed": state.get("dup_removed", 0) + removed,
            "irrelevant_removed": len(merged) - len(relevant), "warnings": warns}


def route_after_fetch(state: ScoutState) -> str:
    n = len(state.get("postings", []))
    if n < min_postings() and state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    return "analyze_dispatch" if n else "aggregate"


def broaden(state: ScoutState) -> dict:
    system = ("Too few postings were found. Broaden the search plan: add alternative/adjacent title variants, "
              "drop seniority words, widen max_days_old (cap 90) and, if the location is a small town, use the "
              "nearest large city or region. Return the full new plan.")
    human = json.dumps({"current_plan": state["plan"], "found": len(state.get("postings", [])),
                        "attempt": state.get("retries", 0) + 1})
    sp: SearchPlan = structured(SearchPlan).invoke([SystemMessage(system), HumanMessage(human)])
    note = f"Search broadened (attempt {state.get('retries', 0) + 1}): {sp.title_variants}, {sp.where}, {sp.max_days_old}d"
    return {"plan": sp.model_dump(), "retries": state.get("retries", 0) + 1, "broadened": True,
            "warnings": [note]}


def analyze_dispatch(state: ScoutState) -> dict:
    return {}   # fan-out happens on the conditional edge below


def fan_out(state: ScoutState):
    ps = state["postings"]
    return [Send("analyze_batch", {"batch": ps[i:i + BATCH_SIZE], "role": state["role"]})
            for i in range(0, len(ps), BATCH_SIZE)]


def analyze_batch(payload: dict) -> dict:
    """One parallel branch: extract canonical skills for up to BATCH_SIZE postings."""
    batch = payload["batch"]
    system = (f"For each job posting for '{payload['role']}', list up to 12 hard skills, tools, technologies or "
              "certifications explicitly mentioned. Use canonical names (PostgreSQL not Postgres). No soft skills, "
              "no generic words. Return every posting id exactly as given; empty list if none.")
    try:
        found: dict = {}
        for _ in range(2):                      # 2nd pass re-asks only for ids the model skipped
            todo = [p for p in batch if p["id"] not in found]
            if not todo:
                break
            text = "\n\n".join(f"[{p['id']}] {p['title']}\n{p['description'][:700]}" for p in todo)
            out = structured(BatchSkills).invoke([SystemMessage(system), HumanMessage(text)])
            valid = {p["id"] for p in todo}
            found.update({i.id: i.skills for i in out.items if i.id in valid})
        return {"batch_results": [{"skills": found}]}
    except Exception as e:
        return {"batch_results": [{"skills": {}}],
                "warnings": [f"Skill extraction failed for a batch of {len(batch)} postings: {type(e).__name__}"]}


def aggregate(state: ScoutState) -> dict:
    skills: dict[str, list[str]] = {}
    for r in state.get("batch_results", []):
        skills.update(r["skills"])
    return {"stats": A.compute_stats(state.get("postings", []), skills, state["country"])}


def _ungrounded_numbers(statement: str, stats: dict) -> list[str]:
    """Return any numbers in an insight statement that do not trace back to stats."""
    raw_stats = json.dumps(stats)
    allowed = set(re.findall(r"\d+(?:\.\d+)?", raw_stats))
    # Also allow rounded percentages (e.g. 0.57 -> 57%) and common window/percentile labels
    for m in re.findall(r"0\.(\d+)", raw_stats):
        allowed.add(str(round(float(f"0.{m}") * 100)))
    allowed.update({"1", "2", "3", "7", "25", "50", "75"})
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", statement)
    return [num for num in re.findall(r"\d+(?:\.\d+)?", cleaned) if num not in allowed]


def write_brief(state: ScoutState) -> dict:
    from .render import to_markdown
    stats, n = state["stats"], len(state.get("postings", []))
    sal = stats["salary"]
    notes = RunNotes(
        questions_and_answers=state.get("clarifications", []),
        postings_fetched=n + state.get("irrelevant_removed", 0) + state.get("dup_removed", 0),
        postings_analysed=n, duplicates_removed=state.get("dup_removed", 0),
        irrelevant_removed=state.get("irrelevant_removed", 0), search_retries=state.get("retries", 0),
        salary_outliers_dropped=sal.get("outliers_dropped", 0),
        assumptions=A.dedupe_assumptions(state.get("assumptions", [])),
        warnings=list(dict.fromkeys(state.get("warnings", []))))
    if state.get("seniority"):
        notes.assumptions.append(
            f"Seniority '{state['seniority']}' was noted, but postings are not filtered by level (the API has no seniority field)."
        )

    if n == 0:
        brief = Brief(role=state["role"], location=state["location"],
                      summary="No relevant postings could be retrieved, so no market assessment is possible.",
                      insights=[], recommendations=Recommendations(suggested_title=state["role"], top_skills=[]),
                      hiring_outlook=HiringOutlook(label=None, reason="No data (see run notes for API issues)."),
                      run_notes=notes, stats=stats)
    else:
        system = (
            "You write a talent market brief for the hiring role given in the input JSON. Use ONLY the numbers in the stats JSON; "
            "never invent figures. You have no candidate-supply data, so judge the hiring outlook only from demand "
            "proxies (posting volume, recency, employer concentration, pay disclosure, skill breadth) and say which. "
            "Favourable = demand modest relative to talent / pay standard; Competitive = many employers chasing a "
            "common profile; Hard to fill = scarce talent or heavy demand. For each insight set supporting_postings to "
            "the count the claim rests on (e.g. salary_n_disclosed for pay claims). Mention sparse pay disclosure if low. "
            "For employer or demand insights, supporting_postings = relevant_postings. "
            "For skill insights, supporting_postings must equal that skill's postings value in stats.skills. "
            "Skill counts are LOWER BOUNDS because the API truncates job descriptions; say so once. "
            "The postings are NOT filtered by seniority, so never describe them as junior/senior roles; "
            "if broadened_search is true, say the search was broadened to adjacent titles and that postings include adjacent roles, not only the requested title. "
            "Mention posting freshness if median_age_days is above 30. "
            "suggested_title must be a realistic job-ad title (e.g. 'Data Analyst'), never a report name. "
            f"Report pay in {sal['currency']} {sal['period']}.")
        human = json.dumps({"role": state["role"], "location": state["location"], "seniority": state.get("seniority"),
                            "broadened_search": state.get("broadened"), "stats": stats}, default=str)
        d: BriefDraft = structured(BriefDraft).invoke([SystemMessage(system), HumanMessage(human)])
        known = {s["skill"].lower(): s["skill"] for s in stats["skills"]}
        top = [known[s.lower()] for s in d.top_skills if s.lower() in known] or [s["skill"] for s in stats["skills"][:6]]
        insights = []
        for i in d.insights:
            bad = _ungrounded_numbers(i.statement, stats)
            if bad:
                notes.warnings.append(f"Dropped insight with ungrounded number(s) {bad}: {i.statement}")
                continue
            # Confidence reflects the size of the sample the claim was computed from (not how many matched)
            base = (sal["n_disclosed"] if i.category == "compensation"
                    else stats["postings_with_skill_analysis"] if i.category == "skills" else n)
            k = max(0, min(i.supporting_postings, base))
            insights.append(Insight(statement=i.statement, category=i.category, supporting_postings=k,
                                    confidence=A.confidence(base, state.get("broadened", False))))
        has_pay = sal["n_disclosed"] >= 5
        brief = Brief(
            role=state["role"], location=state["location"], summary=d.summary, insights=insights,
            recommendations=Recommendations(
                suggested_title=d.suggested_title, top_skills=top, salary_currency=sal["currency"],
                salary_band_low=sal.get("p25") if has_pay else None,   # numbers come from Python, not the LLM
                salary_band_high=sal.get("p75") if has_pay else None),
            hiring_outlook=HiringOutlook(label=d.outlook_label, reason=d.outlook_reason),
            run_notes=notes, stats=stats)
    data = brief.model_dump()
    return {"brief": data, "brief_markdown": to_markdown(brief)}


# ---------------------------------------------------------------- graph
def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name, fn in [("intake", intake), ("clarify", clarify), ("plan", plan), ("review_plan", review_plan),
                     ("fetch", fetch), ("broaden", broaden), ("analyze_dispatch", analyze_dispatch),
                     ("analyze_batch", analyze_batch), ("aggregate", aggregate), ("write_brief", write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, {"clarify": "clarify", "plan": "plan"})  # decision 1
    g.add_edge("clarify", "intake")            # re-parse with the answers
    g.add_conditional_edges("plan", route_after_plan, {"review_plan": "review_plan", "fetch": "fetch"})
    g.add_edge("review_plan", "fetch")
    g.add_conditional_edges("fetch", route_after_fetch,                                           # decision 2
                            {"broaden": "broaden", "analyze_dispatch": "analyze_dispatch", "aggregate": "aggregate"})
    g.add_edge("broaden", "fetch")
    g.add_conditional_edges("analyze_dispatch", fan_out, ["analyze_batch"])   # parallel batches via Send
    g.add_edge("analyze_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
