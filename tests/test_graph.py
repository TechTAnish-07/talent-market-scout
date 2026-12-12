from types import SimpleNamespace
from unittest.mock import patch
import pytest
from langgraph.types import Command

from scout import graph as G
from scout.schemas import BatchSkills, BriefDraft, InsightDraft, ParsedRequest, PostingSkills, SearchPlan


def test_clarify_vs_skip_routing():
    assert G.route_after_intake({"needs_clarification": True}) == "clarify"
    assert G.route_after_intake({"needs_clarification": False}) == "plan"


def test_broaden_vs_analyze_routing(monkeypatch):
    monkeypatch.setenv("MIN_POSTINGS", "30")
    assert G.route_after_fetch({"postings": [{}] * 5, "retries": 0}) == "broaden"
    assert G.route_after_fetch({"postings": [{}] * 5, "retries": 2}) == "analyze_dispatch"
    assert G.route_after_fetch({"postings": [], "retries": 2}) == "aggregate"
    assert G.route_after_fetch({"postings": [{}] * 30, "retries": 0}) == "analyze_dispatch"


def test_check_env_names_missing_var(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        G.check_env()


def _fake_structured(schema):
    class Runner:
        def invoke(self, msgs):
            if schema is ParsedRequest:
                txt = msgs[1].content
                if "Clarifications so far" not in txt and "Engineer, Texas" in txt:
                    return ParsedRequest(role="Engineer", location="Texas", country_code="us", currency="USD",
                                         is_clear=False, questions=["Which discipline?"], assumptions=["Assumed US"])
                return ParsedRequest(role="Software Engineer", location="Texas", country_code="us", currency="USD",
                                     is_clear=True, questions=[], assumptions=["Assumed United States based on Texas"])
            if schema is SearchPlan:
                return SearchPlan(title_variants=["Software Engineer"], where="Texas", max_days_old=30, target_postings=100)
            if schema is BatchSkills:
                ids = [line.split("]")[0][1:] for line in msgs[1].content.splitlines() if line.startswith("[")]
                return BatchSkills(items=[PostingSkills(id=pid, skills=["Python", "SQL"]) for pid in ids])
            if schema is BriefDraft:
                return BriefDraft(
                    summary="Market brief for Software Engineer in Texas.",
                    insights=[
                        InsightDraft(statement="There are 220 relevant postings across 1 distinct employers.",
                                     category="demand", supporting_postings=220),
                        InsightDraft(statement="Hallucinated 999999 postings claim.",
                                     category="demand", supporting_postings=10),
                    ],
                    suggested_title="Software Engineer",
                    top_skills=["Python", "SQL"],
                    outlook_label="Competitive",
                    outlook_reason="Steady demand across employers.",
                )
            raise AssertionError(schema)
    return Runner()


def test_interrupt_resume_and_batching_over_200(monkeypatch):
    monkeypatch.setenv("MIN_POSTINGS", "30")
    monkeypatch.delenv("AUTO_APPROVE_PLAN", raising=False)

    postings = [
        {"id": str(i), "title": "Software Engineer", "company": f"Acme {i}", "location": "Texas",
         "description": "Python and SQL required", "created": "2026-12-10T00:00:00Z",
         "salary_min": 120000, "salary_max": 140000, "salary_predicted": False, "url": "http://x"}
        for i in range(220)
    ]

    class FakeToolLLM:
        def bind_tools(self, tools):
            return self
        def invoke(self, msgs):
            return SimpleNamespace(tool_calls=[{"name": "search_jobs", "args": {"what": "Software Engineer"}}])

    with patch.object(G, "structured", side_effect=_fake_structured), \
         patch.object(G, "_model", return_value=FakeToolLLM()), \
         patch.object(G.search_jobs, "func", return_value={"postings": postings, "total_available": 220, "error": None}):
        graph = G.build_graph()
        cfg = {"configurable": {"thread_id": "t-1"}, "max_concurrency": 3}

        # 1. Pauses at clarify()
        r1 = graph.invoke({"raw_request": "Engineer, Texas"}, cfg)
        assert "__interrupt__" in r1 and "questions" in r1["__interrupt__"][0].value

        # 2. Resumes same thread -> pauses at review_plan()
        r2 = graph.invoke(Command(resume="Software"), cfg)
        assert "__interrupt__" in r2 and "plan" in r2["__interrupt__"][0].value

        # 3. Resumes same thread -> completes 11 batches (220 postings, BATCH_SIZE=20) + drops ungrounded insight
        r3 = graph.invoke(Command(resume=""), cfg)
        b = r3["brief"]
        assert b["run_notes"]["postings_analysed"] == 220
        assert b["stats"]["postings_with_skill_analysis"] == 220
        assert len(r3["batch_results"]) == 11
        assert len(b["insights"]) == 1  # ungrounded 999999 insight was dropped
        assert any("999999" in w for w in b["run_notes"]["warnings"])


def test_zero_postings_graceful_brief(monkeypatch):
    monkeypatch.setenv("AUTO_APPROVE_PLAN", "1")
    class FakeToolLLM:
        def bind_tools(self, tools):
            return self
        def invoke(self, msgs):
            return SimpleNamespace(tool_calls=[{"name": "search_jobs", "args": {"what": "Quantum Llama"}}])

    with patch.object(G, "structured", side_effect=_fake_structured), \
         patch.object(G, "_model", return_value=FakeToolLLM()), \
         patch.object(G.search_jobs, "func", return_value={"postings": [], "total_available": 0, "error": "HTTP 404"}):
        graph = G.build_graph()
        res = graph.invoke({"raw_request": "Quantum Llama, Reykjavik"}, {"configurable": {"thread_id": "t-0"}})
        b = res["brief"]
        assert b["run_notes"]["postings_analysed"] == 0
        assert b["hiring_outlook"]["label"] is None
        assert b["run_notes"]["search_retries"] == 2


def test_analyze_batch_retries_skipped_ids():
    calls = []

    class TwoPassRunner:
        def invoke(self, msgs):
            ids = [line.split("]")[0][1:] for line in msgs[1].content.splitlines() if line.startswith("[")]
            calls.append(ids)
            if len(calls) == 1:
                return BatchSkills(items=[PostingSkills(id=ids[0], skills=["Java"])])  # skips ids[1]
            return BatchSkills(items=[PostingSkills(id=pid, skills=["Spring"]) for pid in ids])

    batch = [
        {"id": "p1", "title": "Java Dev", "description": "Java"},
        {"id": "p2", "title": "Java Dev", "description": "Spring"},
    ]
    with patch.object(G, "structured", return_value=TwoPassRunner()):
        res = G.analyze_batch({"batch": batch, "role": "Java Engineer"})
    assert calls == [["p1", "p2"], ["p2"]]
    assert res["batch_results"][0]["skills"] == {"p1": ["Java"], "p2": ["Spring"]}


def test_seniority_assumption_and_postings_fetched():
    state = {
        "role": "Java Engineer", "location": "Indore", "country": "in", "seniority": "junior",
        "postings": [], "irrelevant_removed": 5, "dup_removed": 32, "retries": 2,
        "stats": {"demand": {"relevant_postings": 0}, "salary": {"n_disclosed": 0, "currency": "INR", "period": "per year"},
                  "skills": [], "postings_with_skill_analysis": 0},
    }
    res = G.write_brief(state)
    rn = res["brief"]["run_notes"]
    assert rn["postings_fetched"] == 37
    assert any("junior" in a and "not filtered by level" in a for a in rn["assumptions"])
