# Talent Market Scout Agent — Technical Writeup

## 1. Architecture & State (`scout/graph.py`)
The agent is a LangGraph `StateGraph` typed with `ScoutState(TypedDict, total=False)`:
- **Parsed request** (`role`, `location`, `country`, `seniority`, `work_mode`, `currency`): normalized by `intake` via Pydantic `ParsedRequest` so downstream nodes and Adzuna queries use consistent parameters.
- **Clarification loop** (`needs_clarification`, `questions`, `clarifications`, `clarify_rounds`): tracks whether `intake` found a material ambiguity, caps clarification at 1 round (`clarify_rounds < 1`), and preserves Q&A pairs for `run_notes`.
- **Search & retry loop** (`plan`, `postings`, `retries`, `broadened`, `dup_removed`, `irrelevant_removed`): holds the `SearchPlan`, deduplicated/relevance-filtered postings, and retry counters for `route_after_fetch` (`MIN_POSTINGS=30`, `MAX_RETRIES=2`).
- **Parallel batch analysis** (`batch_results: Annotated[list[dict], operator.add]`, `stats`): `fan_out` dispatches `Send("analyze_batch", ...)` per 50-posting slice; `operator.add` merges parallel branch outputs before `aggregate` runs deterministic Python stats (`scout/analysis.py`).
- **Logs & output** (`assumptions`, `warnings` with `operator.add`; `brief`, `brief_markdown`): append-only audit trail and final Pydantic `Brief` + Markdown rendering (`scout/render.py`).

## 2. Human-in-the-Loop (`interrupt` & `Command(resume=...)`)
- **Where it pauses**:
  1. `clarify`: when `intake` sets `needs_clarification=True`, `clarify` calls `interrupt({"questions": state["questions"]})`.
  2. `review_plan`: unless `AUTO_APPROVE_PLAN=1`, `review_plan` calls `interrupt({"plan": state["plan"]})` so the user can edit title variants, location, or `max_days_old` before hitting Adzuna.
- **How resume works**: `MemorySaver` checkpoints state by `thread_id`. Both CLI (`main.py`) and Streamlit (`app.py`) inspect `result["__interrupt__"]` and call `graph.invoke(Command(resume=answer), cfg)` on the *same* `thread_id`.
- **Why the node re-runs from the start**: LangGraph's `interrupt()` suspends execution by raising an internal interrupt signal and replays the node from line 1 on resume, returning the `resume` value from `interrupt(...)`. Therefore, neither `clarify` nor `review_plan` performs side effects before `interrupt()`.

## 3. Observed Failure Modes & Mitigations
- **Role/audience prompt confusion**: An earlier prompt ("brief for a customer-success manager") caused Gemini to output `"Customer Success Manager"` as `suggested_title` for `"Engineer, Texas"`. Fixed by referencing the role from the input JSON.
- **Parallel quota / rate limits**: `search_jobs` uses exponential backoff (1s, 2s) on HTTP 429/5xx; `analyze_batch` catches exceptions per batch so partial failures warn rather than crash, and `max_concurrency=3` limits parallel Gemini calls.
- **Vague answers & zero results**: Answering `"idk"` proceeds after 1 round with explicit deduplicated assumptions; 0 postings bypasses `analyze_batch` and produces a brief with `hiring_outlook.label = None`.
- **Salary outliers & ungrounded insights**: Monthly/typo salaries below per-country annual floors or >10× median are dropped and counted; insights with numbers absent from `stats` are dropped with a warning.

## 4. What's Next
- Persist checkpoints and user preferences (e.g. preferred currency) with a durable checkpointer / `InMemoryStore` across sessions.
- Fetch full job descriptions where available to reduce skill under-counting.
- Add live streaming progress updates in Streamlit during `Send` batch execution.
