# Talent Market Scout: Write-up

## 1. Architecture

The agent is a LangGraph `StateGraph` over a typed `ScoutState`. Flow: `intake → (clarify ⇄ intake) → plan → fetch → (broaden → fetch) → analyze_dispatch → analyze_batch ×N → aggregate → write_brief`.

**Principle: the LLM handles language, Python handles numbers.** The LLM parses the request, plans the search, extracts skills from each posting and writes the prose. Every count, percentile, share and confidence tag is computed in `analysis.py`, so each figure in the brief traces back to real Adzuna postings.

**State, field by field**

* `raw_request`: the user's original text, kept so re-parsing after clarification starts from the source.
* `role, location, country, seniority, work_mode, currency`: the parsed request. `country` drives the Adzuna endpoint and the currency.
* `needs_clarification, questions, clarifications, clarify_rounds`: drive routing decision 1. `clarify_rounds` caps the loop at one round.
* `plan`: title variants, location and date window. `retries` and `broadened` drive routing decision 2 (max 2 retries).
* `postings, dup_removed, irrelevant_removed`: deduplicated, relevance-filtered postings and the counts reported in the run notes.
* `batch_results`: uses an `operator.add` reducer so parallel `Send` branches can append safely.
* `assumptions, warnings`: append-only logs that end up in the run notes.
* `stats, brief, brief_markdown`: computed statistics and final outputs.

**Routing.** Decision 1 (clarify or plan) and decision 2 (broaden, analyse, or go straight to aggregate if there are zero postings) are conditional edges, so routing is visible in the graph and not hidden inside nodes. The model decides how to call the `search_jobs``@tool` (one call per title variant). Analysis fans out with `Send` in batches. The brief is produced with Pydantic structured output, with retries and an optional fallback model.

**Confidence tags** depend on the sample behind a claim: High at 30 or more postings, Medium at 10 to 29, Low below 10, minus one level if the search was broadened. The thresholds are a judgement call: below about 10 a median is easily swung by one posting, and about 30 is a common rule of thumb for stable summary statistics.

## 2. Human-in-the-loop

The only pause is in the `clarify` node. If `intake` judges the request materially ambiguous (e.g. "Engineer, Texas"), it routes to `clarify`, which calls `interrupt({"questions": ...})`. The checkpointer (`MemorySaver`) saves state under the run's `thread_id`, and the CLI or Streamlit UI shows the questions. The user's answer is sent with `graph.invoke(Command(resume=answer), same_config)`.

On resume, LangGraph **re-executes the interrupted node from its beginning**, and `interrupt()` now returns the answer instead of pausing. For this reason nothing with side effects sits before `interrupt()` in that node. The answers are stored in `clarifications`, and the graph returns to `intake`, which re-parses the request with them. After one round the agent never asks again. A vague answer such as "idk" leads to stated assumptions in the run notes, which prevents infinite loops. Clear requests skip the pause entirely.

## 3. Failure modes (honest assessment)

* **Truncated descriptions.** Adzuna returns only about 500 characters of each description, so skills mentioned later are missed. Skill counts are lower bounds, and the brief says so.
* **The LLM skipping postings in large batches.** In one test (Java, Indore), a 50-posting batch returned skills for only 16 of 51 postings, undercounting every skill. I reduced the batch size and re-ask for ids the model skipped. `postings_with_skill_analysis` is reported in the stats so any remaining gap is visible.
* **Broadening dilutes the role.** To reach the minimum, the search adds adjacent titles ("Software Developer"), so "Java Software Engineer" results include non-Java roles. Confidence drops one level and the brief states it, but the numbers are less specific.
* **Seniority is not filtered.** The API has no seniority field. If the user says "junior", the postings are not restricted to junior roles, and this is noted in the run notes.
* **Stale postings.** Widening the window to 90 days in retries pulls in old ads (median age was 58 days in one run), which may already be filled.
* **No supply data.** Adzuna has no information on candidate availability, so the hiring outlook is a judgement from demand proxies (volume, recency, employer spread, pay disclosure), not a true supply/demand measurement. The prompt says this.
* **Sparse and noisy pay data.** Many postings hide salary, so pay claims often rest on few postings. Predicted salaries are ignored, and the hourly-to-annual conversion is a heuristic.
* **LLM-written prose.** Insight text is written by the model. It is told to use only numbers from the stats, but I do not yet automatically verify every figure it writes.

## 4. What's next

* **Plan-approval pause:** a second `interrupt()` after `plan` so the user can edit title variants, location and date range before any fetching.
* **Persistent checkpointer:** replace `MemorySaver` with SQLite or Postgres so paused runs survive restarts and the app can be deployed.
* **Long-term memory:** a LangGraph `Store` to remember preferences such as currency and typical locations across runs.
* **Better skills extraction:** fetch full job descriptions (with permission or via a licensed feed), use a curated skills taxonomy for normalisation, and weight skills by prominence.
* **Automatic number verification:** check every number in the generated insights against `stats` and drop or flag mismatches.
* **Evaluation:** a small set of roles with hand-labelled expected outputs to measure regressions when prompts change.
