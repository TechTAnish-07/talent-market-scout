# Demo Script (2–3 Minutes)

## Spoken Walkthrough
1. **Problem & Architecture (25s)**: "Talent Market Scout turns a short hiring request into an evidence-backed market brief using LangGraph, Gemini, and the Adzuna Jobs API. The core design principle is strict separation of concerns: the LLM handles language—parsing, planning, skill extraction, and prose—while Python computes every count, percentile, and confidence tag so every number traces back to real postings."
2. **State & Graph Flow (30s)**: "The `StateGraph` is typed with `ScoutState`. `intake` parses the request into a Pydantic `ParsedRequest`. If there's a material ambiguity like `'Engineer, Texas'`, a conditional edge routes to `clarify`, which pauses via `interrupt()`. After `plan`, an optional `review_plan` pause lets the user tweak title variants before `fetch`."
3. **Human-in-the-Loop Resume (20s)**: "When the user answers in CLI or Streamlit, `Command(resume=...)` resumes the exact same `thread_id` backed by `MemorySaver`. Because LangGraph replays the interrupted node from the top on resume, `clarify` has no side effects before `interrupt()`, and `clarify_rounds` caps clarification at 1 round so vague answers like `'idk'` never loop."
4. **Tool Calling & Broadening Loop (20s)**: "`fetch` binds `search_jobs` as a LangChain `@tool` to the model, enforces the parsed `country` guardrail, deduplicates postings, and filters off-topic titles. If fewer than 30 relevant postings return, a conditional edge routes to `broaden` up to 2 retries."
5. **Parallel `Send` Batches & Structured Output (25s)**: "Postings are fanned out in batches of 50 via LangGraph's `Send` API to `analyze_batch`, which merges extracted skills into `batch_results` using an `operator.add` reducer. `aggregate` computes deterministic stats, and `write_brief` produces a Pydantic `BriefDraft`, attaches Python-computed salary bands and sample-based confidence tags, and verifies insight numbers against `stats`."
6. **Live Run (30s)**: Run `python main.py "Data Analyst, Bangalore"` (clear path) or `streamlit run app.py` with `"Engineer, Texas"` (pause -> resume -> Brief / Stats / JSON tabs + downloads).

---

## 10 Likely Interview Questions & Answers

1. **Why `MemorySaver` instead of a database checkpointer?**
   It keeps local CLI and single-session Streamlit setup zero-config while supporting full `thread_id` persistence for `interrupt()`/`Command(resume=...)`. Swapping to `SqliteSaver` or `PostgresSaver` is a one-line change in `build_graph(checkpointer=...)`.
2. **Why does Python compute all numbers instead of letting the LLM summarize?**
   LLMs hallucinate counts and percentiles. Computing stats in `scout/analysis.py` guarantees 100% traceability, and `write_brief` even post-checks insight numbers against `stats` JSON.
3. **How were the confidence thresholds (`High >= 30`, `Medium 10-29`, `Low < 10`) chosen?**
   30 is a standard practical threshold for stable summary statistics (median/IQR); 10–29 gives directional signal with wider variance; <10 is anecdotal. Broadened searches step down one level because postings reflect adjacent titles.
4. **Why is confidence computed from the sample base (`n_disclosed` / `postings_with_skill_analysis`) rather than the match count?**
   A skill appearing in 5 of 79 postings is a reliable estimate of prevalence (High), whereas a median salary computed from 7 disclosed postings has a small sample base (Low) regardless of total postings.
5. **What happens on Adzuna or Gemini API failures?**
   `tools.py` retries HTTP 429/5xx/timeouts with exponential backoff (1s, 2s) and returns partial results plus an error string. `analyze_batch` catches exceptions per batch so other batches still succeed, and 0 postings still produces a valid brief with `hiring_outlook.label = None`.
6. **Why use a conditional edge for `broaden` instead of a `while` loop inside `fetch`?**
   A conditional edge (`route_after_fetch`) makes the retry state visible in LangGraph checkpoints, inspectable in traces, and cleanly bounded by `MAX_RETRIES = 2`.
7. **What does `Send` do in `fan_out`?**
   `Send("analyze_batch", payload)` dynamically spawns N parallel branch invocations at runtime (one per 50-posting slice), and `operator.add` on `batch_results` safely reduces their outputs before `aggregate`.
8. **Why does `clarify` re-run from the start on `Command(resume=...)`?**
   LangGraph implements `interrupt()` by suspending graph execution and replaying the node from line 1 when resumed, injecting the resume payload as the return value of `interrupt()`.
9. **How do you prevent duplicate postings and off-topic results?**
   `A.dedupe()` deduplicates by both posting `id` and normalized `(title, company, location)` tuple; `A.is_relevant()` requires ≥50% token overlap with at least one planned title variant.
10. **How do you handle salary edge cases (hourly, predicted, monthly INR, outliers)?**
    Adzuna-predicted salaries are ignored; sub-threshold values in hourly countries are multiplied by 2080; values below per-country annual floors (e.g. 120,000 INR) or >10× the median are dropped as outliers and logged in `run_notes`.
