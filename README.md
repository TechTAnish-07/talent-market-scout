# Talent Market Scout Agent

A human-in-the-loop LangGraph + LangChain agent that turns a hiring request (e.g. `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into an evidence-backed talent market brief (demand, compensation, skills, hiring outlook) from real Adzuna job postings.

## Graph Architecture

```
START → intake ─(unclear, round 0)→ clarify [interrupt] → intake
           └(clear or round ≥1)→ plan ─(AUTO_APPROVE_PLAN != 1)→ review_plan [interrupt] → fetch
                                   └(AUTO_APPROVE_PLAN == 1)──────────────────────────────→ fetch
fetch ─(postings < MIN_POSTINGS & retries < 2)→ broaden → fetch
   ├──(postings > 0)→ analyze_dispatch ─Send×N→ analyze_batch → aggregate → write_brief → END
   └──(postings == 0)──────────────────────────────────────────→ aggregate → write_brief → END
```

## Design Decisions
- **LLM does language, Python does numbers**: The LLM parses requests, drafts search plans, extracts per-posting hard skills, and writes narrative prose. Python (`scout/analysis.py`) computes every count, percentile, disclosure rate, and confidence tag so every figure traces back to real postings.
- **Confidence thresholds**: `High` (≥30 postings in the relevant sample base), `Medium` (10–29), `Low` (<10). If the search had to be broadened to adjacent titles, confidence is stepped down one level. Compensation insights use `n_disclosed` as their sample base; skill insights use `postings_with_skill_analysis`; demand insights use `relevant_postings`.
- **Traceability guard**: `write_brief` cross-checks numbers in generated insight statements against the `stats` JSON and drops any insight with ungrounded numbers, recording a warning in `run_notes`.
- **Human-in-the-loop**: Uses `interrupt()` + `Command(resume=...)` with `MemorySaver` on a single `thread_id`. `clarify` pauses when a request is materially ambiguous (max 1 round); `review_plan` pauses before fetching so the user can approve or edit title variants, location, and lookback window (skippable via `AUTO_APPROVE_PLAN=1`).
- **Salary robustness**: Adzuna-predicted salaries are ignored; sub-threshold values in hourly markets (`us`, `ca`, `gb`, `au`, `nz`) are annualized (`×2080`); values below a per-country annual floor (e.g. monthly INR figures) or >10× the median are dropped as outliers and counted in `run_notes`.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY in .env
```

## Usage
```bash
# CLI (set AUTO_APPROVE_PLAN=1 to skip the plan-approval pause)
python main.py "Data Analyst, Bangalore" --save
python main.py "Engineer, Texas" --save      # pauses for clarifying questions, then resumes

# Streamlit UI
streamlit run app.py

# Offline test suite (mocked LLM + mocked Adzuna)
pytest -v
```

## Known Limitations
- **Truncated descriptions**: Adzuna truncates job descriptions (~500 chars), so extracted skill counts are lower bounds.
- **No candidate-supply data**: Adzuna exposes demand-side postings only; hiring outlook is a demand-proxy judgement and states this explicitly.
- **Salary sparsity & period heuristics**: Pay disclosure in markets like India can be <15%; annual vs. monthly/hourly detection is heuristic (floor + 10× median outlier filter).
- **Single clarification round**: After one round, vague answers (e.g. `"idk"`) proceed with explicit assumptions rather than looping.
- **In-memory checkpointing**: `MemorySaver` stores thread state in memory for the current process/browser session only.
