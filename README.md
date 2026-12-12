# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed market brief (demand, pay, skills, hiring outlook) from real Adzuna postings.

## Graph
```
START → intake ─(unclear, first time)→ clarify [interrupt] → intake
           └(clear)→ plan → fetch ─(too few & retries<2)→ broaden → fetch
                                  └→ analyze_dispatch ─Send×N→ analyze_batch → aggregate → write_brief → END
```
- **State**: typed `ScoutState` (see `scout/graph.py`); parallel branches write through `operator.add` reducers.
- **Pause**: `interrupt()` in `clarify`, resumed with `Command(resume=...)` on the same `thread_id` (MemorySaver).
- **Division of labour**: the LLM parses, plans, extracts skills and writes prose. Python computes every count,
  percentile and confidence tag (`scout/analysis.py`), so each number traces back to postings.
- **Confidence**: High ≥30 postings behind the claim, Medium 10-29, Low <10; one level down if the search was broadened.
- **Pay**: predicted salaries (Adzuna flag) are ignored; values below a per-country floor are treated as hourly (×2080).

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add ANTHROPIC_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
python main.py "Data Analyst, Bangalore" --save
python main.py "Engineer, Texas" --save      # triggers the clarifying pause
streamlit run app.py   # web UI with the clarifying-question pause
pytest
```

## Known limitations
- Adzuna descriptions are truncated (~500 chars), so skill counts under-report skills listed later in the ad.
- No candidate-supply data exists in the API, so the hiring outlook is a demand-proxy judgement, and says so.
- Only one clarification round; vague answers lead to stated assumptions rather than more questions.
- Salary-period detection is a heuristic; Adzuna pay is often missing or employer-estimated.
- UI is minimal Streamlit (state lives in memory per browser session); no plan-approval pause yet.
