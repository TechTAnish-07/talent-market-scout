"""Deterministic maths. The LLM extracts skills; Python does every count and percentile,
so each number in the brief traces back to real postings."""
import re
import statistics
from collections import Counter
from datetime import datetime, timezone

CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR", "fr": "EUR",
            "it": "EUR", "nl": "EUR", "es": "EUR", "at": "EUR", "pl": "PLN", "sg": "SGD", "za": "ZAR",
            "br": "BRL", "nz": "NZD", "ch": "CHF", "mx": "MXN"}

# Annual pay is never below this; a smaller number is almost surely hourly -> x2080.
HOURLY_BELOW = {"us": 500, "ca": 500, "gb": 200, "au": 300, "nz": 300}

# Plausible annual salary floors (drops monthly/weekly/typo figures such as 30,000 INR/month).
ANNUAL_FLOOR = {"in": 120_000, "us": 15_000, "gb": 12_000, "ca": 15_000, "au": 20_000, "nz": 20_000}

ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "power-bi": "Power BI",
    "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "scikit-learn": "scikit-learn", "sklearn": "scikit-learn", "tf": "TensorFlow", "tensorflow": "TensorFlow",
    "amazon web services": "AWS", "aws": "AWS", "gcp": "Google Cloud", "google cloud platform": "Google Cloud",
    "google cloud": "Google Cloud", "azure": "Azure", "microsoft azure": "Azure",
    "golang": "Go", "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "reactjs": "React", "react.js": "React", "py": "Python", "python": "Python",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "AI", "artificial intelligence": "AI", "nlp": "NLP", "natural language processing": "NLP",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "bigquery": "BigQuery", "snowflake": "Snowflake",
    "tableau": "Tableau", "looker": "Looker", "airflow": "Apache Airflow", "apache airflow": "Apache Airflow",
    "pyspark": "PySpark", "spark": "Apache Spark", "apache spark": "Apache Spark",
}

SKILL_BLOCKLIST = {
    "communication", "communications", "communication skills", "teamwork", "team player",
    "problem solving", "problem-solving", "leadership", "interpersonal skills", "time management",
    "analytical skills", "detail oriented", "detail-oriented", "self motivated", "self-motivated",
    "fast learner", "collaboration", "critical thinking", "adaptability", "multitasking",
    "microsoft office", "ms office", "organizational skills", "presentation skills",
}

STOP = {"senior", "junior", "sr", "jr", "lead", "principal", "staff", "associate", "the", "and", "of", "i", "ii", "iii"}


def canon_skill(s: str) -> str:
    key = re.sub(r"[^a-z0-9+#.\-/ ]", "", s.lower()).strip()
    if not key or key in SKILL_BLOCKLIST:
        return ""
    return ALIASES.get(key, s.strip())


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#]+", s.lower()) if t not in STOP}


def is_relevant(posting: dict, variants: list[str]) -> bool:
    title = _tokens(posting["title"])
    for v in variants:
        vt = _tokens(v)
        if vt and len(vt & title) / len(vt) >= 0.5:
            return True
    return False


def dedupe(postings: list[dict]) -> tuple[list[dict], int]:
    seen, out = set(), []
    for p in postings:
        key = (re.sub(r"\W+", "", p["title"].lower()), re.sub(r"\W+", "", p["company"].lower()),
               re.sub(r"\W+", "", p["location"].lower()))
        if p["id"] in seen or key in seen:
            continue
        seen.add(p["id"]); seen.add(key); out.append(p)
    return out, len(postings) - len(out)


def _pct(vals: list[float], q: float) -> float:
    vals = sorted(vals)
    k = (len(vals) - 1) * q
    f, c = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def posting_pay(p: dict, country: str):
    """Return (annual midpoint, was_converted_from_hourly) or None. Predicted salaries are ignored."""
    if p.get("salary_predicted"):
        return None
    lo, hi = p.get("salary_min"), p.get("salary_max")
    if not (lo or hi):
        return None
    lo = lo or hi; hi = hi or lo
    mid = (lo + hi) / 2
    if mid <= 0:
        return None
    if mid < HOURLY_BELOW.get(country, 0):
        return mid * 2080, True
    return mid, False


def compute_stats(postings: list[dict], skills_by_id: dict[str, list[str]], country: str) -> dict:
    n = len(postings)
    # demand
    now = datetime.now(timezone.utc)
    ages = []
    for p in postings:
        try:
            ages.append((now - datetime.fromisoformat(p["created"].replace("Z", "+00:00"))).days)
        except Exception:
            pass
    employers = Counter(p["company"] for p in postings if p["company"])
    demand = {"relevant_postings": n,
              "median_age_days": statistics.median(ages) if ages else None,
              "share_posted_last_7_days": round(sum(a <= 7 for a in ages) / len(ages), 2) if ages else None,
              "top_employers": employers.most_common(8),
              "distinct_employers": len(employers)}
    # pay: drop values below a plausible annual floor or >10x median
    pays = [r for r in (posting_pay(p, country) for p in postings) if r]
    floor = ANNUAL_FLOOR.get(country, 5_000)
    above_floor = [(m, c) for m, c in pays if m >= floor]
    outliers_dropped = len(pays) - len(above_floor)
    if len(above_floor) >= 3:
        med = statistics.median(m for m, _ in above_floor)
        filtered = [(m, c) for m, c in above_floor if m <= 10 * med]
        outliers_dropped += len(above_floor) - len(filtered)
        above_floor = filtered
    mids = [m for m, _ in above_floor]
    salary = {"currency": CURRENCY.get(country, ""), "period": "per year",
              "n_disclosed": len(mids), "disclosure_rate": round(len(mids) / n, 2) if n else 0,
              "n_converted_from_hourly": sum(c for _, c in above_floor),
              "outliers_dropped": outliers_dropped}
    if mids:
        salary.update(median=round(statistics.median(mids)), p25=round(_pct(mids, .25)),
                      p75=round(_pct(mids, .75)), min=round(min(mids)), max=round(max(mids)))
    # skills: once per posting, aliases merged
    counter, display = Counter(), {}
    for pid, skills in skills_by_id.items():
        uniq = {}
        for s in skills:
            c = canon_skill(s)
            if c:
                uniq[c.lower()] = c
        for k, v in uniq.items():
            counter[k] += 1; display.setdefault(k, v)
    analysed = len(skills_by_id)
    top = [{"skill": display[k], "postings": c, "share": round(c / analysed, 2)}
           for k, c in counter.most_common(15)] if analysed else []
    return {"demand": demand, "salary": salary, "skills": top, "postings_with_skill_analysis": analysed}


def confidence(n: int, broadened: bool) -> str:
    """High >=30 postings, Medium 10-29, Low <10. One level down if the search had to be broadened
    (the evidence is then about adjacent roles, not exactly the requested one)."""
    level = 2 if n >= 30 else 1 if n >= 10 else 0
    if broadened:
        level = max(0, level - 1)
    return ["Low", "Medium", "High"][level]


_ASSUME_STOP = {"assumed", "the", "a", "an", "as", "for", "of", "in", "on", "to", "based", "since", "was", "is", "that"}


def dedupe_assumptions(items: list[str]) -> list[str]:
    """Collapse exact and near-duplicate assumption strings (e.g. 'Assumed US' vs 'Assumed United States')."""
    kept: list[str] = []
    kept_tokens: list[set[str]] = []
    for raw in items:
        s = raw.strip()
        if not s:
            continue
        norm = s.lower().replace("united states", "us").replace("united kingdom", "uk")
        toks = {t for t in re.findall(r"[a-z0-9]+", norm) if t not in _ASSUME_STOP}
        dup = False
        for idx, kt in enumerate(kept_tokens):
            if not toks or not kt:
                if s.lower() == kept[idx].lower():
                    dup = True
                    break
                continue
            overlap = len(toks & kt) / len(toks | kt)
            if overlap >= 0.5 or toks <= kt or kt <= toks:
                if len(s) > len(kept[idx]):  # keep the more descriptive phrasing
                    kept[idx] = s
                    kept_tokens[idx] = toks
                dup = True
                break
        if not dup:
            kept.append(s)
            kept_tokens.append(toks)
    return kept
