"""Adzuna jobs API exposed as a LangChain tool."""
import os
import time
import requests
from langchain_core.tools import tool

BASE = "https://api.adzuna.com/v1/api/jobs"


def _get(url: str, params: dict, attempts: int = 3):
    """GET with backoff on 429/5xx/timeouts. Returns (json, error_message)."""
    last = "unknown error"
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(2 ** i)
                continue
            if r.status_code >= 400:  # auth / bad request: retrying will not help
                return None, f"HTTP {r.status_code}: {r.text[:150]}"
            return r.json(), None
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {str(e)[:150]}"
            time.sleep(2 ** i)
    return None, f"gave up after {attempts} attempts ({last})"


def _normalise(r: dict) -> dict:
    return {
        "id": str(r.get("id")),
        "title": r.get("title", "") or "",
        "company": (r.get("company") or {}).get("display_name", "") or "",
        "location": (r.get("location") or {}).get("display_name", "") or "",
        "description": r.get("description", "") or "",
        "created": r.get("created"),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "url": r.get("redirect_url"),
    }


@tool
def search_jobs(what: str, where: str = "", country: str = "us",
                max_days_old: int = 30, pages: int = 2) -> dict:
    """Search real job postings on Adzuna.

    Args:
        what: job title / keywords, e.g. 'data analyst'.
        where: city or region, e.g. 'Bangalore'. Empty string = whole country.
        country: lowercase Adzuna country code (in, us, gb, au, ca, ...).
        max_days_old: only postings created within this many days.
        pages: number of result pages to fetch (50 postings per page).

    Returns a dict: {"postings": [...], "total_available": int, "error": str | None}
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"postings": [], "total_available": 0, "error": "ADZUNA_APP_ID/ADZUNA_APP_KEY not set"}
    postings, total, error = [], 0, None
    for page in range(1, max(1, min(pages, 6)) + 1):
        params = {"app_id": app_id, "app_key": app_key, "results_per_page": 50,
                  "what": what, "max_days_old": max_days_old, "content-type": "application/json"}
        if where:
            params["where"] = where
        data, err = _get(f"{BASE}/{country}/search/{page}", params)
        if err:
            error = f"'{what}' page {page}: {err}"
            break  # keep whatever we already have
        results = data.get("results", [])
        total = data.get("count", total)
        postings += [_normalise(r) for r in results]
        if len(results) < 50:
            break
    return {"postings": postings, "total_available": total, "error": error}
