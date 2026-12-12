from unittest.mock import MagicMock, patch

from scout import analysis as A
from scout import tools as T


def test_alias_merge_counts_once_per_posting():
    s = A.compute_stats([{"id": "1", "title": "x", "company": "a", "location": "l", "created": None}],
                        {"1": ["Postgres", "PostgreSQL", "SQL"]}, "us")
    assert {x["skill"]: x["postings"] for x in s["skills"]}["PostgreSQL"] == 1


def test_more_aliases_and_blocklist():
    s = A.compute_stats(
        [{"id": "1", "title": "DA", "company": "a", "location": "l", "created": None}],
        {"1": ["powerbi", "Power BI", "ml", "communication", "Teamwork", "problem solving", "MS Office"]},
        "in",
    )
    skills = {x["skill"]: x["postings"] for x in s["skills"]}
    assert skills == {"Power BI": 1, "Machine Learning": 1}


def test_hourly_converted_and_predicted_ignored():
    assert A.posting_pay({"salary_min": 40, "salary_max": 60, "salary_predicted": False}, "us") == (50 * 2080, True)
    assert A.posting_pay({"salary_min": 90000, "salary_max": 90000, "salary_predicted": True}, "us") is None
    assert A.posting_pay({"salary_min": None, "salary_max": None}, "us") is None


def test_salary_outliers_floor_and_10x_median():
    postings = [
        {"id": "1", "title": "DA", "company": "A", "location": "BLR", "created": None, "salary_min": 30000, "salary_max": 40000, "salary_predicted": False},   # monthly INR -> below 120k floor
        {"id": "2", "title": "DA", "company": "B", "location": "BLR", "created": None, "salary_min": 1000000, "salary_max": 1200000, "salary_predicted": False},
        {"id": "3", "title": "DA", "company": "C", "location": "BLR", "created": None, "salary_min": 1400000, "salary_max": 1600000, "salary_predicted": False},
        {"id": "4", "title": "DA", "company": "D", "location": "BLR", "created": None, "salary_min": 1800000, "salary_max": 2000000, "salary_predicted": False},
        {"id": "5", "title": "DA", "company": "E", "location": "BLR", "created": None, "salary_min": 50000000, "salary_max": 50000000, "salary_predicted": False}, # >10x median
    ]
    s = A.compute_stats(postings, {}, "in")
    assert s["salary"]["n_disclosed"] == 3
    assert s["salary"]["outliers_dropped"] == 2
    assert s["salary"]["median"] == 1500000


def test_dedupe_and_confidence():
    p = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Pune"}
    out, removed = A.dedupe([p, {**p, "id": "2"}])
    assert len(out) == 1 and removed == 1
    assert A.confidence(40, False) == "High" and A.confidence(40, True) == "Medium" and A.confidence(3, False) == "Low"


def test_dedupe_assumptions():
    items = [
        "Assumed US.",
        "Assumed United States based on Texas location.",
        "Assumed United States as the country based on Texas.",
        "Assumed USD as currency for Texas, US.",
    ]
    out = A.dedupe_assumptions(items)
    assert len(out) == 2


def test_tools_backoff_429():
    r429 = MagicMock(status_code=429, text="rate limit")
    r200 = MagicMock(status_code=200)
    r200.json.return_value = {"results": [], "count": 0}
    with patch("scout.tools.requests.get", side_effect=[r429, r429, r200]) as m, patch("scout.tools.time.sleep") as s:
        data, err = T._get("http://example.com", {})
        assert err is None and data == {"results": [], "count": 0}
        assert m.call_count == 3 and [c.args[0] for c in s.call_args_list] == [1, 2]
