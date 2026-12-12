from scout import analysis as A


def test_alias_merge_counts_once_per_posting():
    s = A.compute_stats([{"id": "1", "title": "x", "company": "a", "location": "l", "created": None}],
                        {"1": ["Postgres", "PostgreSQL", "SQL"]}, "us")
    assert {x["skill"]: x["postings"] for x in s["skills"]}["PostgreSQL"] == 1


def test_hourly_converted_and_predicted_ignored():
    assert A.posting_pay({"salary_min": 40, "salary_max": 60, "salary_predicted": False}, "us") == (50 * 2080, True)
    assert A.posting_pay({"salary_min": 90000, "salary_max": 90000, "salary_predicted": True}, "us") is None
    assert A.posting_pay({"salary_min": None, "salary_max": None}, "us") is None


def test_dedupe_and_confidence():
    p = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Pune"}
    out, removed = A.dedupe([p, {**p, "id": "2"}])
    assert len(out) == 1 and removed == 1
    assert A.confidence(40, False) == "High" and A.confidence(40, True) == "Medium" and A.confidence(3, False) == "Low"
