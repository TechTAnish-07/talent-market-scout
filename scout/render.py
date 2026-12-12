from .schemas import Brief


def to_markdown(b: Brief) -> str:
    r, n, o = b.recommendations, b.run_notes, b.hiring_outlook
    L = [f"# Talent Market Brief: {b.role}, {b.location}", "", "## Summary", b.summary, "", "## Insights"]
    L += [f"- **[{i.confidence}]** {i.statement} _(n={i.supporting_postings} postings)_" for i in b.insights] or ["- None"]
    L += ["", "## Recommendations", f"- **Suggested title:** {r.suggested_title}"]
    if r.salary_band_low is not None:
        L.append(f"- **Salary band (middle 50%):** {r.salary_currency} {r.salary_band_low:,.0f} to "
                 f"{r.salary_band_high:,.0f} {r.salary_period}")
    else:
        L.append("- **Salary band:** not enough disclosed pay to recommend a band")
    L += [f"- **Lead the JD with:** {', '.join(r.top_skills) or 'n/a'}", "",
          "## Hiring outlook", f"**{o.label or 'Not assessed'}**: {o.reason}", "", "## Run notes"]
    for qa in n.questions_and_answers:
        L.append(f"- Asked: {qa['q']} → Answered: {qa['a']}")
    L += [f"- Postings analysed: {n.postings_analysed} (duplicates removed: {n.duplicates_removed}, "
          f"off-topic removed: {n.irrelevant_removed}, search retries: {n.search_retries}"
          + (f", salary outliers dropped: {n.salary_outliers_dropped}" if n.salary_outliers_dropped else "") + ")"]
    L += [f"- Assumption: {a}" for a in n.assumptions] + [f"- Warning: {w}" for w in n.warnings]
    return "\n".join(L) + "\n"
