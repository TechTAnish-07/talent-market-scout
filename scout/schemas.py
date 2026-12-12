"""Pydantic models: LLM-facing schemas and the final brief."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


# ---------- Step 1/2: intake ----------
class ParsedRequest(BaseModel):
    role: str = Field(description="Normalised job role, e.g. 'Data Analyst'")
    location: str = Field(description="City/region/country as the user meant it")
    country_code: str = Field(description="Adzuna country code, lowercase: gb us au ca de fr in it nl nz pl sg za br at ch es mx")
    seniority: Optional[str] = None
    work_mode: Optional[str] = Field(default=None, description="remote / on-site / hybrid if stated")
    currency: str = Field(description="ISO currency code for reporting pay, e.g. INR, USD")
    is_clear: bool = Field(description="False only if a *material* ambiguity would change which postings are fetched")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions, only if is_clear is False")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made when guessing")


# ---------- Step 3: plan ----------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-4 job title variants to search")
    where: str = Field(description="Location string for the jobs API")
    max_days_old: int = Field(description="Only postings newer than this many days")
    target_postings: int = Field(description="Rough number of postings to aim for")


# ---------- Step 4: batch analysis ----------
class PostingSkills(BaseModel):
    id: str
    skills: list[str] = Field(description="Up to 12 hard skills/tools/certifications, canonical names")


class BatchSkills(BaseModel):
    items: list[PostingSkills]


# ---------- Step 5: brief ----------
Confidence = Literal["High", "Medium", "Low"]


class InsightDraft(BaseModel):
    statement: str
    category: Literal["demand", "compensation", "skills", "other"]
    supporting_postings: int = Field(description="Number of postings behind this claim, taken from the stats")


class BriefDraft(BaseModel):
    """What the LLM writes. Confidence, numbers and run notes are added in Python."""
    summary: str = Field(description="2-3 sentences")
    insights: list[InsightDraft] = Field(description="3-6 insights, every number copied from the stats")
    suggested_title: str = Field(description="A realistic job-ad title, e.g. 'Senior Data Analyst'. Never contains 'brief' or 'market'.")
    top_skills: list[str] = Field(description="5-8 skills copied from the stats skills list")
    outlook_label: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line")


class Insight(BaseModel):
    statement: str
    category: str
    supporting_postings: int
    confidence: Confidence


class Recommendations(BaseModel):
    suggested_title: str
    salary_band_low: Optional[float] = None
    salary_band_high: Optional[float] = None
    salary_currency: str = ""
    salary_period: str = "per year"
    top_skills: list[str]


class HiringOutlook(BaseModel):
    label: Optional[Literal["Favourable", "Competitive", "Hard to fill"]]
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    postings_fetched: int
    postings_analysed: int
    duplicates_removed: int
    irrelevant_removed: int
    search_retries: int
    salary_outliers_dropped: int = 0
    assumptions: list[str]
    warnings: list[str]


class Brief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: dict
