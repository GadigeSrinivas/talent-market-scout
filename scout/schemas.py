from typing import Literal, Optional

from pydantic import BaseModel, Field


class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if role AND location are specific enough to search")
    role: str = Field(description="Best-guess specific job role, '' if unknown")
    location: str = Field(description="Best-guess location, '' if unknown")
    country: str = Field(description="Adzuna country code (in, us, gb, au, ca, ...), '' if unknown")
    seniority: Optional[str] = None
    remote_preference: Optional[str] = None
    currency: Optional[str] = None
    questions: list[str] = Field(default_factory=list,
                                 description="1-3 targeted questions, only if the request is not clear")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title variants to search")
    where: str = Field(description="City or state name for the search, '' for country-wide")
    country: str
    max_days_old: int = 30
    target_postings: int = 100


class PostingTag(BaseModel):
    i: int = Field(description="Index of the posting exactly as given in brackets")
    relevant: bool = Field(description="True only if the posting is genuinely for the target role")
    skills: list[str] = Field(default_factory=list,
                              description="Up to 12 skills/tools/technologies explicitly requested in this posting")


class BatchTags(BaseModel):
    tags: list[PostingTag]


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_count: int = Field(description="Number of postings behind this finding, taken from STATS")


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: list[str]


class Brief(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One-line reason")