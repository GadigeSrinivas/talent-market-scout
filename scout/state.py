import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    raw_request: str                 # what the user typed
    role: str                        # resolved role, e.g. "Data Analyst"
    location: str                    # resolved location, e.g. "Bangalore"
    country: str                     # Adzuna country code, e.g. "in"
    details: dict                    # seniority, remote preference, currency
    needs_clarification: bool        # routing flag for decision 1
    clarified: bool                  # True once the user has answered (we only ask once)
    questions: list[str]             # 1-3 questions shown to the user
    answers: list[str]               # the user's answers, set after resume
    search_plan: dict                # title variants, location, country, date window
    postings: list[dict]             # deduplicated postings
    fetch_attempts: int              # drives decision 2 (max 2 retries)
    # reducer: nodes APPEND notes instead of overwriting them
    run_notes: Annotated[list[str], operator.add]
    analysis_postings: list[dict]    # capped list of postings, each with an index "i"
    # reducer: parallel batch nodes each APPEND their results
    batch_results: Annotated[list[dict], operator.add]
    stats: dict                      # all numbers, computed in Python
    brief: dict                      # the final structured brief