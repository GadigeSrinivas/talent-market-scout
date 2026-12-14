import hashlib
import json
import os
from pathlib import Path

import httpx
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

CACHE_DIR = Path(".cache")


class RetryableError(Exception):
    pass


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8),
       retry=retry_if_exception_type((RetryableError, httpx.TimeoutException)), reraise=True)
def _get(url: str, params: dict) -> dict:
    r = httpx.get(url, params=params, timeout=20)
    if r.status_code in (429, 500, 502, 503, 504):
        raise RetryableError(f"HTTP {r.status_code}")
    r.raise_for_status()
    return r.json()


def _cached_get(url: str, params: dict) -> dict:
    """Reuse earlier API responses so repeat runs cost no quota."""
    safe = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}
    key = hashlib.md5((url + json.dumps(safe, sort_keys=True)).encode()).hexdigest()
    f = CACHE_DIR / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    data = _get(url, params)
    CACHE_DIR.mkdir(exist_ok=True)
    f.write_text(json.dumps(data), encoding="utf-8")
    return data


@tool
def search_jobs(what: str, where: str = "", country: str = "in",
                max_days_old: int = 30, pages: int = 2) -> str:
    """Search real job postings on Adzuna.
    what: job title keywords. where: city/state ('' for country-wide).
    country: 2-letter code (in, us, gb, au, ca). max_days_old: recency window in days.
    pages: number of result pages (50 postings each, max 4).
    Returns JSON: {"ok": bool, "error": str|None, "postings": [...]}."""
    postings, error = [], None
    try:
        for page in range(1, min(max(pages, 1), 4) + 1):
            params = {
                "app_id": os.environ["ADZUNA_APP_ID"], "app_key": os.environ["ADZUNA_APP_KEY"],
                "results_per_page": 50, "what": what, "max_days_old": max_days_old,
                "content-type": "application/json",
            }
            if where:
                params["where"] = where
            data = _cached_get(f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}", params)
            results = data.get("results", [])
            for j in results:
                postings.append({
                    "id": str(j.get("id")),
                    "title": j.get("title", "") or "",
                    "company": (j.get("company") or {}).get("display_name", "") or "",
                    "location": (j.get("location") or {}).get("display_name", "") or "",
                    "salary_min": j.get("salary_min"),
                    "salary_max": j.get("salary_max"),
                    # "1" means Adzuna ESTIMATED the salary; it is not employer-disclosed pay
                    "salary_predicted": str(j.get("salary_is_predicted", "0")) == "1",
                    "description": j.get("description", "") or "",
                    "created": j.get("created", "") or "",
                    "url": j.get("redirect_url", "") or "",
                })
            if len(results) < 50:
                break
    except Exception as e:  # never crash the graph on API trouble
        error = f"{type(e).__name__}: {e}"
    return json.dumps({"ok": error is None, "error": error, "postings": postings})