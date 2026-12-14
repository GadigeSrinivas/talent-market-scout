import json
import os
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from .schemas import BatchTags, Brief, ClarityCheck, SearchPlan
from .tools import search_jobs

MIN_POSTINGS = 15      # fewer unique postings than this -> broaden and fetch again
MAX_ANALYSE = 400      # cost / context guard
BATCH_SIZE = 50        # postings per parallel analysis batch

ADZUNA_COUNTRIES = "gb, us, at, au, be, br, ca, ch, de, es, fr, in, it, mx, nl, nz, pl, sg, za"
CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "sg": "SGD",
            "de": "EUR", "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "at": "EUR",
            "be": "EUR", "nz": "NZD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF"}

ALIASES = {  # spelling variants merged into one canonical skill name
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "gcp": "Google Cloud", "google cloud platform": "Google Cloud", "google cloud": "Google Cloud",
    "amazon web services": "AWS", "aws": "AWS", "golang": "Go",
    "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "py": "Python", "python3": "Python", "tableau desktop": "Tableau",
}


class BatchInput(TypedDict):
    batch: list[dict]
    role: str


def get_llm():
    return init_chat_model(os.getenv("LLM_MODEL", "google_genai:gemini-3.5-flash-lite"), temperature=0)


def structured(schema):
    """Structured output + retry on malformed output + optional fallback model."""
    llm = get_llm().with_structured_output(schema).with_retry(stop_after_attempt=3)
    fb = os.getenv("FALLBACK_MODEL")
    if fb:
        llm = llm.with_fallbacks([init_chat_model(fb, temperature=0).with_structured_output(schema)])
    return llm


def confidence_for(n: int) -> str:
    """Thresholds: High >= 50 postings, Medium 15-49, Low < 15. Set in code, not by the LLM."""
    return "High" if n >= 50 else "Medium" if n >= 15 else "Low"


# ---------------------------------------------------------------- intake + clarify
def check_request(state):
    """Decide if the request is clear. Runs again after the user answers."""
    clarified = state.get("clarified", False)
    prompt = (
        "You prepare a job-market search. From the request (and any answers), extract: role, location, "
        f"Adzuna country code (one of: {ADZUNA_COUNTRIES}), and optional seniority / remote preference / currency.\n"
        "Set is_clear=False ONLY if the role is ambiguous across professions (e.g. just 'Engineer') or the "
        "location is missing or ambiguous (e.g. 'Texas' could be the whole state or one city). "
        "A request like 'Data Analyst, Bangalore' is clear. "
        "If is_clear is False, write 1-3 short, specific questions. "
        "If answers are provided, combine them with the request, make your best assumption, and set "
        "is_clear=True even if an answer was vague.\n\n"
        f"Request: {state['raw_request']}\n"
        f"Questions asked: {state.get('questions', [])}\n"
        f"Answers: {state.get('answers', [])}"
    )
    res = structured(ClarityCheck).invoke(prompt)
    needs = (not res.is_clear) and not clarified   # ask only once: no infinite loop
    notes = []
    if clarified and (not res.role or not res.location):
        notes.append("Answer was vague; proceeded with best-guess role/location.")
    if not res.country:
        notes.append("Country not identified; defaulted to India (in).")
    if needs:
        qs = res.questions[:3] or ["What exact job role are you hiring for?",
                                   "Which city or region should we search in?"]
    else:
        qs = state.get("questions", [])
    return {
        "role": res.role or state["raw_request"], "location": res.location or "",
        "country": res.country or "in",
        "details": {"seniority": res.seniority, "remote": res.remote_preference, "currency": res.currency},
        "needs_clarification": needs, "questions": qs, "run_notes": notes,
    }


def ask_user(state):
    """HUMAN-IN-THE-LOOP: pauses the graph. Nothing with side effects before interrupt(),
    because on resume this node restarts from the top."""
    answers = interrupt({"questions": state["questions"]})
    return {"answers": answers if isinstance(answers, list) else [str(answers)], "clarified": True}


# ---------------------------------------------------------------- plan + fetch
def plan_search(state):
    prompt = (
        "Create a job search plan: 2-4 job title variants, the location (plain city or state name that "
        "a job search API understands, '' for country-wide), the country code, a 30-day window and "
        f"about 100 target postings.\nRole: {state['role']}\nLocation: {state['location']}\n"
        f"Country: {state['country']}\nDetails: {state['details']}"
    )
    plan = structured(SearchPlan).invoke(prompt)
    return {"search_plan": plan.model_dump(), "fetch_attempts": 0, "postings": []}


def _dedupe(postings):
    seen_ids, seen_sig, out = set(), set(), []
    for p in postings:
        pid = p["id"] if p["id"] not in ("", "None") else None
        sig = (p["title"].lower().strip(), p["company"].lower().strip(), p["location"].lower().strip())
        if (pid and pid in seen_ids) or sig in seen_sig:
            continue
        if pid:
            seen_ids.add(pid)
        seen_sig.add(sig)
        out.append(p)
    return out


def fetch_postings(state):
    """The MODEL decides how to call the tool (bound via bind_tools); we execute the calls."""
    plan = state["search_plan"]
    attempt = state.get("fetch_attempts", 0) + 1
    notes, new, calls = [], [], []
    try:
        msg = get_llm().bind_tools([search_jobs]).invoke([
            SystemMessage(content="Fetch job postings by calling the search_jobs tool once per title "
                                  "variant in the plan. Use pages=1."),
            HumanMessage(content=json.dumps(plan)),
        ])
        calls = [dict(c["args"]) for c in (msg.tool_calls or [])]
    except Exception as e:
        notes.append(f"Model tool-calling failed ({type(e).__name__}); used the search plan directly.")
    if not calls:
        calls = [{"what": t, "pages": 1} for t in plan["title_variants"]]
    for args in calls[:3]:                       # cap calls to respect the API quota
        if not args.get("what"):
            continue
        args["where"] = plan["where"]            # the plan owns location/country/recency
        args["country"] = plan["country"]
        args["max_days_old"] = plan["max_days_old"]
        args["pages"] = 1
        try:
            data = json.loads(search_jobs.invoke(args))
        except Exception as e:
            notes.append(f"Tool call failed for '{args.get('what')}': {type(e).__name__}")
            continue
        if not data["ok"]:
            notes.append(f"API error for '{args.get('what')}': {data['error']}")
        new.extend(data["postings"])
    merged = _dedupe(state.get("postings", []) + new)
    notes.append(f"Fetch attempt {attempt}: {len(merged)} unique postings so far.")
    return {"postings": merged, "fetch_attempts": attempt, "run_notes": notes}


def broaden_search(state):
    plan = dict(state["search_plan"])
    if state["fetch_attempts"] == 1:
        plan["max_days_old"] = 90
        note = "Too few postings: widened the date range to 90 days."
    else:
        plan["where"] = ""
        note = "Still too few postings: searched country-wide instead of the specific location."
    return {"search_plan": plan, "run_notes": [note]}


# ---------------------------------------------------------------- analysis
def analyse_market(state):
    """Prep node: cap the list and give each posting an index so batches can be fanned out via Send."""
    allp = state.get("postings", [])
    capped = [{**p, "i": i} for i, p in enumerate(allp[:MAX_ANALYSE])]
    notes = []
    if len(allp) > MAX_ANALYSE:
        notes.append(f"{len(allp)} postings fetched; analysed the first {MAX_ANALYSE} to stay within limits.")
    notes.append(f"Analysing {len(capped)} postings in {max(1, -(-len(capped) // BATCH_SIZE))} parallel batch(es).")
    if len(allp) < MIN_POSTINGS:
        notes.append(f"Only {len(allp)} postings found after {state.get('fetch_attempts', 0)} fetch attempts; "
                     "continuing with what was found, so conclusions are low-confidence.")
    return {"analysis_postings": capped, "run_notes": notes}


def analyse_batch(payload: BatchInput):
    """Runs once per batch IN PARALLEL (LangGraph Send). Tags relevance + skills per posting."""
    batch, role = payload["batch"], payload["role"]
    lines = [f"[{p['i']}] {p['title']} | {p['company']} | {p['description'][:600]}" for p in batch]
    prompt = (
        f"Target role: {role}\n"
        "For EACH posting below return: i (the bracketed index), relevant (true only if the job is "
        "genuinely the target role or a close variant; false for unrelated jobs), and skills "
        "(up to 12 skills/tools/technologies EXPLICITLY mentioned in the text; use canonical names, e.g. "
        "'PostgreSQL' not 'Postgres'; no generic soft-skill filler). Never invent skills not in the text.\n\n"
        + "\n".join(lines)
    )
    try:
        res = structured(BatchTags).invoke(prompt)
        return {"batch_results": [t.model_dump() for t in res.tags]}
    except Exception as e:  # one bad batch must not kill the run
        return {"batch_results": [],
                "run_notes": [f"A batch of {len(batch)} postings failed analysis ({type(e).__name__}); excluded."]}


def _mid(p):
    vals = [v for v in (p.get("salary_min"), p.get("salary_max")) if isinstance(v, (int, float)) and v > 0]
    return sum(vals) / len(vals) if vals else None


def _salary_stats(vals):
    if not vals:
        return None
    vals = sorted(vals)
    q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else [vals[0]] * 3
    return {"n": len(vals), "median": round(statistics.median(vals)), "p25": round(q[0]), "p75": round(q[2])}


def merge_analysis(state):
    """Merge batch outputs and compute EVERY number in Python so figures trace to real postings."""
    posts = {p["i"]: p for p in state.get("analysis_postings", [])}
    tags = {t["i"]: t for t in state.get("batch_results", []) if t.get("i") in posts}
    notes = []
    if len(tags) < len(posts):
        notes.append(f"{len(posts) - len(tags)} postings had no analysis result and were excluded.")
    rel_idx = [i for i, t in tags.items() if t["relevant"]]
    relevant = [posts[i] for i in rel_idx]

    # demand
    now, ages = datetime.now(timezone.utc), []
    for p in relevant:
        try:
            ages.append((now - datetime.fromisoformat(p["created"].replace("Z", "+00:00"))).days)
        except Exception:
            pass
    emp = Counter(p["company"] for p in relevant if p["company"])

    # compensation (Adzuna 'predicted' salaries are estimates, NOT disclosed pay)
    disclosed, predicted, odd = [], [], 0
    for p in relevant:
        m = _mid(p)
        if m is None:
            continue
        if m < 1000:      # looks hourly/monthly/garbage: cannot be mixed with annual figures
            odd += 1
            continue
        (predicted if p.get("salary_predicted") else disclosed).append(m)
    if odd:
        notes.append(f"{odd} postings had implausibly low salary values (likely hourly/monthly); excluded from pay stats.")

    # skills: counted once per posting, spelling variants merged
    counter, display = Counter(), {}
    for i in rel_idx:
        seen = set()
        for s in tags[i]["skills"]:
            c = ALIASES.get(s.strip().lower(), s.strip())
            k = c.lower()
            if not k or k in seen:
                continue
            seen.add(k)
            display.setdefault(k, c)
            counter[k] += 1
    n = len(relevant)
    skills = ([{"skill": display[k], "postings": v, "pct": round(100 * v / n)}
               for k, v in counter.most_common(15)] if n else [])

    stats = {
        "country": state.get("country", ""),
        "currency": CURRENCY.get(state.get("country", ""), "local currency"),
        "salary_period": "per year (Adzuna reports annual figures)",
        "postings_fetched": len(state.get("postings", [])),
        "postings_analysed": len(tags),
        "relevant_postings": n,
        "distinct_employers": len(emp),
        "top_employers": [{"employer": e, "postings": c} for e, c in emp.most_common(5)],
        "median_age_days": statistics.median(ages) if ages else None,
        "pct_posted_last_7_days": round(100 * sum(a <= 7 for a in ages) / len(ages)) if ages else None,
        "disclosed_pay": _salary_stats(disclosed),
        "pay_disclosure_pct": round(100 * len(disclosed) / n) if n else 0,
        "adzuna_estimated_pay": _salary_stats(predicted),
        "top_skills": skills,
    }
    return {"stats": stats, "run_notes": notes}


def write_brief(state):
    s = state["stats"]
    prompt = (
        "You are a talent-market analyst writing a brief a customer success manager can hand to a client.\n"
        "RULES: use ONLY numbers present in STATS; never invent figures. Each insight's postings_count must "
        "be the number of postings behind that finding, taken from STATS (e.g. relevant_postings, "
        "disclosed_pay.n, a skill's postings). If data is thin, say so plainly. If disclosed_pay is null, say "
        "pay is mostly undisclosed (mention adzuna_estimated_pay only as an estimate).\n"
        f"Salary figures are in {s['currency']} {s['salary_period']}.\n"
        "IMPORTANT: posting counts come from a capped sample (at most 3 searches of 50 postings each), "
        "not the total market size. Never call market volume 'low' or 'high' from the count alone; "
        "describe it as the sample analysed, and base the hiring outlook mainly on employer diversity, "
        "pay disclosure and recency.\n"
        "Produce: summary (2-3 sentences); 4-6 insights (demand, employers, recency, pay, pay disclosure, "
        "skills); recommendations (suggested job title, salary band from disclosed p25-p75 or "
        "'insufficient pay data', 5-8 top skills to lead the job description with); hiring_outlook "
        "(Favourable / Competitive / Hard to fill) with a one-line reason based on employer diversity, "
        "pay disclosure and recency.\n\n"
        f"Role: {state.get('role')}\nLocation: {state.get('location')}\nDetails: {state.get('details')}\n"
        f"Search plan used: {state.get('search_plan')}\nSTATS: {json.dumps(s)}"
    )
    brief = structured(Brief).invoke(prompt).model_dump()
    for ins in brief["insights"]:  # code, not the LLM, owns counts and confidence tags
        ins["postings_count"] = max(0, min(ins["postings_count"], s["relevant_postings"]))
        ins["confidence"] = confidence_for(ins["postings_count"])
    brief["run_notes"] = {
        "questions_asked": state.get("questions", []) if state.get("answers") else [],
        "answers_given": state.get("answers", []),
        "postings_fetched": s["postings_fetched"],
        "postings_analysed": s["postings_analysed"],
        "relevant_postings": s["relevant_postings"],
        "assumptions": state.get("run_notes", []) + [
            "Confidence thresholds: High >=50 postings, Medium 15-49, Low <15.",
            "Pay stats use only postings with employer-disclosed salary; Adzuna-estimated salaries are excluded.",
        ],
    }
    return {"brief": brief}