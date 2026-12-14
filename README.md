# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request (e.g. "Data Analyst, Bangalore")
into an evidence-backed talent market brief: demand, pay, skills and hiring difficulty.

## What it does
1. Intake the request and check whether it is clear (LLM with structured output).
2. If ambiguous, **pause** with `interrupt()`, ask 1-3 questions, and resume with `Command(resume=...)`.
3. Plan the search, then fetch real postings from the Adzuna API through a `@tool` bound to the model; dedupe.
4. If there are too few postings, broaden (wider date range, then country-wide), at most 2 retries.
5. Analyse in parallel batches with LangGraph's `Send` API, merge, and compute all numbers in Python.
6. Write a Pydantic-structured brief as JSON and Markdown.

## Setup
1. Python 3.10+, a free Adzuna API key (https://developer.adzuna.com) and an LLM key
   (Google AI Studio or Anthropic).
2. Install:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your keys. Never commit `.env`.
   Set `LLM_MODEL` to a model available to your key, e.g. `google_genai:gemini-3.5-flash-lite`
   or `anthropic:claude-haiku-5-5`.

## Run
```
python main.py "Data Analyst, Bangalore"
python main.py "Engineer, Texas" --out samples/my_run
```
If the request is ambiguous the agent asks questions in the terminal; type your answers and press Enter.
Outputs (`brief.json`, `brief.md`, `questions.json`) are saved under `samples/`.

## Project structure
```
main.py            CLI: runs the graph, handles pause/resume, saves outputs
scout/state.py     typed graph state (ScoutState)
scout/schemas.py   Pydantic models for structured LLM output
scout/tools.py     Adzuna jobs API as a LangChain @tool (retries, caching, error handling)
scout/nodes.py     graph nodes
scout/graph.py     StateGraph wiring, conditional edges, Send fan-out, MemorySaver
scout/render.py    brief JSON to Markdown
samples/           two sample runs (clear request, ambiguous request)
WRITEUP.md         one-page write-up
```

## Design notes
- Both routing decisions (clarify or skip; enough postings or broaden) are conditional edges in the graph.
- `MemorySaver` checkpointer: a paused run resumes on the same `thread_id`.
- The LLM does judgement (relevance, skill extraction, narrative); Python computes every number.
- Confidence tags are set in code: High >= 50 postings, Medium 15-49, Low < 15.
- Adzuna "predicted" salaries are excluded from the salary band and the pay-disclosure rate.
- Reliability: structured output retried up to 3 times with an optional `FALLBACK_MODEL`;
  API calls retry with exponential backoff; a failed batch is skipped and noted, not fatal.

## Samples
- `samples/run1_clear_data_analyst_bangalore/`: clear request, no pause.
- `samples/run2_ambiguous_engineer_texas/`: ambiguous request, triggers the clarifying pause.

## Known limitations
- Adzuna returns truncated description snippets, so skill counts are undercounted.
- Each fetch runs at most 3 searches of 1 page (up to 150 postings), so posting counts describe the
  sample analysed, not the size of the whole market.
- Relevance and skill extraction are LLM judgements and can be wrong.
- Adzuna dates are posting dates, not proof that a job is still open.
- `MemorySaver` is in-memory: a paused run is lost if the process stops.
- Only the first 400 postings are analysed. Salary data is sparse, especially in India.
- Pay is assumed annual in the local currency; hourly or monthly values are excluded, not converted.
- Adzuna responses are cached in `.cache/` to save API quota (delete the folder to refresh).
- No web UI, deployment or long-term memory.