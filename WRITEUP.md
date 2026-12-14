# Talent Market Scout Agent: Write-up

## Architecture
The agent is a LangGraph `StateGraph` over a typed state (`ScoutState`). Fields: `raw_request`; the resolved
`role`, `location`, `country`, `details`; `needs_clarification`, `clarified`, `questions`, `answers`;
`search_plan`; `postings` and `fetch_attempts`; `analysis_postings`, `batch_results`, `stats` and `brief`; and
`run_notes`. `run_notes` and `batch_results` use append reducers so nodes (including parallel ones) add to them
instead of overwriting.

Flow: `check_request` -> (`ask_user`) -> `plan_search` -> `fetch_postings` -> (`broaden_search` loop, max 2
retries) -> `analyse_market` -> parallel `analyse_batch` (Send) -> `merge_analysis` -> `write_brief`. Both
routing decisions are conditional edges in the graph, so the decision logic is visible and testable.

I split responsibilities deliberately: the LLM does judgement (is the request clear, which postings are
relevant, which skills appear, the narrative), while Python does all arithmetic (counts, median, quartiles,
percentages). This keeps every number traceable to real postings and stops the model inventing figures.
Confidence tags are also set in code (High >= 50 postings, Medium 15-49, Low < 15), so they are consistent
and auditable. With 50+ postings a percentage's sampling noise stays within a few points; below 15, a single
posting moves a figure by several points.

## Human-in-the-loop
`ask_user` calls `interrupt()` with the questions. The `MemorySaver` checkpointer stores the state under a
`thread_id`; the CLI shows the questions and resumes with `Command(resume=answers)` on the same thread. On
resume the node restarts from its top, so nothing with side effects runs before the interrupt. The agent asks
only once (`clarified` flag): after a vague answer it makes a best-guess assumption and records it in the run
notes, so it cannot loop forever. In the sample run "Engineer, Texas" it asked which kind of engineer and
which area, then proceeded with "Software engineer, whole state".

## Failure modes
- Adzuna returns truncated description snippets, so skills are undercounted. In the Data Analyst, Bangalore
  run, SQL appeared in only 4 of 56 relevant postings, which is far too low for that role.
- Each fetch is capped at 3 searches of 1 page, so posting counts describe the sample, not the market size.
  I told the brief writer not to call volume "low" or "high" from the count alone, but the hiring outlook is
  still a rough LLM judgement with no candidate-supply data.
- Relevance and skill extraction are LLM judgements and can misclassify similar titles or miss skills.
- Pay data is sparse (4 of 56 postings in Bangalore, 7 of 49 in Texas). I exclude Adzuna-estimated salaries
  from the salary band and disclosure rate, so pay insights are often Low confidence. The brief may mention
  Adzuna's estimate separately, clearly labelled as an estimate.
- Hourly or monthly salary values are dropped, not converted, so some real pay data is lost.
- Confidence thresholds are heuristic, not statistically derived.
- Dedupe uses job id and a title+company+location signature, so reposts with changed titles can slip through
  and genuine multiple openings at one company can be merged.
- Postings are counted by posting date, not by whether the job is still open.
- `MemorySaver` is in-memory, so a pause does not survive a process restart.
- Model availability changes: the Gemini model I started with was retired for new accounts, so the model
  name is configurable through `LLM_MODEL` and an optional `FALLBACK_MODEL`.

## What's next
- A second pause where the user approves or edits the search plan before fetching.
- A small web UI that handles the pause, and a persistent checkpointer (SQLite or Postgres) for deployment.
- Fetching full job descriptions for better skill extraction, and more pages per search for larger samples.
- Currency and pay-period normalisation, including hourly to annual conversion.
- A LangGraph Store to remember preferences such as currency across runs.
- A small labelled evaluation set to measure relevance and skill-extraction accuracy.