def render_markdown(b: dict) -> str:
    r, rn = b["recommendations"], b["run_notes"]
    out = ["# Talent Market Brief", "", "## Summary", b["summary"], "", "## Insights"]
    for i in b["insights"]:
        out.append(f"- **[{i['confidence']}]** {i['finding']} _(based on {i['postings_count']} postings)_")
    out += ["", "## Recommendations",
            f"- **Suggested job title:** {r['suggested_title']}",
            f"- **Salary band:** {r['salary_band']}",
            f"- **Lead the job description with:** {', '.join(r['top_skills'])}", "",
            "## Hiring outlook", f"**{b['hiring_outlook']}**: {b['outlook_reason']}", "", "## Run notes"]
    qa = list(zip(rn["questions_asked"], rn["answers_given"]))
    out.append("- Clarifying questions: " + ("; ".join(f"Q: {q} / A: {a}" for q, a in qa)
                                             if qa else "none (request was clear)"))
    out.append(f"- Postings fetched: {rn['postings_fetched']}; analysed: {rn['postings_analysed']}; "
               f"relevant: {rn['relevant_postings']}")
    out += [f"- {a}" for a in rn["assumptions"]]
    return "\n".join(out) + "\n"