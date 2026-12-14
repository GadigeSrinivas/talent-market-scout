import argparse
import json
import re
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()
sys.stdout.reconfigure(encoding="utf-8")  # so currency symbols print on Windows

from scout.graph import build_graph  # noqa: E402
from scout.render import render_markdown  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("request", nargs="*")
ap.add_argument("--out", default=None, help="folder to save the brief, e.g. samples/run1")
args = ap.parse_args()

graph = build_graph()
request = " ".join(args.request) or input("Hiring request: ")
config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # same thread_id = resumable

result = graph.invoke({"raw_request": request, "run_notes": []}, config)
while "__interrupt__" in result:
    questions = result["__interrupt__"][0].value["questions"]
    print("\nThe agent needs a bit more information:")
    answers = [input(f"{q}\n> ") for q in questions]
    result = graph.invoke(Command(resume=answers), config)  # resumes the SAME thread

brief = result["brief"]
slug = re.sub(r"[^a-z0-9]+", "_", request.lower()).strip("_")[:50]
out = Path(args.out or f"samples/{slug}")
out.mkdir(parents=True, exist_ok=True)
(out / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
(out / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
(out / "questions.json").write_text(json.dumps(
    {"request": request, "questions": brief["run_notes"]["questions_asked"],
     "answers": brief["run_notes"]["answers_given"]}, indent=2, ensure_ascii=False), encoding="utf-8")

print(render_markdown(brief))
print(f"Saved to {out}/")