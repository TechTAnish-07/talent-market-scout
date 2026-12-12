"""CLI: python main.py "Engineer, Texas"   (pauses for clarifying questions, then resumes)"""
import argparse
import json
import re
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()
from scout.graph import build_graph, check_env  # noqa: E402


def run(request: str, out_dir: str | None = None) -> dict:
    check_env()
    graph = build_graph()                                   # MemorySaver checkpointer inside
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 3}
    result = graph.invoke({"raw_request": request}, cfg)
    while "__interrupt__" in result:                        # paused at clarify() or review_plan()
        payload = result["__interrupt__"][0].value
        if "questions" in payload:
            print("\nI need a bit more information:")
            for i, q in enumerate(payload["questions"], 1):
                print(f"  {i}. {q}")
            answer = input("\nYour answer(s): ")
        elif "plan" in payload:
            pl = payload["plan"]
            print(f"\nSearch plan: titles={pl['title_variants']}, where={pl['where']!r}, max_days_old={pl['max_days_old']}")
            answer = input("Press Enter to approve, or enter comma-separated title variants: ")
        else:
            answer = input("\nInput required: ")
        result = graph.invoke(Command(resume=answer), cfg)  # resumes the same thread
    print("\n" + result["brief_markdown"])
    if out_dir:
        d = Path(out_dir); d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(json.dumps(result["brief"], indent=2, default=str))
        (d / "brief.md").write_text(result["brief_markdown"])
        (d / "questions.json").write_text(json.dumps(result["brief"]["run_notes"]["questions_and_answers"], indent=2))
        print(f"Saved to {d}/")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("request"); ap.add_argument("--save", action="store_true", help="write to samples/<slug>/")
    a = ap.parse_args()
    run(a.request, f"samples/{re.sub(r'[^a-z0-9]+', '_', a.request.lower()).strip('_')}" if a.save else None)
