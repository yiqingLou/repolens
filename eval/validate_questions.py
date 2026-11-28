"""Sanity-check the eval question file against the real source at the pinned commit.

  python eval/validate_questions.py eval/questions.jsonl --repos-dir ~/.repolens/eval/repos

checks every answer: file exists, range is inside the file, (python) first line is a def/class/decorator
and the symbol is defined there, (js/ts) the symbol's name shows up in the first lines,
and paraphrased questions really don't contain the answer's name.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


def name_forms(symbol):
    """'SessionRedirectMixin.resolve_redirects' -> {'resolve_redirects', 'resolve redirects', 'resolveredirects'}"""
    last_part = symbol.split(".")[-1].strip("_")
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", last_part).replace("_", " ").lower().strip()
    return {last_part.lower(), spaced, spaced.replace(" ", "")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions")
    parser.add_argument("--repos-dir", required=True, help="folder holding owner/name checkouts")
    args = parser.parse_args()

    problems = []
    questions = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip()]
    ids = Counter(q["id"] for q in questions)
    for question_id, count in ids.items():
        if count > 1:
            problems.append(f"duplicate id {question_id}")

    for question in questions:
        repo_folder = Path(args.repos_dir) / question["repo"]
        for answer in question["answers"]:
            file_path = repo_folder / answer["file"]
            label = f"{question['id']} {answer['file']}:{answer['start']}-{answer['end']}"
            if not file_path.exists():
                problems.append(f"{label}: file missing")
                continue
            lines = file_path.read_text(encoding="utf-8").split("\n")
            if not (1 <= answer["start"] <= answer["end"] <= len(lines)):
                problems.append(f"{label}: range outside file ({len(lines)} lines)")
                continue

            symbol_last = answer["symbol"].split(".")[-1]
            header_index = answer["start"] - 1

            if answer["file"].endswith(".py"):
                # walk past decorators to the def/class line
                first_line = lines[header_index].strip()
                if not first_line.startswith(("def ", "async def ", "class ", "@")):
                    problems.append(f"{label}: first line isn't def/class/@ -> {first_line[:60]!r}")
                while header_index < answer["end"] - 1 and lines[header_index].strip().startswith("@"):
                    header_index += 1
                # decorators can span several lines, so look a few lines down for the name
                header_window = " ".join(lines[header_index:header_index + 4])
                if not re.search(rf"\b(def|class)\s+{re.escape(symbol_last)}\b", header_window):
                    problems.append(f"{label}: '{symbol_last}' not defined at the start of the range")
            else:
                # js/ts: the name just has to show up in the first 3 lines (function x / x = function / x(...) {)
                header_window = " ".join(lines[header_index:header_index + 3])
                if not re.search(rf"(?<![\w$]){re.escape(symbol_last)}(?![\w$])", header_window):
                    problems.append(f"{label}: '{symbol_last}' not in the first lines of the range")

        if not question.get("mentions_symbol", False):
            lowered_question = question["question"].lower()
            for answer in question["answers"]:
                for form in name_forms(answer["symbol"]):
                    if len(form) > 3 and form in lowered_question:
                        problems.append(f"{question['id']}: marked paraphrased but says '{form}'")

    by_repo = Counter(q["repo"] for q in questions)
    by_type = Counter(q["type"] for q in questions)
    paraphrased = sum(1 for q in questions if not q.get("mentions_symbol", False))
    print(f"{len(questions)} questions | repos {dict(by_repo)} | types {dict(by_type)} | paraphrased {paraphrased}")
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print("  -", problem)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
