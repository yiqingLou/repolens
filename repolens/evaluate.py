"""Eval runner: how good is retrieval, in numbers.

for every question in eval/questions.jsonl and every config (A, B, C...):
  1. retrieve the top k chunks
  2. find the rank of the first chunk that overlaps a ground-truth location (same file, lines overlap)
  3. turn ranks into metrics

metrics:
  Recall@1  share of questions where the #1 hit is right
  Recall@k  share of questions where ANY of the top k is right (k=8 = what the LLM sees)
  MRR       mean of 1/rank (rank 1 -> 1.0, rank 2 -> 0.5, rank 6 -> 0.17, missed -> 0)
  p50 / p95 retrieval latency in ms (model loading excluded)
with --with-answers / --with-agent (needs Ollama, slow):
  Cite prec.   share of [file:line] citations in the answer that point at a ground-truth location
  Answer hit   share of answers that cite at least one ground-truth location
  --with-answers scores single-shot `ask` on each config, --with-agent scores the multi-step agent

everything is indexed at the pinned commit from the question file, in a separate data folder
(~/.repolens/eval), so your normal index is untouched and line numbers never drift.
"""

import json
import re
from datetime import datetime
from pathlib import Path

from repolens import config
from repolens.indexer import index_repo, load_manifest
from repolens.repo import parse_repo_url, repo_id
from repolens.retriever import retrieve
from repolens import store

# name -> (chunk strategy, retrieval mode, description)
CONFIGS = {
    "A": ("fixed", "vector", "Fixed-size chunks + vector (baseline)"),
    "B": ("ast", "vector", "AST chunks + vector"),
    "B2": ("ast", "bm25", "AST chunks + BM25 only"),
    "C0": ("ast", "hybrid", "AST chunks + hybrid (vector + BM25, RRF)"),
    "C": ("ast", "hybrid-rerank", "AST chunks + hybrid + rerank"),
    "D": ("ast", "graph", "C + call graph"),
    "L": ("ast", "keyword-graph", "Lite: BM25 + call graph, no ML models"),
}
DEFAULT_CONFIGS = ["A", "B", "B2", "C0", "C", "D", "L"]

CITATION_PATTERN = re.compile(r"\[([^\[\]\s:]+?):(\d+)(?:-(\d+))?\]")


# ---------------------------------------------------------------- loading + matching

def load_questions(path):
    questions = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        question = json.loads(line)
        for required_key in ("id", "repo", "commit", "type", "question", "answers"):
            if required_key not in question:
                raise ValueError(f"{path}:{line_number} is missing '{required_key}'")
        questions.append(question)
    return questions


def ranges_overlap(a_start, a_end, b_start, b_end):
    return a_start <= b_end and b_start <= a_end


def location_matches(file_path, start, end, answers):
    for answer in answers:
        same_file = file_path == answer["file"]
        if same_file and ranges_overlap(start, end, answer["start"], answer["end"]):
            return True
    return False


def first_relevant_rank(hits, answers):
    """1-based rank of the first correct hit, or None if nothing in the list is correct"""
    for rank, hit in enumerate(hits, start=1):
        if location_matches(hit["file_path"], hit["start_line"], hit["end_line"], answers):
            return rank
    return None


def parse_citations(answer_text):
    """'[src/a.py:12-40]' -> ('src/a.py', 12, 40). single lines like [a.py:7] -> (a.py, 7, 7)"""
    citations = []
    for match in CITATION_PATTERN.finditer(answer_text):
        file_path = match.group(1)
        start = int(match.group(2))
        end = int(match.group(3)) if match.group(3) else start
        citations.append((file_path, start, end))
    return citations


# ---------------------------------------------------------------- indexing at the pinned commit

def ensure_indexed(repo, commit, strategy, embed_model):
    owner, name = parse_repo_url(repo)
    collection = store.collection_name(repo_id(owner, name), strategy)
    wanted_embed_model = embed_model or config.EMBED_MODEL

    manifest = load_manifest()
    existing = manifest.get(collection)
    already_good = (
        existing is not None
        and existing["commit"] == commit
        and existing["embed_model"] == wanted_embed_model
        and config.bm25_dir().joinpath(f"{collection}.pkl").exists()
    )
    if already_good:
        print(f"[eval] {repo} ({strategy}) already indexed at {commit[:8]}, skipping")
        return
    index_repo(repo, strategy=strategy, embed_model=embed_model, ref=commit)


# ---------------------------------------------------------------- metrics

def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize(records, k):
    total = len(records)
    if total == 0:
        return None
    ranks = [r["rank"] for r in records]
    hit_at_1 = sum(1 for rank in ranks if rank == 1)
    hit_at_k = sum(1 for rank in ranks if rank is not None and rank <= k)
    reciprocal_ranks = [1.0 / rank if (rank is not None and rank <= k) else 0.0 for rank in ranks]
    latencies = [r["total_ms"] for r in records]

    summary = {
        "n": total,
        "recall_at_1": hit_at_1 / total,
        "recall_at_k": hit_at_k / total,
        "mrr": sum(reciprocal_ranks) / total,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
    }

    answered = [r for r in records if "citations" in r]
    if answered:
        all_citations = [c for r in answered for c in r["citations"]]
        correct_citations = [c for c in all_citations if c["correct"]]
        answers_with_a_hit = [r for r in answered if any(c["correct"] for c in r["citations"])]
        summary["cite_precision"] = len(correct_citations) / len(all_citations) if all_citations else 0.0
        summary["answer_hit"] = len(answers_with_a_hit) / len(answered)
    return summary


def _pct(value):
    return f"{value * 100:.0f}%"


def summarize_agent(agent_records):
    if not agent_records:
        return None
    total = len(agent_records)
    all_citations = [c for r in agent_records for c in r["citations"]]
    correct_citations = [c for c in all_citations if c["correct"]]
    return {
        "n": total,
        "answer_hit": sum(1 for r in agent_records if any(c["correct"] for c in r["citations"])) / total,
        "cite_precision": len(correct_citations) / len(all_citations) if all_citations else 0.0,
        "evidence_recall": sum(1 for r in agent_records if r["evidence_found"]) / total,
        "avg_steps": sum(r["steps"] for r in agent_records) / total,
        "p50_seconds": percentile([r["seconds"] for r in agent_records], 50),
    }


def build_report(results, k, run_info, agent_summary=None):
    lines = []
    lines.append(f"# RepoLens eval - {run_info['started']}")
    lines.append("")
    lines.append(f"- questions: {run_info['questions']} across {run_info['repos']} repos")
    lines.append(f"- embedding: `{run_info['embed_model']}`, reranker: `{run_info['rerank_model']}`, k = {k}")
    lines.append("")

    lines.append("## Retrieval")
    lines.append("")
    lines.append(f"| Config | Recall@1 | Recall@{k} | MRR | p50 ms | p95 ms |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for config_name, result in results.items():
        overall = result["overall"]
        lines.append(
            f"| {config_name}. {CONFIGS[config_name][2]} | {_pct(overall['recall_at_1'])} | "
            f"{_pct(overall['recall_at_k'])} | {overall['mrr']:.3f} | "
            f"{overall['p50_ms']:.0f} | {overall['p95_ms']:.0f} |"
        )

    # answer quality: single-shot ask per config, and the agent
    answer_rows = []
    for config_name, result in results.items():
        overall = result["overall"]
        if "cite_precision" in overall:
            answer_rows.append(f"| ask on config {config_name} | {_pct(overall['answer_hit'])} | "
                               f"{_pct(overall['cite_precision'])} | 1 retrieval | - |")
    if agent_summary:
        answer_rows.append(f"| agent | {_pct(agent_summary['answer_hit'])} | {_pct(agent_summary['cite_precision'])} | "
                           f"{agent_summary['avg_steps']:.1f} tool calls | {agent_summary['p50_seconds']:.1f} s |")
    if answer_rows:
        lines.append("")
        lines.append("## Answer quality")
        lines.append("")
        lines.append("| Method | Answer hit | Cite prec. | Avg work | p50 time |")
        lines.append("| --- | --- | --- | --- | --- |")
        lines.extend(answer_rows)
        lines.append("")
        lines.append("Answer hit = the answer cites at least one ground-truth location. "
                     "Cite prec. = share of all citations that point at a ground-truth location.")
        if agent_summary:
            lines.append(f"Agent evidence recall (a ground-truth location showed up in any tool result): "
                         f"{_pct(agent_summary['evidence_recall'])}.")

    lines.append("")
    lines.append(f"## Recall@{k} by slice")
    lines.append("")
    slice_names = list(next(iter(results.values()))["slices"].keys())
    lines.append("| Config | " + " | ".join(slice_names) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in slice_names) + " |")
    for config_name, result in results.items():
        cells = []
        for slice_name in slice_names:
            slice_summary = result["slices"][slice_name]
            cells.append(f"{_pct(slice_summary['recall_at_k'])} (n={slice_summary['n']})" if slice_summary else "-")
        lines.append(f"| {config_name} | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("Slices: question type, and whether the question names the answer's symbol "
                 "(`names symbol`) or describes it in plain words (`paraphrased`).")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main loop

def run_eval(questions_path="eval/questions.jsonl", config_names=None, k=config.TOP_K, embed_model=None,
             rerank_model=None, with_answers=False, with_agent=False, limit=None, repo_filter=None,
             out_dir=None, min_recall=None):
    config_names = config_names or DEFAULT_CONFIGS
    for config_name in config_names:
        if config_name not in CONFIGS:
            raise RuntimeError(f"unknown config '{config_name}', pick from {list(CONFIGS)}")

    questions = load_questions(questions_path)
    if repo_filter:
        questions = [q for q in questions if q["repo"] in repo_filter]
    if limit:
        questions = questions[:limit]
    if not questions:
        raise RuntimeError("no questions to run")

    # separate folder so eval never messes with the user's normal index
    original_data_dir = config.DATA_DIR
    config.use_data_dir(original_data_dir / "eval")
    try:
        # 1) index every repo at its pinned commit, once per chunk strategy
        strategies_needed = {CONFIGS[name][0] for name in config_names}
        if with_agent:
            strategies_needed.add("ast")  # the agent always searches the AST index
        strategies_needed = sorted(strategies_needed)
        repo_commits = {}
        for question in questions:
            repo_commits[question["repo"]] = question["commit"]
        for repo, commit in repo_commits.items():
            for strategy in strategies_needed:
                ensure_indexed(repo, commit, strategy, embed_model)

        # 2) warm up each config once so model loading doesn't count as latency
        for config_name in config_names:
            strategy, mode, _ = CONFIGS[config_name]
            first = questions[0]
            retrieve(first["repo"], first["question"], strategy=strategy, mode=mode, top_k=k,
                     rerank_model=rerank_model)

        # 3) ask everything
        if with_answers:
            from repolens.llm import ask_ollama

        results = {}
        for config_name in config_names:
            strategy, mode, description = CONFIGS[config_name]
            print(f"[eval] config {config_name}: {description}")
            records = []
            for question in questions:
                timings = {}
                hits = retrieve(question["repo"], question["question"], strategy=strategy, mode=mode,
                                top_k=k, rerank_model=rerank_model, timings=timings)
                rank = first_relevant_rank(hits, question["answers"])
                record = {
                    "id": question["id"],
                    "type": question["type"],
                    "mentions_symbol": question.get("mentions_symbol", False),
                    "rank": rank,
                    "total_ms": timings["total_ms"],
                    "top_hits": [f"{h['file_path']}:{h['start_line']}-{h['end_line']} {h.get('symbol', '')}"
                                 for h in hits],
                }

                if with_answers:
                    answer_text = ask_ollama(question["question"], hits)
                    citation_records = []
                    for file_path, start, end in parse_citations(answer_text):
                        is_correct = location_matches(file_path, start, end, question["answers"])
                        citation_records.append({"cite": f"{file_path}:{start}-{end}", "correct": is_correct})
                    record["answer"] = answer_text
                    record["citations"] = citation_records

                records.append(record)
                mark = "ok " if rank is not None and rank <= k else "MISS"
                print(f"  {mark} {question['id']:<14} rank={rank}")

            slices = {
                "location": summarize([r for r in records if r["type"] == "location"], k),
                "understanding": summarize([r for r in records if r["type"] == "understanding"], k),
                "relationship": summarize([r for r in records if r["type"] == "relationship"], k),
                "names symbol": summarize([r for r in records if r["mentions_symbol"]], k),
                "paraphrased": summarize([r for r in records if not r["mentions_symbol"]], k),
            }
            results[config_name] = {"overall": summarize(records, k), "slices": slices, "records": records}

        # 4) the agent, if asked: same questions, multi-step tool use, scored on its citations
        agent_records = []
        if with_agent:
            from repolens.agent import run_agent
            print("[eval] agent")
            for question in questions:
                agent_result = run_agent(question["repo"], question["question"], rerank_model=rerank_model)
                citation_records = []
                for file_path, start, end in parse_citations(agent_result["answer"]):
                    is_correct = location_matches(file_path, start, end, question["answers"])
                    citation_records.append({"cite": f"{file_path}:{start}-{end}", "correct": is_correct})
                evidence_found = any(location_matches(f, s, e, question["answers"])
                                     for f, s, e in agent_result["locations"])
                agent_records.append({
                    "id": question["id"],
                    "type": question["type"],
                    "answer": agent_result["answer"],
                    "citations": citation_records,
                    "steps": len(agent_result["steps"]),
                    "tools_used": [step["tool"] for step in agent_result["steps"]],
                    "seconds": agent_result["seconds"],
                    "evidence_found": evidence_found,
                })
                hit = any(c["correct"] for c in citation_records)
                print(f"  {'ok ' if hit else 'MISS'} {question['id']:<14} steps={len(agent_result['steps'])}")
    finally:
        config.use_data_dir(original_data_dir)

    # 4) report
    run_info = {
        "started": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "questions": len(questions),
        "repos": len({q["repo"] for q in questions}),
        "embed_model": embed_model or config.EMBED_MODEL,
        "rerank_model": rerank_model or config.RERANK_MODEL,
    }
    agent_summary = summarize_agent(agent_records)
    report = build_report(results, k, run_info, agent_summary)

    out_folder = Path(out_dir) if out_dir else Path(questions_path).parent / "results"
    out_folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_folder / f"results-{stamp}.md").write_text(report, encoding="utf-8")
    raw = {"run": run_info, "k": k, "results": results,
           "agent": {"summary": agent_summary, "records": agent_records} if with_agent else None}
    (out_folder / f"results-{stamp}.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")

    print()
    print(report)
    print(f"[eval] saved to {out_folder / f'results-{stamp}.md'} (+ .json with every question's top hits)")
    # regression gate for CI: fail loudly if the LAST config's Recall@k dropped below the bar
    if min_recall is not None:
        gated_config = config_names[-1]
        achieved = results[gated_config]["overall"]["recall_at_k"]
        if achieved < min_recall:
            raise RuntimeError(f"config {gated_config} Recall@{k} is {achieved:.1%}, below the required "
                               f"{min_recall:.0%}. a retrieval change made things worse.")
        print(f"[eval] gate passed: config {gated_config} Recall@{k} {achieved:.1%} >= {min_recall:.0%}")
    return results
