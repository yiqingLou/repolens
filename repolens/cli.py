"""Command line entry.

  python -m repolens index psf/requests
  python -m repolens search psf/requests "where are redirects handled"
  python -m repolens search psf/requests "where are redirects handled" --mode vector
  python -m repolens ask psf/requests "how does Session.send handle redirects?"
  python -m repolens agent psf/requests "who calls resolve_proxies and why?"
  python -m repolens list
  python -m repolens serve                     # web API on http://127.0.0.1:8000
  python -m repolens eval                      # all configs on eval/questions.jsonl
  python -m repolens eval --configs B,C --limit 10
  python -m repolens eval --configs C --with-answers --with-agent   # agent vs single-shot ask
"""

import argparse
import json
import sys

from repolens import config


def _print_hits(hits):
    for rank, hit in enumerate(hits, start=1):
        citation = f"{hit['file_path']}:{hit['start_line']}-{hit['end_line']}"
        symbol = hit.get("symbol") or "-"
        print(f"{rank:>2}. {hit['score']:8.3f}  {citation:<55} {symbol}")


def cmd_index(args):
    from repolens.indexer import index_repo
    info = index_repo(args.repo, strategy=args.strategy, embed_model=args.embed_model,
                      include_tests=args.include_tests, ref=args.ref, full=args.full)
    print(json.dumps(info, indent=2))


def cmd_search(args):
    from repolens.retriever import retrieve
    timings = {}
    hits = retrieve(args.repo, args.question, strategy=args.strategy, mode=args.mode, top_k=args.top_k,
                    timings=timings)
    _print_hits(hits)
    print(f"\n({args.mode}, {timings['total_ms']:.0f} ms)")


def cmd_ask(args):
    from repolens.llm import ask_ollama
    from repolens.retriever import retrieve
    hits = retrieve(args.repo, args.question, strategy=args.strategy, mode=args.mode, top_k=args.top_k)
    print("retrieved:")
    _print_hits(hits)
    print("\nanswer:\n")
    answer = ask_ollama(args.question, hits, model=args.model)
    print(answer)
    print("\nlinks:")
    for hit in hits:
        print(f"  {hit['url']}")


def cmd_agent(args):
    from repolens.agent import run_agent

    def show_step(step):
        arguments_text = ", ".join(f"{key}={value!r}" for key, value in step["arguments"].items())
        first_line = step["result_preview"].split("\n")[0]
        print(f"  [{step['step']}] {step['tool']}({arguments_text})")
        print(f"      -> {first_line[:100]}")

    print(f"agent working on: {args.question}\n")
    result = run_agent(args.repo, args.question, max_steps=args.max_steps, model=args.model,
                       mode=args.mode, on_step=show_step)
    print(f"\nanswer ({len(result['steps'])} tool calls, {result['seconds']:.1f}s):\n")
    print(result["answer"])


def cmd_serve(args):
    from repolens.server import serve
    print(f"RepoLens API on http://{args.host}:{args.port}  (docs at /docs)")
    serve(host=args.host, port=args.port)


def cmd_list(args):
    from repolens.indexer import load_manifest
    manifest = load_manifest()
    if not manifest:
        print("nothing indexed yet")
        return
    for collection, info in manifest.items():
        print(f"{info['repo']:<35} {info['strategy']:<6} {info['chunks']:>6} chunks  "
              f"@{info['commit'][:8]}  {info['embed_model']}  ({info['index_seconds']}s)")


def cmd_eval(args):
    from repolens.evaluate import run_eval
    config_names = [name.strip() for name in args.configs.split(",")] if args.configs else None
    repo_filter = [name.strip() for name in args.repos.split(",")] if args.repos else None
    run_eval(
        questions_path=args.questions,
        config_names=config_names,
        k=args.k,
        embed_model=args.embed_model,
        rerank_model=args.rerank_model,
        with_answers=args.with_answers,
        with_agent=args.with_agent,
        min_recall=args.min_recall,
        limit=args.limit,
        repo_filter=repo_filter,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="repolens", description="ask questions about a GitHub repo")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="clone + chunk + embed a repo (vectors + BM25)")
    p_index.add_argument("repo", help="github url or owner/name")
    p_index.add_argument("--strategy", choices=["ast", "fixed"], default="ast")
    p_index.add_argument("--embed-model", default=None, help=f"default: {config.EMBED_MODEL} ('hashing' = offline)")
    p_index.add_argument("--include-tests", action="store_true", help="also index test files")
    p_index.add_argument("--ref", default=None, help="commit sha to pin to (default: latest)")
    p_index.add_argument("--full", action="store_true", help="rebuild from scratch instead of reusing unchanged chunks")
    p_index.set_defaults(func=cmd_index)

    for command_name, func, help_text in [
        ("search", cmd_search, "retrieval only, no LLM"),
        ("ask", cmd_ask, "retrieve + answer with the LLM"),
    ]:
        p = sub.add_parser(command_name, help=help_text)
        p.add_argument("repo")
        p.add_argument("question")
        p.add_argument("--strategy", choices=["ast", "fixed"], default="ast")
        p.add_argument("--mode", choices=config.MODES, default=config.DEFAULT_MODE)
        p.add_argument("--top-k", type=int, default=config.TOP_K)
        if command_name == "ask":
            p.add_argument("--model", default=None, help=f"ollama model, default {config.OLLAMA_MODEL}")
        p.set_defaults(func=func)

    p_agent = sub.add_parser("agent", help="let the LLM explore the repo with tools, multi-step")
    p_agent.add_argument("repo")
    p_agent.add_argument("question")
    p_agent.add_argument("--max-steps", type=int, default=config.AGENT_MAX_STEPS)
    p_agent.add_argument("--mode", choices=config.MODES, default=config.DEFAULT_MODE,
                         help="retrieval mode used by the search_code tool")
    p_agent.add_argument("--model", default=None, help=f"ollama model, default {config.OLLAMA_MODEL}")
    p_agent.set_defaults(func=cmd_agent)

    p_serve = sub.add_parser("serve", help="start the web API (the Next.js app in web/ talks to it)")
    p_serve.add_argument("--host", default=config.SERVER_HOST)
    p_serve.add_argument("--port", type=int, default=config.SERVER_PORT)
    p_serve.set_defaults(func=cmd_serve)

    p_list = sub.add_parser("list", help="show indexed repos")
    p_list.set_defaults(func=cmd_list)

    p_eval = sub.add_parser("eval", help="score retrieval on the eval question set")
    p_eval.add_argument("--questions", default="eval/questions.jsonl")
    p_eval.add_argument("--configs", default=None, help="comma list, default A,B,B2,C0,C,D,L")
    p_eval.add_argument("--repos", default=None, help="comma list of owner/name to keep")
    p_eval.add_argument("--limit", type=int, default=None, help="only the first N questions (quick check)")
    p_eval.add_argument("--k", type=int, default=config.TOP_K)
    p_eval.add_argument("--embed-model", default=None)
    p_eval.add_argument("--rerank-model", default=None, help=f"default {config.RERANK_MODEL} ('none' = skip)")
    p_eval.add_argument("--with-answers", action="store_true", help="also ask Ollama and score citations (slow)")
    p_eval.add_argument("--min-recall", type=float, default=None,
                        help="fail (exit 1) if the last config's Recall@k is below this, e.g. 0.8. used by CI")
    p_eval.add_argument("--with-agent", action="store_true", help="also run the agent and score its citations (slower)")
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
