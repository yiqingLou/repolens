"""Command line entry.

  python -m repolens index psf/requests
  python -m repolens search psf/requests "where are redirects handled"
  python -m repolens ask psf/requests "how does Session.send handle redirects?"
  python -m repolens list
"""

import argparse
import json
import sys

from repolens import config
from repolens.indexer import _load_manifest, index_repo, retrieve


def _print_hits(hits):
    for rank, hit in enumerate(hits, start=1):
        citation = f"{hit['file_path']}:{hit['start_line']}-{hit['end_line']}"
        symbol = hit.get("symbol") or "-"
        print(f"{rank:>2}. {hit['score']:.3f}  {citation:<55} {symbol}")


def cmd_index(args):
    info = index_repo(args.repo, strategy=args.strategy, embed_model=args.embed_model,
                      include_tests=args.include_tests)
    print(json.dumps(info, indent=2))


def cmd_search(args):
    hits = retrieve(args.repo, args.question, strategy=args.strategy, top_k=args.top_k)
    _print_hits(hits)


def cmd_ask(args):
    from repolens.llm import ask_ollama
    hits = retrieve(args.repo, args.question, strategy=args.strategy, top_k=args.top_k)
    print("retrieved:")
    _print_hits(hits)
    print("\nanswer:\n")
    answer = ask_ollama(args.question, hits, model=args.model)
    print(answer)
    print("\nlinks:")
    for hit in hits:
        print(f"  {hit['url']}")


def cmd_list(args):
    manifest = _load_manifest()
    if not manifest:
        print("nothing indexed yet")
        return
    for collection, info in manifest.items():
        print(f"{info['repo']:<35} {info['strategy']:<6} {info['chunks']:>6} chunks  "
              f"{info['embed_model']}  ({info['index_seconds']}s)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="repolens", description="ask questions about a GitHub repo")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="clone + chunk + embed a repo")
    p_index.add_argument("repo", help="github url or owner/name")
    p_index.add_argument("--strategy", choices=["ast", "fixed"], default="ast")
    p_index.add_argument("--embed-model", default=None, help=f"default: {config.EMBED_MODEL} ('hashing' = offline)")
    p_index.add_argument("--include-tests", action="store_true", help="also index test files")
    p_index.set_defaults(func=cmd_index)

    for command_name, func, help_text in [
        ("search", cmd_search, "retrieval only, no LLM"),
        ("ask", cmd_ask, "retrieve + answer with the LLM"),
    ]:
        p = sub.add_parser(command_name, help=help_text)
        p.add_argument("repo")
        p.add_argument("question")
        p.add_argument("--strategy", choices=["ast", "fixed"], default="ast")
        p.add_argument("--top-k", type=int, default=config.TOP_K)
        if command_name == "ask":
            p.add_argument("--model", default=None, help=f"ollama model, default {config.OLLAMA_MODEL}")
        p.set_defaults(func=func)

    p_list = sub.add_parser("list", help="show indexed repos")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
