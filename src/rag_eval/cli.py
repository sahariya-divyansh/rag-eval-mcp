"""rag-eval: evaluate the RAG pipeline from the command line, or start the MCP server.

    rag-eval run                                   # bundled docs + questions, all retrievers, k=3
    rag-eval run -r bm25,hybrid -k 1,3,5 --out results/
    rag-eval run --generator llm --judge llm       # needs LLM_BASE_URL / LLM_MODEL
    rag-eval run --docs my_docs/ --questions my_questions.jsonl
    rag-eval sweep                                 # refusal threshold trade-off of the extractive answerer
    rag-eval serve                                 # MCP server over stdio
"""

import argparse
import json
import sys
from pathlib import Path

from ragscratch import RAG, ChatClient

from .dataset import DEFAULT_DOCS, DEFAULT_QUESTIONS, load_questions
from .report import render_report, summary_table
from .runner import compare, sweep_abstention


def _docs_label(docs) -> str:
    return "bundled sample docs" if Path(docs) == DEFAULT_DOCS else str(docs)


def cmd_run(args):
    rag = RAG.from_paths(args.docs)
    items = load_questions(args.questions)[: args.limit]
    judge = ChatClient() if args.judge == "llm" else None
    runs = compare(rag, items, args.retrievers.split(","), [int(x) for x in args.k.split(",")],
                   args.generator, judge)
    print(summary_table(runs))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(render_report(runs, Path(args.questions).name, _docs_label(args.docs)) + "\n")
        (out / "results.json").write_text(json.dumps([r.to_dict() for r in runs], indent=2) + "\n")
        print(f"\nwrote {out / 'report.md'} and {out / 'results.json'}")


def cmd_sweep(args):
    rows = sweep_abstention(RAG.from_paths(args.docs), load_questions(args.questions), retriever=args.retriever,
                            k=args.k)
    print("| threshold | accuracy | answerable accuracy | unanswerable refused | false refusals |")
    print("|---:|---:|---:|---:|---:|")
    for r in rows:
        refused = "-" if r["unanswerable_refused"] is None else f"{100 * r['unanswerable_refused']:.0f}%"
        print(f"| {r['threshold']:.2f} | {100 * r['accuracy']:.1f}% | {100 * r['answerable_accuracy']:.1f}% "
              f"| {refused} | {r['false_refusals']} |")


def cmd_serve(args):
    from .server import main as serve
    serve()


def main(argv=None):
    p = argparse.ArgumentParser(prog="rag-eval", description="Evaluate retrieval-augmented question answering.")
    sub = p.add_subparsers(dest="command", required=True)

    def data_opts(sp):
        sp.add_argument("--docs", default=str(DEFAULT_DOCS), help="documents to index (default: bundled sample)")
        sp.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="JSONL question set")

    sp = sub.add_parser("run", help="evaluate one or more configurations")
    data_opts(sp)
    sp.add_argument("-r", "--retrievers", default="bm25,dense,hybrid")
    sp.add_argument("-k", default="3", help="comma-separated k values, e.g. 1,3,5")
    sp.add_argument("--generator", choices=["extractive", "llm"], default="extractive")
    sp.add_argument("--judge", choices=["none", "llm"], default="none")
    sp.add_argument("--limit", type=int, default=None, help="only the first N questions")
    sp.add_argument("--out", help="directory for report.md and results.json")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("sweep", help="refusal-threshold trade-off for the extractive answerer")
    data_opts(sp)
    sp.add_argument("--retriever", default="hybrid")
    sp.add_argument("-k", type=int, default=3)
    sp.set_defaults(func=cmd_sweep)

    sp = sub.add_parser("serve", help="run the MCP server on stdio")
    sp.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
