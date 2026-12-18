"""Markdown reports for one or more evaluation runs."""


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def summary_table(runs) -> str:
    rows = ["| retriever | k | generator | accuracy | answerable | hit@k | MRR | token F1 | citations ok "
            "| refused unanswerable | false refusals |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        s = r.summary
        rows.append(f"| {r.retriever} | {r.k} | {r.generator} | {_pct(s['accuracy'])} | {_pct(s['answerable_accuracy'])} "
                    f"| {_pct(s['hit_at_k'])} | {s['mrr']:.3f} | {s['f1']:.3f} | {_pct(s['citation_precision'])} "
                    f"| {_pct(s['unanswerable_refused'])} | {s['false_refusals']} |")
    if any(r.summary.get("judge_accuracy") is not None for r in runs):
        rows.append("")
        rows.append("Judge accuracy: " + ", ".join(f"{r.name}: {_pct(r.summary['judge_accuracy'])}" for r in runs))
    return "\n".join(rows)


def type_table(runs) -> str:
    types = sorted({t for r in runs for t in r.summary["by_type"]})
    head = "| run | " + " | ".join(f"{t} (n={runs[0].summary['by_type'].get(t, {}).get('n', 0)})" for t in types) + " |"
    rows = [head, "|---|" + "---:|" * len(types)]
    for r in runs:
        cells = [_pct(r.summary["by_type"].get(t, {}).get("accuracy")) for t in types]
        rows.append(f"| {r.name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def failures_section(run, limit: int = 15) -> str:
    fails = run.failures()
    if not fails:
        return f"All {len(run.records)} questions answered correctly."
    out = [f"{len(fails)} of {len(run.records)} questions wrong. First {min(limit, len(fails))}:", ""]
    for r in fails[:limit]:
        expected = " + ".join(r.expected) if r.expected else "(should decline)"
        reason = ("refused, but the answer was in the documents" if r.answerable and r.abstained else
                  "answered, but should have declined" if not r.answerable else
                  "retrieval missed the passage" if not r.hit else "passage retrieved, wrong sentence chosen")
        out.append(f"- **{r.id}** ({r.type}) {r.question}  ")
        out.append(f"  expected: {expected} | got: {r.answer[:160]}  ")
        out.append(f"  why: {reason}")
    return "\n".join(out)


def render_report(runs, dataset_name: str = "", corpus: str = "") -> str:
    best = max(runs, key=lambda r: (r.summary["accuracy"], r.summary["mrr"]))
    parts = ["# RAG evaluation report", ""]
    if dataset_name or corpus:
        parts += [f"Questions: `{dataset_name}` ({runs[0].summary['n']}). Corpus: `{corpus}`.", ""]
    parts += ["## Summary", "", summary_table(runs), "",
              f"Best configuration: **{best.name}** with {_pct(best.summary['accuracy'])} accuracy.", "",
              "## Accuracy by question type", "", type_table(runs), "",
              f"## Failures of the best configuration ({best.name})", "", failures_section(best), ""]
    return "\n".join(parts)
