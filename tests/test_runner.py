import json

import pytest
from ragscratch import RAG

from rag_eval import DEFAULT_DOCS, DEFAULT_QUESTIONS, QAItem, compare, evaluate, load_questions, sweep_abstention
from rag_eval.cli import main as cli_main
from rag_eval.dataset import save_questions
from rag_eval.report import render_report


@pytest.fixture(scope="module")
def rag():
    return RAG.from_paths(DEFAULT_DOCS)


def test_bundled_question_set_is_consistent():
    items = load_questions()
    assert len(items) >= 50
    assert len({it.id for it in items}) == len(items)
    docs = {p.name: p.read_text(encoding="utf-8") for p in DEFAULT_DOCS.glob("*.md")}
    for it in items:
        assert it.match in ("any", "all")
        if it.answerable:
            assert it.source in docs, it.id
            # every reference answer is literally in its source document
            assert all(a in docs[it.source] for a in it.answers), it.id
    assert any(not it.answerable for it in items)


def test_load_and_save_roundtrip(tmp_path):
    items = [QAItem("a", "Q?", ["x"], "doc.md"), QAItem("b", "Unanswerable?", [], None, "unanswerable")]
    path = tmp_path / "q.jsonl"
    save_questions(items, path)
    assert load_questions(path) == items


def test_missing_question_field_is_reported(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"answers": ["x"]}\n')
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        load_questions(path)


def test_evaluate_scores_answers_and_retrieval(rag):
    items = [
        QAItem("ok", "How many days of paid annual leave do full-time employees get?", ["24 days"],
               "employee-handbook.md"),
        QAItem("wrong", "How many days of paid annual leave do full-time employees get?", ["99 days"],
               "employee-handbook.md"),
        QAItem("none", "What is the company's stock price?", [], None, "unanswerable"),
    ]
    run = evaluate(rag, items, retriever="bm25", k=3)
    ok, wrong, none = run.records
    assert ok.correct and ok.hit and ok.reciprocal_rank > 0 and ok.citation_ok
    assert not wrong.correct and not wrong.hit and wrong.reciprocal_rank == 0
    assert none.correct and none.abstained
    s = run.summary
    assert s["n"] == 3 and s["accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["unanswerable_refused"] == 1.0 and s["false_refusals"] == 0
    assert set(s["by_type"]) == {"fact", "unanswerable"}
    assert [r.id for r in run.failures()] == ["wrong"]


def test_full_bundled_eval_stays_above_floor(rag):
    # a regression guard: the numbers in the README come from this configuration
    run = evaluate(rag, load_questions(), retriever="bm25", k=1)
    assert run.summary["accuracy"] >= 0.75
    assert run.summary["hit_at_k"] >= 0.85


def test_compare_and_report(rag):
    items = load_questions()[:8]
    runs = compare(rag, items, ["bm25", "hybrid"], [1, 3])
    assert [r.name for r in runs] == ["bm25 k=1 extractive", "bm25 k=3 extractive",
                                      "hybrid k=1 extractive", "hybrid k=3 extractive"]
    md = render_report(runs, "questions.jsonl", "docs")
    assert "| bm25 k=1 extractive |" in md and "## Accuracy by question type" in md
    json.dumps([r.to_dict() for r in runs])   # serialisable


def test_sweep_trades_refusals(rag):
    rows = sweep_abstention(rag, load_questions(), thresholds=(0.1, 0.9))
    low, high = rows
    assert high["unanswerable_refused"] >= low["unanswerable_refused"]
    assert high["false_refusals"] >= low["false_refusals"]


def test_cli_run_writes_report(tmp_path, capsys):
    cli_main(["run", "-r", "bm25", "-k", "1,3", "--limit", "10", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "| bm25 | 1 | extractive |" in out and "| bm25 | 3 | extractive |" in out
    assert (tmp_path / "report.md").read_text().startswith("# ")
    assert len(json.loads((tmp_path / "results.json").read_text())) == 2


def test_cli_sweep(capsys):
    cli_main(["sweep", "--questions", str(DEFAULT_QUESTIONS)])
    out = capsys.readouterr().out
    assert "| threshold |" in out and "| 0.25 |" in out
