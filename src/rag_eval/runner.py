"""Running a question set through a RAG configuration and scoring every answer."""

import time
from dataclasses import asdict, dataclass, field

from ragscratch import RAG, ChatClient

from .dataset import QAItem
from .judge import judge_with_client
from .metrics import contains, exact_match, is_relevant, mean, reciprocal_rank, token_f1


@dataclass
class Record:
    id: str
    question: str
    type: str
    answerable: bool
    expected: list[str]
    answer: str
    abstained: bool
    correct: bool
    exact_match: float
    f1: float
    hit: bool
    reciprocal_rank: float
    citation_ok: bool | None
    judge: bool | None
    latency_ms: float
    retrieved: list[str] = field(default_factory=list)   # "file > section" of each retrieved chunk


@dataclass
class EvalRun:
    retriever: str
    k: int
    generator: str
    records: list[Record]
    summary: dict

    @property
    def name(self) -> str:
        return f"{self.retriever} k={self.k} {self.generator}"

    def failures(self) -> list[Record]:
        return [r for r in self.records if not r.correct]

    def to_dict(self) -> dict:
        return {"retriever": self.retriever, "k": self.k, "generator": self.generator,
                "summary": self.summary, "records": [asdict(r) for r in self.records]}


def score(item: QAItem, ans, latency_ms: float, judge: bool | None = None) -> Record:
    relevance = [is_relevant(h.chunk.text, h.chunk.source, item.answers, item.source) for h in ans.hits]
    if item.answerable:
        correct = not ans.abstained and bool(contains(ans.text, item.answers, item.match))
        # did the answer cite a passage that actually holds the answer? (None when it declined)
        citation_ok = None if ans.abstained else any(
            relevance[i - 1] for i in ans.citations if 0 < i <= len(relevance))
    else:
        correct = ans.abstained
        citation_ok = None
    return Record(
        id=item.id, question=item.question, type=item.type, answerable=item.answerable, expected=item.answers,
        answer=ans.text, abstained=ans.abstained, correct=correct,
        exact_match=exact_match(ans.text, item.answers) if item.answerable else 0.0,
        f1=token_f1(ans.text, item.answers) if item.answerable else 0.0,
        hit=any(relevance), reciprocal_rank=reciprocal_rank(relevance), citation_ok=citation_ok,
        judge=judge, latency_ms=round(latency_ms, 2),
        retrieved=[f"{h.chunk.source.replace(chr(92), '/').rsplit('/', 1)[-1]} > {h.chunk.section}" for h in ans.hits],
    )


def summarize(records: list[Record]) -> dict:
    answerable = [r for r in records if r.answerable]
    unanswerable = [r for r in records if not r.answerable]
    by_type = {}
    for t in sorted({r.type for r in records}):
        rs = [r for r in records if r.type == t]
        by_type[t] = {"n": len(rs), "accuracy": round(mean(r.correct for r in rs), 4)}
    judged = [r.judge for r in records if r.judge is not None]
    cites = [r.citation_ok for r in answerable if r.citation_ok is not None]
    return {
        "n": len(records),
        "accuracy": round(mean(r.correct for r in records), 4),
        "answerable_accuracy": round(mean(r.correct for r in answerable), 4),
        "exact_match": round(mean(r.exact_match for r in answerable), 4),
        "f1": round(mean(r.f1 for r in answerable), 4),
        "hit_at_k": round(mean(r.hit for r in answerable), 4),
        "mrr": round(mean(r.reciprocal_rank for r in answerable), 4),
        "citation_precision": round(mean(cites), 4) if cites else None,
        "false_refusals": sum(r.abstained for r in answerable),
        "unanswerable_refused": round(mean(r.abstained for r in unanswerable), 4) if unanswerable else None,
        "judge_accuracy": round(mean(judged), 4) if judged else None,
        "avg_latency_ms": round(mean(r.latency_ms for r in records), 2),
        "by_type": by_type,
    }


def evaluate(rag: RAG, items: list[QAItem], retriever: str = "hybrid", k: int = 4, generator: str = "extractive",
             judge_client: ChatClient | None = None, progress=None) -> EvalRun:
    """generator: "extractive" or "llm" (an OpenAI-compatible model from LLM_* settings)."""
    answerer = rag.answerer(generator)
    records = []
    for i, item in enumerate(items, 1):
        t0 = time.perf_counter()
        hits = rag.search(item.question, k=k, retriever=retriever)
        ans = answerer.answer(item.question, hits)
        latency = (time.perf_counter() - t0) * 1000
        verdict = judge_with_client(judge_client, item.question, item.answers, ans.text, item.match) \
            if judge_client else None
        records.append(score(item, ans, latency, verdict))
        if progress:
            progress(i, len(items))
    return EvalRun(retriever, k, answerer.mode, records, summarize(records))


def compare(rag: RAG, items, retrievers=("bm25", "dense", "hybrid"), ks=(4,), generator="extractive",
            judge_client=None) -> list[EvalRun]:
    return [evaluate(rag, items, r, k, generator, judge_client) for r in retrievers for k in ks]


def sweep_abstention(rag: RAG, items, thresholds=(0.15, 0.25, 0.35, 0.45, 0.55, 0.65), retriever="hybrid", k=3):
    """How the extractive answerer's refusal threshold trades refusing unanswerable
    questions against wrongly refusing answerable ones."""
    from ragscratch import ExtractiveAnswerer

    idf = rag._retriever("bm25").bm25.idf
    hits = {it.id: rag.search(it.question, k=k, retriever=retriever) for it in items}
    rows = []
    for th in thresholds:
        answerer = ExtractiveAnswerer(idf=idf, min_coverage=th)
        recs = [score(it, answerer.answer(it.question, hits[it.id]), 0.0) for it in items]
        ans = [r for r in recs if r.answerable]
        una = [r for r in recs if not r.answerable]
        rows.append({"threshold": th, "accuracy": round(mean(r.correct for r in recs), 4),
                     "answerable_accuracy": round(mean(r.correct for r in ans), 4),
                     "unanswerable_refused": round(mean(r.abstained for r in una), 4) if una else None,
                     "false_refusals": sum(r.abstained for r in ans)})
    return rows
