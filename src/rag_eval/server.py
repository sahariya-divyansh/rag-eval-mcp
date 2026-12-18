"""MCP server: lets an AI assistant use the RAG system and evaluate it.

Any MCP client (Cursor, VS Code, Windsurf, the MCP Inspector, your own agent...)
can connect over stdio and call these tools:

    index_documents   build an index over a folder of documents
    list_documents    what is indexed
    search            retrieval only: ranked chunks with scores
    ask               retrieve + answer, with citations
    evaluate_answer   score one answer against reference answers
    judge_answer      LLM-as-judge for one answer
    run_evaluation    run a labelled question set and get the metrics + failures

The interesting part is that the tools can talk back to the AI. When the client
supports MCP *sampling*, `ask` and `judge_answer` send their prompt to the
client's own model: the server does the retrieval and the bookkeeping, the
assistant's model writes the answer or the verdict. No API key is needed on the
server side. Clients without sampling get the configured OpenAI-compatible
model (LLM_* variables) or the offline extractive answerer instead.
"""

import os
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import Context, MCPServer, Resolve, Sample
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CreateMessageResult, SamplingMessage, TextContent
from ragscratch import RAG, ChatClient
from ragscratch.generation import NO_ANSWER, SYSTEM_PROMPT, Answer, build_messages, parse_citations

from .dataset import DEFAULT_DOCS, DEFAULT_QUESTIONS, load_questions
from .judge import JUDGE_SYSTEM, judge_prompt, judge_with_client, parse_verdict
from .metrics import contains, exact_match, token_f1
from .report import render_report, summary_table
from .runner import compare

GENERATORS = ("auto", "client", "llm", "extractive")


class State:
    """The index the tools work on, built lazily from RAG_EVAL_DOCS (or the bundled sample docs)."""

    def __init__(self):
        self.rag: RAG | None = None
        self.docs_path = Path(os.getenv("RAG_EVAL_DOCS") or DEFAULT_DOCS)
        self.last_report = "No evaluation has been run yet. Call run_evaluation first."

    def get(self) -> RAG:
        if self.rag is None:
            self.rag = RAG.from_paths(self.docs_path)
        return self.rag


state = State()

server = MCPServer(
    "rag-eval",
    instructions=(
        "Tools for a retrieval-augmented question answering system over a folder of documents. "
        "Use `ask` to answer questions from the documents (answers cite passages as [n]), `search` to inspect "
        "retrieval, and `run_evaluation` to measure accuracy on a labelled question set. By default the sample "
        "corpus describes a fictional drone company, Kestrel Dynamics."
    ),
)


def _client_can_sample(ctx: Context) -> bool:
    caps = ctx.client_capabilities
    return caps is not None and caps.sampling is not None


def _hit_dict(i, h):
    return {"n": i, "score": round(h.score, 4), "source": Path(h.chunk.source).name, "section": h.chunk.header,
            "text": h.chunk.text}


# ---------------------------------------------------------------------------
# indexing and retrieval

@server.tool()
def index_documents(path: str, chunk_size: int = 180, overlap: int = 30) -> dict:
    """Index a folder (or a single file) of .md, .txt, .html or .pdf documents. Replaces the current index."""
    p = Path(path).expanduser()
    if not p.exists():
        raise ToolError(f"{p} does not exist")
    state.rag = RAG.from_paths(p, chunk_size=chunk_size, overlap=overlap)
    state.docs_path = p
    return {"indexed": str(p), **state.rag.stats()}


@server.tool()
def list_documents() -> dict:
    """List the indexed documents with their number of chunks."""
    rag = state.get()
    counts = {}
    for c in rag.chunks:
        counts[Path(c.source).name] = counts.get(Path(c.source).name, 0) + 1
    return {"path": str(state.docs_path), "documents": counts, "total_chunks": len(rag.chunks)}


@server.tool()
def search(query: str, k: int = 4, retriever: str = "hybrid") -> dict:
    """Retrieve the k most relevant chunks. retriever: bm25 (keywords), dense (embeddings) or hybrid (both)."""
    hits = state.get().search(query, k=k, retriever=retriever)
    return {"query": query, "retriever": retriever, "results": [_hit_dict(i, h) for i, h in enumerate(hits, 1)]}


# ---------------------------------------------------------------------------
# answering: the client's own model through sampling, when it can

def _answer_with_client_model(question: str, k: int, retriever: str, generator: str, ctx: Context) -> Sample | None:
    """Resolver for `ask`: builds the RAG prompt and asks the client's model to answer it."""
    if generator not in ("auto", "client") or not _client_can_sample(ctx):
        return None
    hits = state.get().search(question, k=k, retriever=retriever)
    if not hits:
        return None
    user = build_messages(question, hits)[1]["content"]
    return Sample([SamplingMessage(role="user", content=TextContent(type="text", text=user))],
                  system_prompt=SYSTEM_PROMPT, max_tokens=400, temperature=0.0)


@server.tool()
def ask(
    question: str,
    k: int = 4,
    retriever: str = "hybrid",
    generator: str = "auto",
    sampled: Annotated[CreateMessageResult | None, Resolve(_answer_with_client_model)] = None,
) -> dict:
    """Answer a question from the indexed documents, citing passages as [n].

    generator: "client" uses your own model via MCP sampling, "llm" uses the server's configured
    OpenAI-compatible model, "extractive" quotes the best sentence without any model, and "auto"
    tries them in that order.
    """
    if generator not in GENERATORS:
        raise ToolError(f"generator must be one of {GENERATORS}")
    if generator == "client" and sampled is None:
        raise ToolError("this client does not support MCP sampling; use generator='llm' or 'extractive'")
    rag = state.get()
    hits = rag.search(question, k=k, retriever=retriever)

    if sampled is not None:
        text = sampled.content.text if isinstance(sampled.content, TextContent) else str(sampled.content)
        ans = Answer(question, text.strip(), hits, parse_citations(text, len(hits)), mode="client")
        used = f"client model ({sampled.model})"
    else:
        mode = generator
        if generator == "auto":
            mode = "llm" if ChatClient.from_env() else "extractive"
        ans = rag.answerer(mode).answer(question, hits)
        used = ans.mode
    return {"question": question, "answer": ans.text, "generator": used, "citations": ans.citations,
            "contexts": [_hit_dict(i, h) for i, h in enumerate(hits, 1)]}


# ---------------------------------------------------------------------------
# evaluation

@server.tool()
def evaluate_answer(answer: str, expected: list[str], match: str = "any") -> dict:
    """Score an answer against reference answers: contains (correctness), exact match and token F1.
    match="all" requires every expected string to appear."""
    return {"correct": bool(contains(answer, expected, match)), "exact_match": exact_match(answer, expected),
            "token_f1": round(token_f1(answer, expected), 4)}


def _judge_with_client_model(question: str, expected: list[str], answer: str, match: str, ctx: Context) -> Sample | None:
    if not _client_can_sample(ctx):
        return None
    prompt = judge_prompt(question, expected, answer, match)
    return Sample([SamplingMessage(role="user", content=TextContent(type="text", text=prompt))],
                  system_prompt=JUDGE_SYSTEM, max_tokens=5, temperature=0.0)


@server.tool()
def judge_answer(
    question: str,
    expected: list[str],
    answer: str,
    match: str = "any",
    sampled: Annotated[CreateMessageResult | None, Resolve(_judge_with_client_model)] = None,
) -> dict:
    """LLM-as-judge: does the answer state the same fact as the expected answer(s)?
    Uses your model via sampling if available, else the server's configured model,
    else falls back to string matching. Pass expected=[] for questions that should be declined,
    and match="all" when the answer must contain every expected item."""
    if sampled is not None:
        text = sampled.content.text if isinstance(sampled.content, TextContent) else ""
        return {"verdict": parse_verdict(text), "raw": text.strip(), "judge": f"client model ({sampled.model})"}
    client = ChatClient.from_env()
    if client:
        return {"verdict": judge_with_client(client, question, expected, answer, match), "judge": client.model}
    verdict = bool(contains(answer, expected, match)) if expected else answer.strip().startswith(NO_ANSWER[:12])
    return {"verdict": verdict, "judge": "string match (no model available)"}


@server.tool()
def run_evaluation(
    retrievers: str = "bm25,dense,hybrid",
    k: str = "3",
    generator: str = "extractive",
    questions_path: str | None = None,
    judge: str = "none",
    limit: int | None = None,
) -> dict:
    """Run a labelled question set against the RAG system and report metrics per configuration.

    retrievers: comma-separated (bm25, dense, hybrid). k: comma-separated values, e.g. "1,3,5".
    generator: extractive or llm. judge: none or llm (the server's configured model).
    questions_path: JSONL file; defaults to the bundled set for the sample documents.
    Returns a Markdown summary table, per-type accuracy and the failed questions of the best run.
    """
    items = load_questions(questions_path or DEFAULT_QUESTIONS)[:limit]
    judge_client = ChatClient() if judge == "llm" else None
    runs = compare(state.get(), items, [r.strip() for r in retrievers.split(",")],
                   [int(x) for x in str(k).split(",")], generator, judge_client)
    state.last_report = render_report(runs, Path(questions_path or DEFAULT_QUESTIONS).name,
                                     "bundled sample docs" if state.docs_path == DEFAULT_DOCS else str(state.docs_path))
    best = max(runs, key=lambda r: (r.summary["accuracy"], r.summary["mrr"]))
    return {
        "table": summary_table(runs),
        "runs": [{"name": r.name, **{key: v for key, v in r.summary.items() if key != "by_type"}} for r in runs],
        "best": best.name,
        "best_by_type": best.summary["by_type"],
        "failures": [{"id": f.id, "question": f.question, "expected": f.expected, "got": f.answer,
                      "retrieved": f.retrieved} for f in best.failures()[:20]],
        "report_resource": "rag://report/latest",
    }


# ---------------------------------------------------------------------------
# resources and prompts

@server.resource("rag://questions", mime_type="application/x-ndjson")
def questions_resource() -> str:
    """The bundled labelled question set (JSON lines)."""
    return DEFAULT_QUESTIONS.read_text(encoding="utf-8")


@server.resource("rag://report/latest", mime_type="text/markdown")
def latest_report() -> str:
    """Markdown report of the most recent run_evaluation call."""
    return state.last_report


@server.prompt()
def evaluate_rag() -> str:
    """Evaluate the RAG system and explain where it fails."""
    return ("Run run_evaluation with retrievers='bm25,dense,hybrid' and k='1,3,5'. Then: "
            "1) say which configuration is best and why, using hit@k and MRR to separate retrieval problems "
            "from answer-selection problems; 2) go through the failures, group them by cause, and for a few "
            "of them call search to look at what was retrieved; 3) suggest concrete changes to chunking, "
            "retrieval or answering, and say which metric each change should move.")


def main():
    server.run()


if __name__ == "__main__":
    main()
