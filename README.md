# rag-eval-mcp

How often does my RAG system actually get the answer right? This repo answers that with numbers,
and it also turns the RAG system into an **MCP server**, so an AI assistant (in an editor, an agent,
the MCP Inspector) can search the documents, ask questions, and run the evaluation itself.

It sits on top of [rag-from-scratch](https://github.com/sahariya-divyansh/rag-from-scratch), my
from-scratch RAG pipeline (BM25, LSA embeddings, hybrid retrieval, cited answers).

There are two parts:

1. **An evaluation harness.** 56 hand-labelled questions about a sample document set, scored for
   answer correctness, retrieval quality, citations and refusals, across retrievers and values of k.
2. **An MCP server** with 7 tools. When the client supports MCP *sampling*, the `ask` and
   `judge_answer` tools send their prompt back to the **client's own model**. The server does the
   retrieval and the scoring, and the assistant's model writes the answer, so the server needs no API key.

## Results

Every configuration on the bundled question set, using the extractive answerer (no LLM, so anyone
can reproduce these numbers exactly with `rag-eval run -k 1,3,5`):

| retriever | k | accuracy | answerable | hit@k | MRR | citations ok | refused unanswerable | false refusals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **bm25** | **1** | **80.4%** | **88.0%** | 92.0% | 0.920 | 95.8% | 16.7% | 2 |
| bm25 | 3 | 78.6% | 86.0% | 94.0% | 0.927 | 93.8% | 16.7% | 2 |
| bm25 | 5 | 78.6% | 86.0% | 98.0% | 0.935 | 93.8% | 16.7% | 2 |
| dense | 1 | 71.4% | 78.0% | 82.0% | 0.820 | 89.1% | 16.7% | 4 |
| dense | 3 | 78.6% | 86.0% | 90.0% | 0.857 | 93.8% | 16.7% | 2 |
| dense | 5 | 78.6% | 86.0% | 94.0% | 0.865 | 93.8% | 16.7% | 2 |
| hybrid | 1 | 78.6% | 86.0% | 90.0% | 0.900 | 93.8% | 16.7% | 2 |
| hybrid | 3 | 78.6% | 86.0% | 92.0% | 0.907 | 93.8% | 16.7% | 2 |
| hybrid | 5 | 78.6% | 86.0% | 94.0% | 0.912 | 93.8% | 16.7% | 2 |

Accuracy by question type, for the best run (bm25, k=1):

| fact (31) | paraphrase (11) | table (3) | list (4) | multi-part (1) | unanswerable (6) |
|---:|---:|---:|---:|---:|---:|
| 100% | 63.6% | 100% | 75% | 0% | 16.7% |

The full report, with every failed question and the reason it failed, is in
[`results/report.md`](results/report.md). The raw per-question records are in
[`results/results.json`](results/results.json).

### What the numbers say

- **Retrieval is not the bottleneck. Picking the answer is.** With bm25 at k=5 the right passage is
  in the results for 98% of answerable questions, yet only 86% are answered correctly. Raising k
  makes hit@k go up and accuracy go *down* slightly, because the extractive answerer then has more
  distracting sentences to choose from.
- **Plain BM25 wins on this corpus.** The questions mostly reuse the documents' own words, and with
  36 chunks the LSA embeddings have little to learn from. Dense retrieval is clearly worst at k=1
  (82% hit@1), and hybrid lands in between. On a bigger corpus with real embeddings I'd expect
  this to change, and that's the point of measuring instead of assuming.
- **Paraphrases are where it breaks.** "How heavy is the Falcon X2?" never says *weight*, and "what
  can I spend on food per day" never says *meal allowance*. A lexical system can't bridge that.
- **Refusing is the weakest skill.** It declines only 1 of 6 questions whose answer isn't in the
  documents. "Who is the CEO of Kestrel Dynamics?" returns a sentence about Kestrel Dynamics,
  because the company name alone covers enough of the question.

### The refusal trade-off

The extractive answerer refuses when no sentence covers at least a set share of the question's
idf-weighted terms. Here is what happens when you move that threshold
(`rag-eval sweep`, hybrid, k=3):

| threshold | accuracy | answerable accuracy | unanswerable refused | false refusals |
|---:|---:|---:|---:|---:|
| 0.15 | 76.8% | 86.0% | 0% | 0 |
| **0.25** (default) | 78.6% | 86.0% | 17% | 2 |
| 0.35 | 78.6% | 84.0% | 33% | 4 |
| 0.45 | 78.6% | 82.0% | 50% | 5 |
| 0.55 | 78.6% | 78.0% | 83% | 8 |
| 0.65 | 69.6% | 68.0% | 83% | 14 |

Overall accuracy is flat between 0.25 and 0.55: each unanswerable question it learns to refuse
costs about one answerable question it now refuses wrongly. So the "right" threshold depends on
which mistake is worse for you. For an HR bot, a confident wrong answer is probably worse than
"I don't know". I kept 0.25 because the two questions it refuses there would have been answered
wrongly anyway (answerable accuracy is 86% at both 0.15 and 0.25). A threshold can't really tell
"related" from "answers the question", and that's the job I'd hand to an LLM (`--generator llm`).

## How answers are scored

Each question in [`questions.jsonl`](src/rag_eval/data/questions.jsonl) has the acceptable answers
and the document that contains them:

```json
{"id": "q01", "question": "How many days of paid annual leave do full-time employees get?",
 "answers": ["24 days"], "source": "employee-handbook.md", "type": "fact"}
{"id": "q33", "question": "What are the four data classification levels?",
 "answers": ["Public", "Internal", "Confidential", "Restricted"], "match": "all", ...}
{"id": "q51", "question": "Who is the CEO of Kestrel Dynamics?", "answers": [], "type": "unanswerable"}
```

| metric | meaning |
|---|---|
| **accuracy** | answerable: an expected answer appears in the reply (whole words, after normalisation). Unanswerable (`answers: []`): the system declined. |
| answerable | accuracy on answerable questions only |
| exact match / token F1 | SQuAD-style, reported for comparison. Full-sentence answers like "Employees get 24 days of paid leave [1]" never exactly match "24 days", which is why *contains* is the main signal. |
| hit@k | at least one retrieved chunk is **relevant**: it comes from the labelled source document *and* contains the answer |
| MRR | mean of 1 / rank of the first relevant chunk |
| citations ok | of the answers given, how many cite a passage that really holds the answer |
| refused unanswerable | share of unanswerable questions it declined |
| false refusals | answerable questions it declined |
| judge accuracy | optional: an LLM decides whether the reply states the same fact as the reference |

Normalisation lowercases the text, removes punctuation, articles and `[n]` citation markers, and
matches whole words only, so the expected "5 days" does not match "15 days".

String matching has known blind spots: it marks "two years" wrong when the reference says "2 years".
That's what the **LLM judge** is for (`--judge llm`, or the `judge_answer` MCP tool). It gets the
question, the reference and the reply, and must answer CORRECT or INCORRECT.

## The MCP server

```
rag-eval-mcp          # stdio server; or: rag-eval serve
```

| tool | what it does |
|---|---|
| `index_documents(path, chunk_size, overlap)` | index a folder of .md / .txt / .html / .pdf files (replaces the current index) |
| `list_documents()` | indexed files and chunk counts |
| `search(query, k, retriever)` | retrieval only: ranked chunks with scores, source and section |
| `ask(question, k, retriever, generator)` | answer with `[n]` citations, plus the passages used |
| `evaluate_answer(answer, expected, match)` | correct / exact match / token F1 for one answer |
| `judge_answer(question, expected, answer, match)` | LLM-as-judge verdict for one answer |
| `run_evaluation(retrievers, k, generator, questions_path, judge, limit)` | full evaluation: summary table, per-type accuracy, failures |

Resources: `rag://questions` (the question set) and `rag://report/latest` (Markdown report of the
last evaluation). Prompt: `evaluate_rag`, which asks the assistant to run the evaluation, group the
failures by cause and propose fixes.

By default the server indexes the bundled sample documents. Point it at your own with the
`RAG_EVAL_DOCS` environment variable or the `index_documents` tool.

### Sampling: the tool talks back to the AI

Normally an MCP server is passive: the AI calls a tool, the tool returns data. With
[sampling](https://modelcontextprotocol.io/specification/latest/client/sampling) the server can turn
around mid-call and ask the *client's* model to generate text. `ask` uses this to have the
assistant's own model write a grounded answer from the passages the server retrieved:

```mermaid
sequenceDiagram
    participant U as User
    participant A as AI assistant (MCP client)
    participant S as rag-eval server
    U->>A: "What do I do if my laptop is stolen?"
    A->>S: call ask(question)
    S->>S: hybrid retrieval: top-4 chunks
    S->>A: sampling/createMessage (passages + grounding rules)
    A->>A: its own model writes the answer
    A-->>S: "Report it to the Security team within 1 hour [1]"
    S->>S: parse and check the citations
    S-->>A: answer, citations, passages
    A->>U: answer with sources
```

`generator` decides who writes the answer:

| generator | who answers |
|---|---|
| `auto` (default) | the client's model via sampling if the client supports it, else the server's configured LLM, else extractive |
| `client` | the client's model only (an error if the client can't sample) |
| `llm` | an OpenAI-compatible endpoint set on the server (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`) |
| `extractive` | no model: the best-matching sentence, quoted with its citation |

`judge_answer` works the same way: the judging prompt goes to the client's model when it can sample.
Clients differ in sampling support, and the server checks the client's declared capabilities
before it asks, so a client without sampling still gets an answer.

### Connecting a client

Any MCP client that runs stdio servers works. The config is the same idea everywhere: a command and
optional environment variables.

**Cursor** (`~/.cursor/mcp.json`) and most clients that use the `mcpServers` format:

```json
{
  "mcpServers": {
    "rag-eval": {
      "command": "rag-eval-mcp",
      "env": { "RAG_EVAL_DOCS": "/absolute/path/to/your/docs" }
    }
  }
}
```

**VS Code** (`.vscode/mcp.json`):

```json
{
  "servers": {
    "rag-eval": { "type": "stdio", "command": "rag-eval-mcp" }
  }
}
```

**MCP Inspector**, to click through the tools in a browser:

```bash
npx @modelcontextprotocol/inspector rag-eval-mcp
```

If `rag-eval-mcp` isn't on the client's PATH (for example inside a virtualenv), use the full path,
e.g. `/home/you/project/.venv/bin/rag-eval-mcp`.

Things to try once it's connected: *"Use rag-eval to find out who approves remote work abroad"*,
*"Run the RAG evaluation with k=1,3,5 and tell me why the paraphrase questions fail"*, or pick the
`evaluate_rag` prompt.

## Quickstart

```bash
git clone https://github.com/sahariya-divyansh/rag-eval-mcp.git
cd rag-eval-mcp
pip install -e ".[dev]"        # pulls rag-from-scratch from GitHub, plus the MCP SDK

rag-eval run                                  # bm25, dense, hybrid at k=3
rag-eval run -r bm25,hybrid -k 1,3,5 --out results/
rag-eval sweep                                # refusal threshold trade-off
rag-eval serve                                # the MCP server on stdio
pytest                                        # 26 tests
```

### With an LLM

Any OpenAI-compatible endpoint works: Ollama locally, Groq, Together, OpenRouter, OpenAI, vLLM...

```bash
export LLM_BASE_URL=http://localhost:11434/v1   # Ollama
export LLM_MODEL=llama3.2
# export LLM_API_KEY=...                        # for hosted providers

rag-eval run --generator llm -r hybrid -k 4             # the LLM writes the answers
rag-eval run --generator llm --judge llm -r hybrid -k 4 # ... and an LLM grades them
```

The committed results only use the extractive answerer, because they have to be reproducible by
anyone without a GPU or an API key. Running with `--generator llm` gives your model's numbers on the
same questions.

### Your own documents and questions

```bash
rag-eval run --docs path/to/docs --questions my_questions.jsonl --out results/
```

Write one JSON object per line: `question`, `answers` (an empty list means "should be declined"),
and optionally `id`, `source` (needed for hit@k and MRR), `type` (to group results) and
`match: "all"` for multi-part answers.

## Being honest about this benchmark

- **It's small.** 56 questions, so one question is worth 1.8 points of accuracy. The differences
  between most rows of the table are one or two questions.
- **I wrote the documents, the questions and the RAG system.** While building the extractive
  answerer I looked at failures on questions like these, so the numbers are optimistic. Treat
  the question set as a regression test (CI checks accuracy doesn't drop), not as a benchmark of
  how good the approach is in general.
- Every reference answer is checked to appear verbatim in its source document (there is a test for
  it), so a failure is always the system's fault, never a typo in the labels.

## Project layout

```
src/rag_eval/
  dataset.py     question format, loading and saving
  metrics.py     normalisation, exact match, F1, contains, relevance, MRR
  judge.py       LLM-as-judge prompt and verdict parsing
  runner.py      evaluate / compare configurations, threshold sweep
  report.py      Markdown report with failure reasons
  server.py      MCP server: tools, sampling resolvers, resources, prompt
  cli.py         rag-eval run | sweep | serve
  data/          sample documents and the 56 labelled questions
tests/           metrics, runner and CLI, and the MCP server through a real in-memory client session
results/         committed report.md, results.json, sweep.md
```

The MCP tests connect a real MCP client to the server in memory. A fake sampling callback plays the
client's model, so the tests check that the server sends the retrieved passages and the grounding
rules to the client, and handles the reply.

## License

MIT
