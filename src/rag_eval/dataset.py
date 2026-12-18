"""Question sets: one JSON object per line.

    {"id": "q01", "question": "...", "answers": ["24 days"], "source": "employee-handbook.md", "type": "fact"}

- answers: acceptable answer strings. An empty list means the question is not
  answerable from the documents, and the right behaviour is to say so.
- match: "any" (default, one of the answers must appear) or "all" (every
  listed part must appear, for questions like "what are the four levels?").
- source: file name of the document that contains the answer.
- type: free-form label used to break results down (fact, paraphrase, table...).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_DOCS = DATA_DIR / "docs"
DEFAULT_QUESTIONS = DATA_DIR / "questions.jsonl"


@dataclass
class QAItem:
    id: str
    question: str
    answers: list[str] = field(default_factory=list)
    source: str | None = None
    type: str = "fact"
    match: str = "any"

    @property
    def answerable(self) -> bool:
        return bool(self.answers)


def load_questions(path=None) -> list[QAItem]:
    path = Path(path or DEFAULT_QUESTIONS)
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "question" not in row:
                raise ValueError(f"{path}:{n}: missing 'question'")
            row.setdefault("id", f"q{n:03d}")
            items.append(QAItem(**{k: v for k, v in row.items() if k in QAItem.__dataclass_fields__}))
    return items


def save_questions(items: list[QAItem], path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
