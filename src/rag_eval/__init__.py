"""Evaluation harness and MCP server for the ragscratch RAG pipeline."""

from .dataset import DEFAULT_DOCS, DEFAULT_QUESTIONS, QAItem, load_questions
from .metrics import contains, exact_match, normalize, token_f1
from .runner import EvalRun, Record, compare, evaluate, sweep_abstention

__version__ = "0.1.0"
__all__ = ["QAItem", "load_questions", "DEFAULT_DOCS", "DEFAULT_QUESTIONS", "normalize", "exact_match",
           "token_f1", "contains", "evaluate", "compare", "sweep_abstention", "EvalRun", "Record"]
