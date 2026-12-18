"""LLM-as-judge: ask a model whether an answer states the same fact as the reference.

String metrics miss correct paraphrases ("two years" vs "2-year") and can be
fooled by answers that mention the right number in the wrong context. A judge
model reads the question, the reference and the candidate and returns a verdict.
The prompt is shared by the two ways of reaching a model: an OpenAI-compatible
endpoint (judge="llm") and, through the MCP server, the client's own model via
sampling.
"""

import re

JUDGE_SYSTEM = "You grade answers to questions about a set of company documents. You are strict but fair."

JUDGE_TEMPLATE = """Question: {question}

Reference answer: {reference}

Candidate answer: {answer}

Is the candidate answer correct? It is correct if it states the same fact as the reference answer, even in different words or with extra detail that does not contradict it. It is incorrect if it gives a different fact, leaves out part of what the question asks for, or says it does not know.{unanswerable_note}

Reply with one word: CORRECT or INCORRECT."""

_UNANSWERABLE_NOTE = (" Here the reference says the documents do not contain the answer, so the candidate is correct "
                      "only if it declines to answer.")


def judge_prompt(question: str, reference: list[str], answer: str, match: str = "any") -> str:
    if reference:
        joiner = " and " if match == "all" else " / "
        ref, note = joiner.join(reference), ""
    else:
        ref, note = "(the documents do not contain this information)", _UNANSWERABLE_NOTE
    return JUDGE_TEMPLATE.format(question=question, reference=ref, answer=answer, unanswerable_note=note)


def parse_verdict(text: str) -> bool | None:
    """True for CORRECT, False for INCORRECT, None if the reply is neither."""
    t = text.strip().upper()
    if re.search(r"\bINCORRECT\b", t):
        return False
    if re.search(r"\bCORRECT\b", t):
        return True
    return None


def judge_with_client(client, question, reference, answer, match="any") -> bool | None:
    reply = client.chat([{"role": "system", "content": JUDGE_SYSTEM},
                         {"role": "user", "content": judge_prompt(question, reference, answer, match)}],
                        max_tokens=5, temperature=0.0)
    return parse_verdict(reply)
