from rag_eval.judge import judge_prompt, parse_verdict
from rag_eval.metrics import contains, exact_match, is_relevant, normalize, reciprocal_rank, token_f1


def test_normalize_drops_citations_punctuation_and_articles():
    assert normalize("The answer is 72 hours [2].") == "answer is 72 hours"
    assert normalize("Operating range: up to 45 °C") == "operating range up to 45 c"
    assert normalize("A  B,\tC") == "b c"


def test_exact_match_and_f1():
    assert exact_match("72 hours.", ["72 hours"]) == 1.0
    assert exact_match("within 72 hours", ["72 hours"]) == 0.0
    assert token_f1("within 72 hours", ["72 hours"]) == 0.8
    assert token_f1("nothing in common", ["72 hours"]) == 0.0
    assert token_f1("x", ["a b", "x"]) == 1.0   # best over references


def test_contains_is_whole_word():
    assert contains("Report it within 72 hours [1].", ["72 hours"])
    assert not contains("Report it within 172 hours.", ["72 hours"])
    assert not contains("costs 12 euros", ["2 euros"])


def test_contains_any_vs_all():
    ans = "Bring your laptop and your badge."
    assert contains(ans, ["laptop", "passport"], "any")
    assert not contains(ans, ["laptop", "passport"], "all")
    assert contains(ans, ["laptop", "badge"], "all")


def test_relevance_needs_right_source_and_answer():
    assert is_relevant("Leave is 25 days.", "docs/handbook.md", ["25 days"], "handbook.md")
    assert not is_relevant("Leave is 25 days.", "docs/faq.md", ["25 days"], "handbook.md")
    assert not is_relevant("Leave is generous.", "docs/handbook.md", ["25 days"], "handbook.md")


def test_reciprocal_rank():
    assert reciprocal_rank([False, True, False]) == 0.5
    assert reciprocal_rank([True]) == 1.0
    assert reciprocal_rank([False, False]) == 0.0


def test_judge_prompt_and_verdicts():
    p = judge_prompt("How long?", ["72 hours"], "Three days.")
    assert "Reference answer: 72 hours" in p and "Candidate answer: Three days." in p
    assert "declines" in judge_prompt("CEO?", [], "I don't know")
    assert " and " in judge_prompt("What?", ["a", "b"], "a", match="all")
    assert parse_verdict("CORRECT") is True
    assert parse_verdict("incorrect.") is False
    assert parse_verdict("Correct, because...") is True
    assert parse_verdict("maybe") is None
