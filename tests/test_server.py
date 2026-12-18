"""The MCP server, tested in-process through a real MCP client session."""

import json

import pytest
from mcp import Client
from mcp_types import CreateMessageResult, TextContent

from rag_eval import server as srv

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(srv, "state", srv.State())


class SamplingRecorder:
    """Plays the MCP client's model: records each sampling request and returns a canned reply."""

    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    async def __call__(self, context, params):
        self.requests.append(params)
        text = self.reply(params) if callable(self.reply) else self.reply
        return CreateMessageResult(role="assistant", content=TextContent(type="text", text=text),
                                   model="client-test-model")


def data(result):
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


async def test_tools_are_listed_with_clean_schemas():
    async with Client(srv.server) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert set(tools) == {"index_documents", "list_documents", "search", "ask", "evaluate_answer",
                          "judge_answer", "run_evaluation"}
    # the sampling result is filled in by the server, not by the caller
    assert "sampled" not in tools["ask"].input_schema["properties"]
    assert "sampled" not in tools["judge_answer"].input_schema["properties"]
    assert tools["ask"].input_schema["required"] == ["question"]


async def test_search_and_list_documents():
    async with Client(srv.server) as c:
        docs = data(await c.call_tool("list_documents", {}))
        res = data(await c.call_tool("search", {"query": "SEV1 response time", "k": 2, "retriever": "bm25"}))
    assert docs["total_chunks"] > 20 and "oncall-runbook.md" in docs["documents"]
    assert len(res["results"]) == 2 and res["results"][0]["source"] == "oncall-runbook.md"


async def test_ask_uses_the_client_model_through_sampling():
    model = SamplingRecorder("Employees get 24 days of paid annual leave [1].")
    async with Client(srv.server, sampling_callback=model) as c:
        out = data(await c.call_tool("ask", {"question": "How many days of paid leave do employees get?"}))
    assert out["generator"] == "client model (client-test-model)"
    assert out["answer"] == "Employees get 24 days of paid annual leave [1]."
    assert out["citations"] == [1]
    # the client's model received the retrieved passages and the grounding rules
    (req,) = model.requests
    prompt = req.messages[0].content.text
    assert "[1]" in prompt and "24 days" in prompt and "How many days of paid leave" in prompt
    assert "I don't know based on the provided documents." in req.system_prompt
    assert req.temperature == 0.0


async def test_ask_falls_back_to_extractive_without_sampling():
    async with Client(srv.server) as c:
        out = data(await c.call_tool("ask", {"question": "How many days of paid annual leave do full-time "
                                                         "employees get?"}))
        err = await c.call_tool("ask", {"question": "anything", "generator": "client"})
    assert out["generator"] == "extractive" and "24 days" in out["answer"]
    assert err.is_error and "sampling" in err.content[0].text


async def test_extractive_generator_skips_sampling_even_when_available():
    model = SamplingRecorder("should not be used")
    async with Client(srv.server, sampling_callback=model) as c:
        out = data(await c.call_tool("ask", {"question": "What are the core working hours?",
                                             "generator": "extractive"}))
    assert model.requests == [] and out["generator"] == "extractive"


async def test_judge_answer_via_sampling_and_fallback():
    model = SamplingRecorder("CORRECT")
    args = {"question": "How long is the warranty?", "expected": ["2 years"], "answer": "Two years of cover."}
    async with Client(srv.server, sampling_callback=model) as c:
        sampled = data(await c.call_tool("judge_answer", args))
    async with Client(srv.server) as c:
        fallback = data(await c.call_tool("judge_answer", args))
        declined = data(await c.call_tool("judge_answer", {"question": "CEO?", "expected": [],
                                                           "answer": "I don't know based on the provided documents."}))
    assert sampled["verdict"] is True and sampled["judge"] == "client model (client-test-model)"
    assert "Reference answer: 2 years" in model.requests[0].messages[0].content.text
    # string matching can't see that "Two years" == "2 years": exactly why a judge is useful
    assert fallback == {"verdict": False, "judge": "string match (no model available)"}
    assert declined["verdict"] is True


async def test_evaluate_answer():
    async with Client(srv.server) as c:
        out = data(await c.call_tool("evaluate_answer", {"answer": "It is 72 hours [2].", "expected": ["72 hours"]}))
    assert out == {"correct": True, "exact_match": 0.0, "token_f1": 0.6667}


async def test_run_evaluation_and_report_resource():
    async with Client(srv.server) as c:
        before = await c.read_resource("rag://report/latest")
        out = data(await c.call_tool("run_evaluation", {"retrievers": "bm25,hybrid", "k": "1,3", "limit": 12}))
        report = await c.read_resource("rag://report/latest")
        questions = await c.read_resource("rag://questions")
    assert "No evaluation has been run yet" in before.contents[0].text
    assert [r["name"] for r in out["runs"]] == ["bm25 k=1 extractive", "bm25 k=3 extractive",
                                                "hybrid k=1 extractive", "hybrid k=3 extractive"]
    assert all(r["n"] == 12 for r in out["runs"]) and out["best"] in [r["name"] for r in out["runs"]]
    assert out["table"].startswith("| retriever | k |")
    assert "| bm25 k=1 extractive |" in report.contents[0].text
    assert len(questions.contents[0].text.strip().splitlines()) >= 50


async def test_index_documents_replaces_the_index(tmp_path):
    (tmp_path / "notes.md").write_text("# Notes\n\nThe wifi password for the lab is heron-42.\n")
    model = SamplingRecorder(lambda p: "It is heron-42 [1]." if "heron-42" in p.messages[0].content.text
                             else "I don't know based on the provided documents.")
    async with Client(srv.server, sampling_callback=model) as c:
        stats = data(await c.call_tool("index_documents", {"path": str(tmp_path)}))
        out = data(await c.call_tool("ask", {"question": "What is the lab wifi password?"}))
        missing = await c.call_tool("index_documents", {"path": str(tmp_path / "nope")})
    assert stats["documents"] == 1 and stats["chunks"] == 1
    assert out["answer"] == "It is heron-42 [1]." and out["contexts"][0]["source"] == "notes.md"
    assert missing.is_error


async def test_prompt_is_available():
    async with Client(srv.server) as c:
        prompts = (await c.list_prompts()).prompts
        prompt = await c.get_prompt("evaluate_rag")
    assert [p.name for p in prompts] == ["evaluate_rag"]
    assert "run_evaluation" in prompt.messages[0].content.text
