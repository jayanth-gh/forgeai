import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from src.agent_runner import AgentRuntime
from src.llm_client import ResilientLLMClient
from src.retriever import RAGRetriever
from src.schemas import AgentDefinition, OutputContract, RetrievalConfig


class FakeEmbedding:
    def embed(self, texts):
        for text in texts:
            value = text.lower()
            yield np.array(
                [
                    1.0 if "cat" in value or "feline" in value else 0.0,
                    1.0 if "bank" in value or "finance" in value else 0.0,
                    1.0,
                ],
                dtype=np.float32,
            )


def test_retriever_returns_relevant_chunks_and_applies_similarity_filter(monkeypatch):
    monkeypatch.setattr("src.retriever._get_embedding_model", lambda _: FakeEmbedding())
    retriever = RAGRetriever(
        [
            {"source": "cats.txt", "file_type": "txt", "content": "Feline facts."},
            {"source": "finance.txt", "file_type": "txt", "content": "Bank finance."},
        ],
        RetrievalConfig(top_k=2, min_similarity=0.8, chunk_size=100),
    )

    results = retriever.retrieve("cat")

    assert [item["source"] for item in results] == ["cats.txt"]
    assert results[0]["score"] >= 0.8
    assert set(results[0]) == {"chunk_id", "source", "text", "score"}
    assert retriever.retrieve("   ") == []
    assert RAGRetriever([], RetrievalConfig()).retrieve("cat") == []
    assert (
        RAGRetriever([], RetrievalConfig(top_k=0)).retrieve("cat")
        == []
    )


def test_csv_chunks_repeat_header(monkeypatch):
    monkeypatch.setattr("src.retriever._get_embedding_model", lambda _: FakeEmbedding())
    retriever = RAGRetriever(
        [
            {
                "source": "people.csv",
                "file_type": "csv",
                "content": "name,description\nAda,analyst\nGrace,engineer\n",
                "metadata": {"columns": ["name", "description"], "row_count": 2},
            }
        ],
        RetrievalConfig(chunk_size=32, chunk_overlap=0),
    )

    assert len(retriever.chunks) == 2
    assert all(chunk["text"].startswith("name,description\n") for chunk in retriever.chunks)
    assert "Ada,analyst" in retriever.chunks[0]["text"]
    assert "Grace,engineer" in retriever.chunks[1]["text"]


def test_agent_runtime_limits_tools_and_includes_output_contract(monkeypatch, tmp_path):
    monkeypatch.setattr("src.retriever._get_embedding_model", lambda _: FakeEmbedding())
    (tmp_path / "records.csv").write_text("name,total\nAda,12\n", encoding="utf-8")
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[
                SimpleNamespace(
                    id="call-1",
                    type="function",
                    function=SimpleNamespace(
                        name="calculator",
                        arguments=json.dumps({"expression": "2 + 3"}),
                    ),
                )
            ],
        ),
        SimpleNamespace(content="The result is 5.", tool_calls=None),
    ]

    class FakeLLM:
        def __init__(self):
            self.calls = []

        def chat_with_tools(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return responses.pop(0)

    llm_client = FakeLLM()
    definition = AgentDefinition(
        name="Math helper",
        description="Answers calculations",
        system_prompt="Use the provided context.",
        tools=["calculator"],
        retrieval=RetrievalConfig(top_k=2),
        output_contract=OutputContract(
            format="markdown",
            require_citations=True,
            refusal_phrase="Exact refusal.",
            max_words=25,
        ),
    )

    result = AgentRuntime(definition, str(tmp_path), llm_client).run_turn("2 + 3?")

    assert result["answer"] == "The result is 5."
    assert result["tools_called"] == ["calculator"]
    assert len(llm_client.calls) == 2
    first_messages, first_kwargs = llm_client.calls[0]
    assert [tool["function"]["name"] for tool in first_kwargs["tools"]] == ["calculator"]
    system_prompt = first_messages[0]["content"]
    assert "Output format: markdown" in system_prompt
    assert "Require citations: yes" in system_prompt
    assert "Exact refusal." in system_prompt
    assert "25 words" in system_prompt
    assert any(message["role"] == "tool" for message in llm_client.calls[1][0])


def test_agent_runtime_recovers_from_undeclared_tool_call(tmp_path):
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[
                SimpleNamespace(
                    id="call-typo",
                    type="function",
                    function=SimpleNamespace(
                        name="csv_logup",
                        arguments=json.dumps({"filename": "records.csv"}),
                    ),
                )
            ],
        ),
        SimpleNamespace(
            content="I can't answer because the requested lookup tool is unavailable.",
            tool_calls=None,
        ),
    ]

    class FakeLLM:
        def __init__(self):
            self.calls = []

        def chat_with_tools(self, messages, **kwargs):
            self.calls.append((list(messages), kwargs))
            return responses.pop(0)

    llm_client = FakeLLM()
    definition = AgentDefinition(
        name="CSV helper",
        description="Answers from CSV documents",
        system_prompt="Use the provided tools and documents.",
        tools=["csv_lookup"],
    )

    result = AgentRuntime(definition, str(tmp_path), llm_client).run_turn(
        "Look up a record."
    )

    assert result["answer"].startswith("I can't answer")
    assert result["tools_called"] == ["csv_logup"]
    tool_observation = json.loads(llm_client.calls[1][0][-1]["content"])
    assert tool_observation["error"] == (
        "Error: Tool 'csv_logup' is not declared or allowed. "
        "Available tools: csv_lookup."
    )
    assert llm_client.calls[1][0][-1]["tool_call_id"] == "call-typo"


def test_cli_single_query_entrypoint(monkeypatch, tmp_path, capsys):
    import run_agent

    agent_path = tmp_path / "agent.json"
    agent_path.write_text(
        AgentDefinition(
            name="CLI helper",
            description="Test agent",
            system_prompt="Answer briefly",
        ).model_dump_json(),
        encoding="utf-8",
    )
    docs_path = tmp_path / "docs"
    docs_path.mkdir()

    class FakeRuntime:
        def __init__(self, agent_def, docs_folder):
            assert agent_def.name == "CLI helper"
            assert docs_folder == str(docs_path)

        def run_turn(self, query):
            assert query == "hello"
            return {
                "answer": "Hi there.",
                "retrieved_sources": [],
                "retrieved_chunks": [],
                "tools_called": [],
                "latency_ms": 1.0,
            }

    monkeypatch.setattr(run_agent, "AgentRuntime", FakeRuntime)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_agent.py",
            "--agent",
            str(agent_path),
            "--docs",
            str(docs_path),
            "--query",
            "hello",
        ],
    )

    assert run_agent.main() == 0
    output = capsys.readouterr().out
    assert "CLI helper" in output
    assert "Hi there." in output


def test_chat_with_tools_omits_empty_tool_payload_and_returns_message():
    client = ResilientLLMClient()
    client.min_delay_seconds = 0
    message = SimpleNamespace(content="Done.", tool_calls=None)
    completion = Mock(
        choices=[SimpleNamespace(message=message)],
        usage=None,
    )
    create = Mock(return_value=completion)
    client.primary_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create),
        )
    )

    assert client.chat_with_tools([{"role": "user", "content": "hello"}]) is message
    assert "tools" not in create.call_args.kwargs
    assert "tool_choice" not in create.call_args.kwargs
    assert create.call_args.kwargs["max_tokens"] == 2048

    tool_schema = {
        "type": "function",
        "function": {"name": "current_date", "parameters": {"type": "object"}},
    }
    client.chat_with_tools(
        [{"role": "user", "content": "date"}],
        tools=[tool_schema],
    )
    assert create.call_args.kwargs["tools"] == [tool_schema]
    assert create.call_args.kwargs["tool_choice"] == "auto"
