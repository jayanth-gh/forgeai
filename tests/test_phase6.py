import json
import math
from io import BytesIO, TextIOWrapper
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
    Timeout,
)
import pytest
from rich.console import Console
from pydantic import BaseModel, ValidationError

import forge
from src.agent_runner import AgentRuntime
from src.eval_generator import MAX_TOTAL_EXCERPT_CHARS, EvalGenerator
from src.intake import IntakeInterviewer
from src.agent_generator import AgentGenerator
from src.llm_client import ResilientLLMClient
from src.schemas import AgentDefinition, CriticPatch, EvalCase, RequirementsDoc
from run_agent import _display_turn


class StructuredSample(BaseModel):
    value: str


def test_intake_passes_extracted_document_content_to_groundability_check(tmp_path):
    evidence = "Sick leave requires a medical certificate after two working days."
    (tmp_path / "policy.txt").write_text(
        "Attendance policy overview. " + ("Introductory text. " * 20) + evidence,
        encoding="utf-8",
    )
    captured_payload = {}

    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            assert role == "generator"
            if schema is RequirementsDoc:
                captured_payload.update(json.loads(messages[-1]["content"]))
                return RequirementsDoc(agent_name="Policy helper", purpose="Use policy")
            raise AssertionError(f"Unexpected schema: {schema.__name__}")

    IntakeInterviewer(FakeLLM()).run_intake(
        "Answer policy questions.",
        str(tmp_path),
        unattended=True,
    )

    excerpt = captured_payload["document_excerpts"][0]
    assert excerpt["filename"] == "policy.txt"
    assert excerpt["truncated"] is False
    assert evidence in excerpt["text"]
    assert evidence not in captured_payload["folder_inventory"][0]["snippet"]


def test_agent_generator_includes_policy_details_beyond_opening_snippet(tmp_path):
    evidence = (
        "Freight is waived only when the post-discount merchandise subtotal "
        "is at least USD 1,500."
    )
    (tmp_path / "supplier_terms.txt").write_text(
        "Supplier terms overview. " + ("Introductory detail. " * 45) + evidence,
        encoding="utf-8",
    )
    generated = AgentDefinition(
        name="Procurement helper",
        description="Answers from supplier documents",
        system_prompt="Use the supplier source.",
    )
    captured_payload = {}

    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            assert role == "generator"
            assert schema is AgentDefinition
            captured_payload.update(json.loads(messages[-1]["content"]))
            return generated

    AgentGenerator(FakeLLM()).generate(
        RequirementsDoc(agent_name="Procurement helper", purpose="Use terms"),
        str(tmp_path),
    )

    preview = captured_payload["document_snippets"][0]
    assert preview["truncated"] is False
    assert evidence in preview["snippet"]
    assert evidence not in captured_payload["folder_inventory"][0]["snippet"]


def test_agent_cli_replaces_unencodable_answer_characters_on_legacy_console():
    output = BytesIO()
    stream = TextIOWrapper(output, encoding="cp1252")
    console = Console(file=stream, force_terminal=False)

    _display_turn(
        console,
        {
            "answer": "The policy states 【24 days】.",
            "retrieved_sources": ["leave.pdf"],
            "tools_called": [],
        },
    )
    stream.flush()

    assert b"The policy states ?24 days?." in output.getvalue()


@pytest.mark.parametrize(
    "provider_message",
    ["Failed to generate JSON.", "Failed to validate JSON."],
)
def test_structured_client_retries_provider_json_mode_failure_without_json_mode(
    monkeypatch,
    provider_message,
):
    client = ResilientLLMClient()
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, request=request)
    provider_error = BadRequestError(
        f"Error code: 400 - {provider_message}",
        response=response,
        body={"error": provider_message},
    )
    calls = []

    def fake_completion(
        api_client,
        model,
        messages,
        temperature,
        fallback,
        response_format=None,
        max_tokens=None,
    ):
        calls.append(
            {
                "api_client": api_client,
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "fallback": fallback,
                "response_format": response_format,
                "max_tokens": max_tokens,
            }
        )
        if response_format is not None:
            raise provider_error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
        )

    monkeypatch.setattr(client, "_completion", fake_completion)
    content = client._structured_response(
        [{"role": "user", "content": "Return a small JSON object."}],
        role="generator",
        temperature=0.2,
    )

    assert content == '{"ok": true}'
    assert [call["response_format"] for call in calls] == [
        {"type": "json_object"},
        None,
    ]
    assert [call["max_tokens"] for call in calls] == [4096, 4096]
    assert all(call["fallback"] is False for call in calls)


@pytest.mark.parametrize(
    ("responses", "expected_value", "expected_calls"),
    [
        (['```json\n{"value": "initial"}\n```'], "initial", 1),
        (["not JSON", '```json\n{"value": "repaired"}\n```'], "repaired", 2),
    ],
)
def test_structured_client_accepts_complete_fenced_json(
    monkeypatch,
    responses,
    expected_value,
    expected_calls,
):
    client = ResilientLLMClient()
    call_count = 0

    def fake_structured_response(messages, role, temperature):
        nonlocal call_count
        assert messages
        assert role == "generator"
        assert temperature == 0.2
        call_count += 1
        return responses.pop(0)

    monkeypatch.setattr(client, "_structured_response", fake_structured_response)
    result = client.chat_structured(
        [{"role": "user", "content": "Return a value."}],
        schema=StructuredSample,
        role="generator",
    )

    assert result.value == expected_value
    assert call_count == expected_calls


def test_chat_structured_repairs_extra_forbidden_using_schema_and_error(monkeypatch):
    import src.llm_client as llm_client_module

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    client = ResilientLLMClient(provider="ollama")
    invalid_response = json.dumps(
        {
            "change_summary": "Append a rule",
            "change_reason": "Clarify the output.",
            "system_prompt_patch": {"append": ["Cite every policy fact."]},
        }
    )
    repaired_response = json.dumps(
        {
            "change_summary": "Append a rule",
            "change_reason": "Clarify the output.",
            "system_prompt_patch": {
                "append_instructions": ["Cite every policy fact."]
            },
        }
    )
    with pytest.raises(ValidationError) as expected_error:
        CriticPatch.model_validate_json(invalid_response)

    responses = [invalid_response, invalid_response, repaired_response]
    captured_messages = []

    def fake_structured_response(messages, role, temperature):
        assert role == "critic"
        assert temperature == 0.2
        captured_messages.append(messages)
        return responses.pop(0)

    monkeypatch.setattr(client, "_structured_response", fake_structured_response)
    patch = client.chat_structured(
        [{"role": "user", "content": "Create a targeted prompt patch."}],
        schema=CriticPatch,
        role="critic",
    )

    assert patch.system_prompt_patch is not None
    assert patch.system_prompt_patch.append_instructions == [
        "Cite every policy fact."
    ]
    assert len(captured_messages) == 3
    schema_json = json.dumps(
        CriticPatch.model_json_schema(),
        ensure_ascii=False,
        indent=2,
    )
    for messages in captured_messages[1:]:
        repair_prompt = messages[-1]["content"]
        assert str(expected_error.value) in repair_prompt
        assert schema_json in repair_prompt
        assert "Remove all forbidden extra keys" in repair_prompt
        assert "exact property names" in repair_prompt


def test_llm_clients_receive_explicit_finite_timeouts(monkeypatch):
    import src.llm_client as llm_client_module

    calls = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(llm_client_module, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "17.5")

    ResilientLLMClient()
    monkeypatch.delenv("REQUEST_TIMEOUT_SECONDS")
    ResilientLLMClient()

    assert len(calls) == 4
    assert [call["timeout"] for call in calls] == [
        17.5,
        17.5,
        90.0,
        90.0,
    ]
    assert all(math.isfinite(call["timeout"]) for call in calls)
    assert all(call["max_retries"] == 0 for call in calls)


def test_ollama_and_keyless_auto_route_directly_to_local_endpoint(monkeypatch):
    import src.llm_client as llm_client_module

    calls = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.options = kwargs
            calls.append(self)

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(llm_client_module, "OpenAI", FakeOpenAI)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("MIN_DELAY_SECONDS", raising=False)
    monkeypatch.delenv("FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL_GENERATOR", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL_AGENT", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL_CRITIC", raising=False)
    monkeypatch.setenv("FALLBACK_BASE_URL", "http://ollama.test:11434/v1")
    monkeypatch.setenv("OLLAMA_MODEL_JUDGE", "qwen3:8b")

    explicit = ResilientLLMClient(provider="ollama")
    automatic = ResilientLLMClient(provider="auto")

    assert explicit.provider == automatic.provider == "ollama"
    assert explicit.primary_base_url == "http://ollama.test:11434/v1"
    assert explicit.primary_client.options["base_url"] == explicit.primary_base_url
    assert explicit.primary_client.options["api_key"] == "ollama"
    assert explicit.fallback_model == "qwen3:4b-instruct"
    assert explicit.models == {
        "generator": "qwen3:4b-instruct",
        "agent": "qwen3:4b-instruct",
        "judge": "qwen3:8b",
        "critic": "qwen3:4b-instruct",
    }
    assert explicit.min_delay_seconds == 0.0
    assert automatic.primary_client.options["base_url"] == explicit.primary_base_url
    assert len(calls) == 4
    assert all(call.options["max_retries"] == 0 for call in calls)


def test_ollama_environment_provider_and_explicit_groq_requires_key(monkeypatch):
    import src.llm_client as llm_client_module

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.options = kwargs

    monkeypatch.setattr(llm_client_module, "OpenAI", FakeOpenAI)

    assert ResilientLLMClient().provider == "ollama"
    with pytest.raises(ValueError, match="requires GROQ_API_KEY"):
        ResilientLLMClient(provider="groq")


def test_gemini_provider_models_pacing_and_auto_preference(monkeypatch):
    import src.llm_client as llm_client_module

    calls = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.options = kwargs
            calls.append(self)

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(llm_client_module, "OpenAI", FakeOpenAI)
    for key in (
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_MODEL_GENERATOR",
        "GEMINI_MODEL_AGENT",
        "GEMINI_MODEL_JUDGE",
        "GEMINI_MODEL_CRITIC",
        "MIN_DELAY_SECONDS",
        "LLM_PROVIDER",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("FALLBACK_MODEL", "qwen3:4b-instruct")

    defaults = ResilientLLMClient(provider="gemini")
    assert defaults.provider == "gemini"
    assert defaults.primary_base_url == (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert defaults.primary_client.options["api_key"] == "gemini-test-key"
    assert defaults.models == {
        "generator": "gemini-3.5-flash-lite",
        "agent": "gemini-3.5-flash-lite",
        "judge": "gemini-3.1-flash-lite",
        "critic": "gemini-3.1-flash-lite",
    }
    assert defaults.min_delay_seconds == 4.2
    assert defaults.fallback_provider == "groq"
    assert defaults.fallback_client.options["api_key"] == "groq-test-key"

    monkeypatch.setenv("GEMINI_MODEL", "models/gemini-shared")
    monkeypatch.setenv("GEMINI_MODEL_GENERATOR", "models/gemini-generator")
    monkeypatch.setenv("GEMINI_MODEL_JUDGE", "models/gemini-judge")
    configured = ResilientLLMClient(provider="gemini")
    assert configured.models == {
        "generator": "gemini-generator",
        "agent": "gemini-shared",
        "judge": "gemini-judge",
        "critic": "gemini-3.1-flash-lite",
    }

    assert ResilientLLMClient(provider="auto").provider == "gemini"
    monkeypatch.delenv("GEMINI_API_KEY")
    assert ResilientLLMClient(provider="auto").provider == "groq"
    monkeypatch.delenv("GROQ_API_KEY")
    assert ResilientLLMClient(provider="auto").provider == "ollama"


def test_gemini_requires_key_and_auto_uses_environment_provider(monkeypatch):
    import src.llm_client as llm_client_module

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError, match="requires GEMINI_API_KEY"):
        ResilientLLMClient()


def test_run_agent_passes_explicit_provider_to_runtime(monkeypatch, tmp_path):
    import run_agent

    agent_path = tmp_path / "agent.json"
    agent_path.write_text(
        AgentDefinition(
            name="Local helper",
            description="Runs locally",
            system_prompt="Use the documents.",
        ).model_dump_json(),
        encoding="utf-8",
    )
    docs_path = tmp_path / "docs"
    docs_path.mkdir()

    class FakeClient:
        def __init__(self, provider):
            assert provider == "ollama"

    class FakeRuntime:
        def __init__(self, agent_def, docs_folder, llm_client):
            assert agent_def.name == "Local helper"
            assert docs_folder == str(docs_path)
            assert isinstance(llm_client, FakeClient)

        def run_turn(self, query):
            assert query == "hello"
            return {
                "answer": "Local answer.",
                "retrieved_sources": [],
                "retrieved_chunks": [],
                "tools_called": [],
                "latency_ms": 1.0,
            }

    monkeypatch.setattr(run_agent, "ResilientLLMClient", FakeClient)
    monkeypatch.setattr(run_agent, "AgentRuntime", FakeRuntime)

    assert (
        run_agent.main(
            [
                "--agent",
                str(agent_path),
                "--docs",
                str(docs_path),
                "--query",
                "hello",
                "--provider",
                "ollama",
            ]
        )
        == 0
    )


def test_forge_resume_reuses_intermediate_artifacts_and_writes_report(
    monkeypatch, tmp_path, capsys
):
    docs = tmp_path / "docs"
    docs.mkdir()
    out = tmp_path / "factory-output"
    out.mkdir()
    requirements = RequirementsDoc(
        agent_name="Resume assistant",
        purpose="Answer from existing artifacts",
        brief="Use the documents.",
    )
    agent = AgentDefinition(
        name="Resume assistant",
        description="A resumed test agent",
        system_prompt="Use the source.",
    )
    cases = [EvalCase(id="eval_01", question="Question?")]
    (out / "requirements.json").write_text(
        requirements.model_dump_json(), encoding="utf-8"
    )
    (out / "agent_definition_v0.json").write_text(
        agent.model_dump_json(), encoding="utf-8"
    )
    (out / "eval_set.json").write_text(
        json.dumps([case.model_dump(mode="json") for case in cases]),
        encoding="utf-8",
    )
    evaluation = {
        "results": [],
        "total": 1,
        "passed": 1,
        "pass_rate": 1.0,
        "category_scores": {
            "answerable": 1.0,
            "out_of_scope": 0.0,
            "edge_ambiguous": 0.0,
            "edge_multi_doc": 0.0,
        },
        "failure_breakdown": {
            "retrieval_miss": 0,
            "prompt_defect": 0,
            "hallucination": 0,
            "wrong_refusal": 0,
        },
    }
    optimization = {
        "baseline_agent": agent,
        "best_agent": agent,
        "baseline_eval": evaluation,
        "final_eval": evaluation,
        "iteration_scorecards": [
            {
                "iteration": 0,
                "passed": 1,
                "total": 1,
                "pass_rate": 1.0,
                "category_scores": evaluation["category_scores"],
                "failure_breakdown": evaluation["failure_breakdown"],
                "status": "baseline",
            }
        ],
        "iteration_logs": [],
        "stopped_reason": "perfect_score",
        "usage": {"total_calls": 0, "total_tokens": 0},
    }

    class FakeClient:
        def __init__(self, provider=None):
            assert provider == "ollama"

    class ShouldNotRun:
        def __init__(self):
            pytest.fail("A completed prerequisite stage should be reused")

    class FakeOptimizer:
        def __init__(self, llm_client):
            assert isinstance(llm_client, FakeClient)

        def optimize(
            self,
            agent_def,
            requirements_arg,
            eval_cases,
            docs_folder,
            max_iterations,
            token_budget,
            on_checkpoint,
        ):
            assert agent_def == agent
            assert requirements_arg == requirements
            assert eval_cases == cases
            assert docs_folder == str(docs)
            assert max_iterations == 1
            assert token_budget is None
            on_checkpoint(optimization)
            return optimization

    monkeypatch.setattr(forge, "ResilientLLMClient", FakeClient)
    monkeypatch.setattr(forge, "IntakeInterviewer", ShouldNotRun)
    monkeypatch.setattr(forge, "AgentGenerator", ShouldNotRun)
    monkeypatch.setattr(forge, "EvalGenerator", ShouldNotRun)
    monkeypatch.setattr(forge, "CriticOptimizer", FakeOptimizer)

    exit_code = forge.main(
        [
            "--brief",
            "ignored on resume",
            "--docs",
            str(docs),
            "--out",
            str(out),
            "--unattended",
            "--resume",
            "--provider",
            "ollama",
            "--max-iterations",
            "1",
        ]
    )

    assert exit_code == 0
    for filename in (
        "agent_definition.json",
        "iteration_logs.json",
        "scorecard.json",
        "report.md",
    ):
        assert (out / filename).is_file()
    assert json.loads((out / "scorecard.json").read_text(encoding="utf-8"))["final"][
        "pass_rate"
    ] == 1.0
    status = capsys.readouterr().err
    assert "[resume] Loaded existing requirements.json" in status
    assert "[resume] Loaded existing agent_definition_v0.json" in status
    assert "[resume] Loaded existing eval_set.json" in status


def test_agent_tool_argument_error_is_returned_for_model_correction(
    monkeypatch, tmp_path
):
    class FakeEmbedding:
        def embed(self, texts):
            for _ in texts:
                yield np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(
        "src.retriever._get_embedding_model",
        lambda _: FakeEmbedding(),
    )
    (tmp_path / "parts.csv").write_text(
        "part_id,unit_price\nP-1,12.50\n",
        encoding="utf-8",
    )

    def csv_call(call_id, arguments):
        return SimpleNamespace(
            id=call_id,
            type="function",
            function=SimpleNamespace(
                name="csv_lookup",
                arguments=json.dumps(arguments),
            ),
        )

    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[
                csv_call(
                    "call-invalid",
                    {"filename": "..\\parts.csv", "filters": {"part_id": "P-1"}},
                )
            ],
        ),
        SimpleNamespace(
            content=None,
            tool_calls=[
                csv_call(
                    "call-corrected",
                    {"filename": "parts.csv", "filters": {"part_id": "P-1"}},
                )
            ],
        ),
        SimpleNamespace(content="P-1 is USD 12.50.", tool_calls=None),
    ]

    class FakeLLM:
        def __init__(self):
            self.messages = []

        def chat_with_tools(self, messages, **kwargs):
            assert kwargs["role"] == "agent"
            self.messages.append(list(messages))
            return responses.pop(0)

    llm_client = FakeLLM()
    definition = AgentDefinition(
        name="Parts helper",
        description="Looks up catalogue rows",
        system_prompt="Use the catalogue.",
        tools=["csv_lookup"],
    )
    result = AgentRuntime(definition, str(tmp_path), llm_client).run_turn(
        "Find P-1."
    )

    assert result["answer"] == "P-1 is USD 12.50."
    assert result["tools_called"] == ["csv_lookup", "csv_lookup"]
    first_tool_result = llm_client.messages[1][-1]["content"]
    assert "CSV filename must identify a CSV inside the document folder" in (
        first_tool_result
    )
    assert json.loads(llm_client.messages[2][-1]["content"]) == [
        {"part_id": "P-1", "unit_price": "12.50"}
    ]


def test_agent_replays_extra_content_only_when_present(tmp_path):
    class FakeLLM:
        def __init__(self, tool_message):
            self.responses = [
                tool_message,
                SimpleNamespace(content="Done.", tool_calls=None),
            ]
            self.messages = []

        def chat_with_tools(self, messages, **kwargs):
            assert kwargs["role"] == "agent"
            self.messages.append(list(messages))
            return self.responses.pop(0)

    def tool_message(extra_content=None):
        tool_call_values = {
            "id": "call-1",
            "type": "function",
            "function": SimpleNamespace(
                name="calculator",
                arguments=json.dumps({"expression": "2 + 3"}),
            ),
        }
        message_values = {
            "content": None,
            "tool_calls": [SimpleNamespace(**tool_call_values)],
        }
        if extra_content is not None:
            tool_call_values["extra_content"] = extra_content
            message_values["extra_content"] = extra_content
            message_values["tool_calls"] = [
                SimpleNamespace(**tool_call_values)
            ]
        return SimpleNamespace(**message_values)

    definition = AgentDefinition(
        name="Calculator",
        description="Performs arithmetic",
        system_prompt="Use the calculator.",
        tools=["calculator"],
    )
    signature = {"google": {"thought_signature": "sig_123"}}
    signed_llm = FakeLLM(tool_message(signature))
    AgentRuntime(definition, str(tmp_path), signed_llm).run_turn("2 + 3?")

    replayed_assistant = signed_llm.messages[1][2]
    assert replayed_assistant["extra_content"] == signature
    assert replayed_assistant["tool_calls"][0]["extra_content"] == signature
    assert replayed_assistant["tool_calls"][0]["extra_content"] is signature

    standard_llm = FakeLLM(tool_message())
    AgentRuntime(definition, str(tmp_path), standard_llm).run_turn("2 + 3?")

    standard_assistant = standard_llm.messages[1][2]
    assert "extra_content" not in standard_assistant
    assert "extra_content" not in standard_assistant["tool_calls"][0]


def test_rate_limit_uses_token_reset_before_request_reset(monkeypatch):
    client = ResilientLLMClient()
    client.min_delay_seconds = 0
    client.max_retries = 1
    client.max_retry_sleep_seconds = 25
    monkeypatch.setattr(client, "_pace", lambda: None)

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )
    rate_limit_error = RateLimitError(
        "Rate limit exceeded",
        response=httpx.Response(
            429,
            request=request,
            headers={
                "x-ratelimit-reset-requests": "50m24s",
                "x-ratelimit-reset-tokens": "2s",
            },
        ),
        body={"error": "Rate limit exceeded"},
    )
    completion = SimpleNamespace(choices=[], usage=None)
    create = Mock(side_effect=[rate_limit_error, completion])
    client.primary_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    sleeps = []
    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)

    client._completion(
        client.primary_client,
        "test-model",
        [{"role": "user", "content": "test"}],
        0.2,
        fallback=False,
    )

    assert client._retry_after_seconds(rate_limit_error) == 2.0
    assert sleeps == [2.0]
    assert create.call_count == 2


def test_long_retry_after_fails_over_without_sleeping_past_cap(monkeypatch, capsys):
    client = ResilientLLMClient()
    client.min_delay_seconds = 0
    client.max_retries = 5
    client.max_retry_sleep_seconds = 25
    client.request_timeout = 60
    monkeypatch.setattr(client, "_pace", lambda: None)

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )
    rate_limit_error = RateLimitError(
        "Rate limit exceeded",
        response=httpx.Response(
            429,
            request=request,
            headers={"retry-after": "3600"},
        ),
        body={"error": "Rate limit exceeded"},
    )
    success = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Done."))],
        usage=None,
    )
    primary_create = Mock(side_effect=rate_limit_error)
    fallback_create = Mock(return_value=success)

    class FakeClient:
        def __init__(self, create):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
            self.options = []

        def with_options(self, **kwargs):
            self.options.append(kwargs)
            return self

    primary = FakeClient(primary_create)
    fallback = FakeClient(fallback_create)
    client.primary_client = primary
    client.fallback_client = fallback
    sleeps = []
    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)

    client.primary_base_url = "https://api.groq.com/openai/v1"
    client.models["agent"] = "qwen3:4b-instruct"
    assert client.chat([{"role": "user", "content": "hello"}]) == "Done."

    assert primary_create.call_count == 1
    assert fallback_create.call_count == 1
    assert sleeps == []
    timeout = fallback.options[0]["timeout"]
    assert isinstance(timeout, Timeout)
    assert timeout.connect == 5.0
    assert timeout.read == client.request_timeout
    assert fallback.options[0]["max_retries"] == 0
    assert "reasoning_effort" not in fallback_create.call_args.kwargs
    assert "failing over" in capsys.readouterr().err


def test_gemini_retries_503_with_backoff_then_fails_over_to_groq(
    monkeypatch, capsys
):
    import src.llm_client as llm_client_module

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("MODEL_AGENT", "groq-agent-test")
    client = ResilientLLMClient(provider="gemini")
    client.min_delay_seconds = 0
    client.max_retries = 2
    client.request_timeout = 37
    monkeypatch.setattr(client, "_pace", lambda: None)

    request = httpx.Request(
        "POST",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    )
    overloaded = InternalServerError(
        "Error code: 503 - Service overloaded",
        response=httpx.Response(503, request=request),
        body={"error": "Service overloaded"},
    )
    primary_create = Mock(side_effect=[overloaded, overloaded, overloaded])
    fallback_create = Mock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="Fallback answer"))
            ],
            usage=None,
        )
    )

    class FakeClient:
        def __init__(self, create):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
            self.options = []

        def with_options(self, **kwargs):
            self.options.append(kwargs)
            return self

    client.primary_client = FakeClient(primary_create)
    client.fallback_client = FakeClient(fallback_create)
    sleeps = []
    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)

    assert client.chat([{"role": "user", "content": "Answer"}]) == "Fallback answer"

    assert primary_create.call_count == 3
    assert fallback_create.call_count == 1
    assert sleeps == [1.0, 2.0]
    assert all(
        call.kwargs["reasoning_effort"] == "low"
        for call in primary_create.call_args_list
    )
    assert fallback_create.call_args.kwargs["model"] == "groq-agent-test"
    assert "reasoning_effort" not in fallback_create.call_args.kwargs
    timeout = client.fallback_client.options[0]["timeout"]
    assert timeout.connect == 5.0
    assert timeout.read == 37
    status = capsys.readouterr().err
    assert "[llm] HTTP 503 retry 1/2 in 1s" in status
    assert "[llm] HTTP 503 retry 2/2 in 2s" in status
    assert "HTTP 503 transient failure; failing over" in status


def test_gemini_retries_transient_503_until_primary_recovers(monkeypatch):
    import src.llm_client as llm_client_module

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = ResilientLLMClient(provider="gemini")
    client.min_delay_seconds = 0
    client.max_retries = 2
    monkeypatch.setattr(client, "_pace", lambda: None)
    request = httpx.Request(
        "POST",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    )
    overloaded = InternalServerError(
        "Error code: 503 - Service overloaded",
        response=httpx.Response(503, request=request),
        body={"error": "Service overloaded"},
    )
    success = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered"))],
        usage=None,
    )
    create = Mock(side_effect=[overloaded, success])
    client.primary_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    sleeps = []
    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)

    assert client.chat([{"role": "user", "content": "Answer"}]) == "Recovered"
    assert create.call_count == 2
    assert sleeps == [1.0]


@pytest.mark.parametrize("error_type", [APITimeoutError, APIConnectionError])
def test_transport_errors_retry_twice_then_fail_over(
    monkeypatch, capsys, error_type
):
    import src.llm_client as llm_client_module

    monkeypatch.setattr(llm_client_module, "load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("FALLBACK_MODEL", raising=False)
    client = ResilientLLMClient(provider="gemini")
    client.min_delay_seconds = 0
    client.max_retries = 0
    client.request_timeout = 90
    monkeypatch.setattr(client, "_pace", lambda: None)

    request = httpx.Request(
        "POST",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    )
    if error_type is APITimeoutError:
        transport_error = APITimeoutError(request=request)
    else:
        transport_error = APIConnectionError(
            message="Connection failed",
            request=request,
        )
    primary_create = Mock(side_effect=[transport_error] * 3)
    fallback_create = Mock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="Local answer"))
            ],
            usage=None,
        )
    )

    class FakeClient:
        def __init__(self, create):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
            self.options = []

        def with_options(self, **kwargs):
            self.options.append(kwargs)
            return self

    client.primary_client = FakeClient(primary_create)
    client.fallback_client = FakeClient(fallback_create)
    sleeps = []
    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)

    assert client.chat([{"role": "user", "content": "Answer"}]) == "Local answer"

    assert primary_create.call_count == 3
    assert fallback_create.call_count == 1
    assert sleeps == [1.0, 2.0]
    assert fallback_create.call_args.kwargs["model"] == "qwen3:4b-instruct"
    timeout = client.fallback_client.options[0]["timeout"]
    assert timeout.connect == 5.0
    assert timeout.read == 90.0
    log = capsys.readouterr().err
    assert f"[llm] {error_type.__name__} retry 1/2 in 1s" in log
    assert f"[llm] {error_type.__name__} retry 2/2 in 2s" in log
    assert f"{error_type.__name__}; failing over" in log


def test_structured_response_uses_reasoning_effort_and_retries_without_it(monkeypatch):
    client = ResilientLLMClient()
    client.primary_base_url = "https://api.groq.com/openai/v1"
    client.models["generator"] = "openai/gpt-oss-20b"
    client.min_delay_seconds = 0
    client.max_retries = 0
    monkeypatch.setattr(client, "_pace", lambda: None)

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )
    unsupported_reasoning = BadRequestError(
        "Error code: 400 - Unsupported parameter: reasoning_effort",
        response=httpx.Response(400, request=request),
        body={"error": "Unsupported parameter: reasoning_effort"},
    )
    success = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content='{"value":"ok"}'))
        ],
        usage=None,
    )
    create = Mock(side_effect=[unsupported_reasoning, success])
    client.primary_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    assert (
        client._structured_response(
            [{"role": "user", "content": "Return JSON."}],
            role="generator",
            temperature=0.2,
        )
        == '{"value":"ok"}'
    )

    first_call, second_call = [call.kwargs for call in create.call_args_list]
    assert first_call["max_tokens"] == 4096
    assert first_call["reasoning_effort"] == "low"
    assert second_call["max_tokens"] == 4096
    assert "reasoning_effort" not in second_call


def test_eval_excerpts_are_bounded_and_keep_each_filename():
    documents = [
        {
            "source": f"document-{index}.txt",
            "file_type": "txt",
            "content": (f"start-{index} " + ("body " * 1200) + f" end-{index}"),
        }
        for index in range(3)
    ]

    excerpts = EvalGenerator._excerpts(documents)

    assert [excerpt["filename"] for excerpt in excerpts] == [
        "document-0.txt",
        "document-1.txt",
        "document-2.txt",
    ]
    assert sum(len(excerpt["text"]) for excerpt in excerpts) <= MAX_TOTAL_EXCERPT_CHARS
    assert all(
        f"start-{index}" in excerpt["text"] and f"end-{index}" in excerpt["text"]
        for index, excerpt in enumerate(excerpts)
    )


def test_agent_generator_adds_tools_required_by_supported_capabilities(tmp_path):
    (tmp_path / "parts.csv").write_text(
        "part_id,unit_price\nP-1,12.50\n",
        encoding="utf-8",
    )
    requirements = RequirementsDoc(
        agent_name="Parts assistant",
        purpose="Help buyers order documented parts.",
        brief=(
            "Look up parts in the CSV and calculate order totals using "
            "supplier discounts. Refuse live weather requests."
        ),
        scope="Search catalogue rows and calculate order totals.",
        requirements=[
            "Look up part numbers from the catalogue.",
            "Calculate order totals using bulk discounts.",
        ],
        must_refuse_topics=["live weather requests"],
    )
    generated = AgentDefinition(
        name="Parts assistant",
        description="Answers procurement questions.",
        system_prompt="Use the provided source documents.",
        tools=["open_meteo"],
    )

    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            assert role == "generator"
            assert schema is AgentDefinition
            assert "Minimal Tool Selection" in messages[0]["content"]
            return generated

    agent = AgentGenerator(FakeLLM()).generate(requirements, str(tmp_path))

    assert agent.tools == ["csv_lookup", "calculator"]
