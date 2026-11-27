from unittest.mock import Mock, patch

import pytest

from src.doc_loader import load_documents, summarize_folder_inventory
from src.llm_client import ResilientLLMClient
from src.schemas import (
    AgentDefinition,
    EvalCase,
    EvalResult,
    GroundabilityGap,
    IterationLog,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
)
from src.tools import execute_tool, get_tools


def test_schemas_round_trip_and_restrict_tools():
    gap = GroundabilityGap(
        description="The source does not cover this detail",
        suggested_resolution="Ask the user",
    )
    assert GroundabilityGap.model_validate_json(gap.model_dump_json()) == gap
    requirements = RequirementsDoc(
        agent_name="Helper",
        purpose="Answer questions",
        groundability_gaps=[gap],
    )
    assert RequirementsDoc.model_validate_json(requirements.model_dump_json()) == requirements
    retrieval = RetrievalConfig(strategy="hybrid", top_k=3)
    assert RetrievalConfig.model_validate_json(retrieval.model_dump_json()) == retrieval
    contract = OutputContract(format="json", required_fields=["answer"])
    assert OutputContract.model_validate_json(contract.model_dump_json()) == contract

    definition = AgentDefinition(
        name="Weather helper",
        description="Answers weather questions",
        system_prompt="Use the weather tool when needed.",
        tools=["open_meteo", "current_date"],
    )
    restored = AgentDefinition.model_validate_json(definition.model_dump_json())
    assert restored == definition

    case = EvalCase(id="eval-1", input="hello", expected_output={"answer": "hi"})
    assert EvalCase.model_validate_json(case.model_dump_json()) == case
    result = EvalResult(
        eval_id="eval-1", passed=True, score=1, actual_output="hi"
    )
    assert EvalResult.model_validate_json(result.model_dump_json()) == result
    log = IterationLog(
        iteration=0,
        agent_version="v1",
        eval_score=0.8,
        critique="Improve clarity",
        timestamp="2025-01-01T00:00:00Z",
    )
    assert IterationLog.model_validate_json(log.model_dump_json()) == log
    with pytest.raises(ValueError):
        AgentDefinition(
            name="Bad",
            description="",
            system_prompt="",
            tools=["shell"],  # type: ignore[list-item]
        )


def test_document_loader_and_inventory(tmp_path):
    (tmp_path / "notes.txt").write_text("Reference notes", encoding="utf-8")
    (tmp_path / "records.csv").write_text("name,score\nAda,10\nLin,9\n", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")

    documents = load_documents(tmp_path)
    assert [document["source"] for document in documents] == ["notes.txt", "records.csv"]
    csv_document = next(document for document in documents if document["file_type"] == "csv")
    assert csv_document["metadata"] == {"columns": ["name", "score"], "row_count": 2}

    inventory = summarize_folder_inventory(tmp_path)
    csv_entry = next(item for item in inventory if item["filename"] == "records.csv")
    assert csv_entry["headers"] == ["name", "score"]
    assert csv_entry["size_bytes"] > 0


def test_calculator_and_current_date_tools():
    assert execute_tool("calculator", {"expression": "(2 + 3) * 4"})["result"] == 20
    with pytest.raises(ValueError):
        execute_tool("calculator", {"expression": "__import__('os').getcwd()"})
    current = execute_tool("current_date", {})
    assert "T" in current["utc"]
    assert "local" in current


def test_csv_lookup_tool(tmp_path):
    (tmp_path / "people.csv").write_text(
        "name,city\nAda,London\nGrace,New York\n", encoding="utf-8"
    )
    matches = execute_tool(
        "csv_lookup",
        {"filename": "people.csv", "filters": {"city": "London"}},
        document_folder=tmp_path,
    )
    assert matches == [{"name": "Ada", "city": "London"}]
    with pytest.raises(ValueError):
        execute_tool(
            "csv_lookup",
            {"filename": "..\\outside.csv"},
            document_folder=tmp_path,
        )


@patch("src.tools.requests.get")
def test_open_meteo_tool(mock_get):
    response = Mock()
    response.json.return_value = {"current": {"temperature_2m": 14}, "timezone": "UTC"}
    response.raise_for_status.return_value = None
    mock_get.return_value = response

    result = execute_tool("open_meteo", {"latitude": 51.5, "longitude": -0.1})
    assert result["current"]["temperature_2m"] == 14
    assert mock_get.call_args.args[0].endswith("/forecast")


def test_tool_registry_returns_only_requested_tools():
    tools = get_tools(["calculator", "current_date"])
    assert [tool["function"]["name"] for tool in tools] == ["calculator", "current_date"]
    with pytest.raises(ValueError):
        get_tools(["unknown"])


def test_llm_client_initializes_without_network_call():
    client = ResilientLLMClient()
    assert client.models["agent"]
    assert client.fallback_model
    assert client.counters == {
        "calls": 0,
        "fallback_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tokens": 0,
    }
