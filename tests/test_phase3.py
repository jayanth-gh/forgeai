import json
from types import SimpleNamespace

import pytest

from src.agent_generator import AgentGenerator
from src.agent_runner import AgentRuntime
from src.intake import GroundabilityError, IntakeInterviewer
from src.schemas import (
    AgentDefinition,
    GroundabilityGap,
    OutputContract,
    RequirementsDoc,
)


def make_requirements(**updates):
    values = {
        "agent_name": "Reference assistant",
        "purpose": "Answer from supplied documents",
        "brief": "Answer questions from the source files.",
        "scope": "Source files only",
        "audience": "General users",
        "tone": "Clear",
        "is_groundable": True,
    }
    values.update(updates)
    return RequirementsDoc(**values)


def test_intake_caps_questions_and_collects_interactive_answers(tmp_path):
    (tmp_path / "guide.txt").write_text("A short guide.", encoding="utf-8")
    generated_requirements = make_requirements()
    questions = [f"Question {index}?" for index in range(8)]

    class FakeLLM:
        def __init__(self):
            self.schemas = []

        def chat_structured(self, messages, schema, role):
            assert role == "generator"
            assert messages[0]["role"] == "system"
            self.schemas.append(schema)
            if schema.__name__ == "ClarifyingQuestions":
                return SimpleNamespace(questions=questions)
            return generated_requirements

    client = FakeLLM()
    answers = iter(["answer 1", "", "answer 3", "answer 4", "answer 5"])
    displayed = []
    interviewer = IntakeInterviewer(client)
    result = interviewer.run_intake(
        "Create a source-grounded guide.",
        str(tmp_path),
        input_fn=lambda _: next(answers),
        output_fn=displayed.append,
    )

    assert len(displayed) == 5
    assert len(result.clarifying_qa) == 4
    assert result.clarifying_qa[0] == {
        "question": "Question 0?",
        "answer": "answer 1",
    }
    assert result.brief == "Create a source-grounded guide."
    assert len(client.schemas) == 2


def test_intake_unattended_skips_questions_and_guards_blocking_gap(tmp_path):
    (tmp_path / "guide.txt").write_text("A short guide.", encoding="utf-8")
    requirements = make_requirements(
        is_groundable=True,
        groundability_gaps=[
            GroundabilityGap(
                description="Provide legal advice",
                severity="blocking",
                evidence=["No legal material in the folder"],
                suggested_resolution="Add reviewed legal sources",
            )
        ],
    )

    class FakeLLM:
        def __init__(self):
            self.schemas = []

        def chat_structured(self, messages, schema, role):
            assert role == "generator"
            assert messages[0]["role"] == "system"
            self.schemas.append(schema.__name__)
            return requirements

    client = FakeLLM()
    result = IntakeInterviewer(client).run_intake(
        "Answer questions and provide legal advice.",
        str(tmp_path),
        unattended=True,
    )

    assert client.schemas == ["RequirementsDoc"]
    assert result.clarifying_qa == []
    assert result.is_groundable is False
    assert "Provide legal advice" in result.must_refuse_topics
    assert result.brief == "Answer questions and provide legal advice."


def test_intake_question_generator_limits_structured_response():
    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            assert role == "generator"
            assert messages[0]["role"] == "system"
            assert schema.__name__ == "ClarifyingQuestions"
            return SimpleNamespace(questions=[f"Q{index}" for index in range(7)])

    questions = IntakeInterviewer(FakeLLM()).generate_clarifying_questions(
        "A brief", "[]"
    )

    assert questions == ["Q0", "Q1", "Q2", "Q3", "Q4"]


def test_intake_question_generator_accepts_no_questions():
    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            assert messages[0]["role"] == "system"
            assert role == "generator"
            assert schema.__name__ == "ClarifyingQuestions"
            return SimpleNamespace(questions=[])

    assert IntakeInterviewer(FakeLLM()).generate_clarifying_questions(
        "A complete brief", "[]"
    ) == []


def test_intake_accepts_empty_clarifying_questions_without_prompting(tmp_path):
    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            assert messages[0]["role"] == "system"
            assert role == "generator"
            assert schema.__name__ == "RequirementsDoc"
            return make_requirements()

    requirements = IntakeInterviewer(FakeLLM()).run_intake(
        "A complete brief",
        str(tmp_path),
        prefetched_questions=[],
        input_fn=lambda _: pytest.fail("No questions should request input"),
    )

    assert requirements.clarifying_qa == []


def test_agent_generator_rejects_ungroundable_requirements(tmp_path):
    requirements = make_requirements(
        is_groundable=False,
        groundability_gaps=[
            GroundabilityGap(
                description="Unsupported capability",
                severity="blocking",
                suggested_resolution="Add evidence",
            )
        ],
    )

    class FakeLLM:
        def chat_structured(self, *args, **kwargs):
            pytest.fail(
                f"The LLM must not be called for blocked requirements: {args}, {kwargs}"
            )

    with pytest.raises(GroundabilityError) as error:
        AgentGenerator(FakeLLM()).generate(requirements, str(tmp_path))
    assert error.value.requirements is requirements


def test_agent_generator_partial_removes_csv_deduplicates_and_loads_in_runtime(
    tmp_path,
):
    requirements = make_requirements(
        is_groundable=False,
        groundability_gaps=[
            GroundabilityGap(
                description="Provide legal advice",
                severity="blocking",
                suggested_resolution="Add legal sources",
            )
        ],
    )
    generated = AgentDefinition(
        name="Grounded helper",
        description="Answers from guide text",
        system_prompt="Answer questions.",
        tools=["csv_lookup", "calculator", "calculator"],
        output_contract=OutputContract(refusal_phrase="   "),
    )

    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            assert schema is AgentDefinition
            assert role == "generator"
            assert "Minimal Tool Selection" in messages[0]["content"]
            return generated

    agent = AgentGenerator(FakeLLM()).generate(
        requirements,
        str(tmp_path),
        allow_partial=True,
    )

    assert agent.tools == ["calculator"]
    assert agent.output_contract.refusal_phrase
    assert "unsupported or out-of-scope" in agent.system_prompt
    assert "Provide legal advice" in agent.system_prompt
    runtime = AgentRuntime(agent, str(tmp_path), llm_client=SimpleNamespace())
    assert runtime.agent_def is agent
    assert [tool["function"]["name"] for tool in runtime.tool_schemas] == ["calculator"]


def test_agent_runtime_synthesizes_after_tool_limit_and_refuses_if_empty(tmp_path):
    call = SimpleNamespace(
        id="calc-call",
        type="function",
        function=SimpleNamespace(
            name="calculator",
            arguments=json.dumps({"expression": "1 + 1"}),
        ),
    )

    class FakeLLM:
        def __init__(self, synthesis_content):
            self.calls = []
            self.synthesis_content = synthesis_content

        def chat_with_tools(self, _messages, **kwargs):
            assert _messages
            self.calls.append(kwargs)
            if len(self.calls) <= 4:
                return SimpleNamespace(content=None, tool_calls=[call])
            return SimpleNamespace(content=self.synthesis_content, tool_calls=None)

    agent = AgentDefinition(
        name="Calculator",
        description="Calculates",
        system_prompt="Calculate.",
        tools=["calculator"],
        output_contract=OutputContract(refusal_phrase="Exact refusal."),
    )
    llm_client = FakeLLM("Synthesized answer.")
    result = AgentRuntime(agent, str(tmp_path), llm_client).run_turn("Calculate 1+1")
    assert result["answer"] == "Synthesized answer."
    assert len(llm_client.calls) == 5
    assert llm_client.calls[-1]["tools"] == []

    empty_client = FakeLLM("")
    empty_result = AgentRuntime(agent, str(tmp_path), empty_client).run_turn(
        "Calculate 1+1"
    )
    assert empty_result["answer"] == "Exact refusal."
