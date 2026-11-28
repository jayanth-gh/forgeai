import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import forge
from src.agent_runner import AgentRuntime
from src.optimizer import CriticOptimizer
from src.reporter import ReportGenerator
from src.schemas import (
    AgentDefinition,
    CriticPatch,
    EvalCase,
    EvalResult,
    GroundabilityGap,
    IterationLog,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
    SystemPromptPatch,
    ToolsPatch,
)


def _requirements(groundable=True, gaps=None):
    return RequirementsDoc(
        agent_name="Reference assistant",
        purpose="Answer from source documents",
        brief="Answer questions from the source documents.",
        is_groundable=groundable,
        groundability_gaps=gaps or [],
    )


def _evaluation(pass_rate, hallucinations=0, failed=True):
    result = EvalResult(
        eval_id="case-1",
        passed=not failed,
        score=0.0 if failed else 1.0,
        actual_output="The policy says 10 days.",
        feedback="A targeted diagnosis.",
        failure_category="prompt_defect" if failed else None,
        grounded=True,
        correct=not failed,
        refusal_correct=True,
        question="How long is the policy?",
        category="answerable",
        retrieved_sources=["policy.txt"],
    )
    return {
        "results": [result] if failed else [],
        "total": 1,
        "passed": 0 if failed else 1,
        "pass_rate": pass_rate,
        "category_scores": {
            "answerable": pass_rate,
            "out_of_scope": 0.0,
            "edge_ambiguous": 0.0,
            "edge_multi_doc": 0.0,
        },
        "failure_breakdown": {
            "retrieval_miss": 0,
            "prompt_defect": 1 if failed else 0,
            "hallucination": hallucinations,
            "wrong_refusal": 0,
        },
    }


def _agent():
    return AgentDefinition(
        name="Policy assistant",
        description="Answers questions about the policy",
        system_prompt="Answer based only on docs.",
        tools=["current_date"],
        retrieval=RetrievalConfig(top_k=5, chunk_size=800, chunk_overlap=100),
        output_contract=OutputContract(
            format="markdown",
            required_fields=["answer"],
            require_citations=True,
            refusal_phrase="Exact refusal",
        ),
    )


def test_optimizer_applies_clamped_targeted_patch_logs_diffs_and_caps_iterations(
    monkeypatch, tmp_path
):
    patches = [
        CriticPatch(
            change_summary="Improve retrieval and grounding",
            change_reason="The evaluator found incomplete policy answers.",
            targeted_failure_ids=["case-1"],
            retrieval_patch={
                "top_k": 99,
                "min_similarity": -0.3,
                "chunk_size": 100,
                "chunk_overlap": 1000,
            },
            system_prompt_patch=SystemPromptPatch(
                append_instructions=["Cite each policy fact."],
            ),
            output_contract_patch={"max_words": 45},
            tools_patch=ToolsPatch(add=["calculator", "csv_lookup"]),
        ),
        CriticPatch(
            change_summary="Clarify synthesis",
            change_reason="A second targeted refinement.",
            targeted_failure_ids=["case-1"],
            system_prompt_patch=SystemPromptPatch(
                append_instructions=["Synthesize related policy sections."]
            ),
        ),
        CriticPatch(
            change_summary="Clarify citations",
            change_reason="A final targeted refinement.",
            targeted_failure_ids=["case-1"],
            system_prompt_patch=SystemPromptPatch(
                append_instructions=["Keep citations adjacent to claims."]
            ),
        ),
    ]

    class FakeLLM:
        def __init__(self):
            self.call_count = 0
            self.total_tokens = 0

        def chat_structured(self, messages, schema, role):
            assert role == "critic"
            assert schema.__name__ == "CriticPatch"
            assert messages[0]["role"] == "system"
            user_payload = json.loads(messages[-1]["content"])
            assert user_payload["failing_eval_results"][0]["question"]
            self.call_count += 1
            self.total_tokens += 10
            return patches.pop(0)

    class FakeRuntime:
        def __init__(self, agent_def, docs_folder, llm_client=None):
            self.agent_def = agent_def
            self.docs_folder = docs_folder
            self.llm_client = llm_client

    class FakeJudge:
        def __init__(self):
            self.evaluations = iter(
                [
                    _evaluation(0.50),
                    _evaluation(0.60),
                    _evaluation(0.70),
                    _evaluation(0.80),
                ]
            )

        def evaluate_suite(self, eval_cases, runtime):
            assert eval_cases
            assert runtime.agent_def
            return next(self.evaluations)

    monkeypatch.setattr("src.optimizer.AgentRuntime", FakeRuntime)
    (tmp_path / "policy.txt").write_text("Ten day policy.", encoding="utf-8")
    client = FakeLLM()
    optimizer = CriticOptimizer(client, FakeJudge())
    base = _agent()
    cases = [EvalCase(id="case-1", question="How long is the policy?")]
    checkpoints = []

    result = optimizer.optimize(
        base,
        _requirements(),
        cases,
        str(tmp_path),
        max_iterations=9,
        on_checkpoint=checkpoints.append,
    )

    assert len(checkpoints) == 4
    assert [len(checkpoint["iteration_logs"]) for checkpoint in checkpoints] == [
        0,
        1,
        2,
        3,
    ]
    assert [checkpoint["final_eval"]["pass_rate"] for checkpoint in checkpoints] == [
        0.5,
        0.6,
        0.7,
        0.8,
    ]
    assert client.call_count == 3
    assert len(result["iteration_logs"]) == 3
    assert result["best_agent"].retrieval.top_k == 12
    assert result["best_agent"].retrieval.min_similarity == 0.0
    assert result["best_agent"].retrieval.chunk_size == 150
    assert result["best_agent"].retrieval.chunk_overlap == 149
    assert result["best_agent"].tools == ["current_date", "calculator"]
    assert result["best_agent"].name == base.name
    assert result["best_agent"].description == base.description
    assert result["best_agent"].output_contract.format == "markdown"
    assert result["best_agent"].output_contract.required_fields == ["answer"]
    assert result["best_agent"].output_contract.max_words == 45
    first_log: IterationLog = result["iteration_logs"][0]
    assert first_log.accepted is True
    assert first_log.targeted_failures == ["case-1"]
    assert first_log.score_before == 0.5
    assert first_log.score_after == 0.6
    assert first_log.diff["retrieval.top_k"] == {"before": 5, "after": 12}
    assert first_log.diff["retrieval.min_similarity"] == {
        "before": None,
        "after": 0.0,
    }
    assert first_log.diff["tools"] == {
        "before": ["current_date"],
        "after": ["current_date", "calculator"],
    }
    assert result["stopped_reason"] == "max_iterations_reached"
    assert len(result["iteration_scorecards"]) == 4
    assert result["usage"] == {"total_calls": 3, "total_tokens": 30}


def test_optimizer_reverts_regression_and_accepts_equal_score_with_fewer_hallucinations(
    monkeypatch, tmp_path
):
    patches = [
        CriticPatch(
            change_summary="Try a shorter prompt",
            change_reason="Test regression protection.",
            system_prompt_patch=SystemPromptPatch(
                append_instructions=["Extra text."]
            ),
        ),
        CriticPatch(
            change_summary="Tighten grounding",
            change_reason="Reduce unsupported claims.",
            system_prompt_patch=SystemPromptPatch(
                append_instructions=["Never use unsupported facts."]
            ),
        ),
    ]

    class FakeLLM:
        call_count = 0
        total_tokens = 0

        def chat_structured(self, messages, schema, role):
            assert messages[0]["role"] == "system"
            assert schema is CriticPatch
            assert role == "critic"
            self.call_count += 1
            return patches.pop(0)

    class FakeRuntime:
        def __init__(self, agent_def, docs_folder, llm_client=None):
            self.agent_def = agent_def
            self.docs_folder = docs_folder
            self.llm_client = llm_client

    class FakeJudge:
        def __init__(self):
            self.evaluations = iter(
                [
                    _evaluation(0.70, hallucinations=2),
                    _evaluation(0.50, hallucinations=0),
                    _evaluation(0.70, hallucinations=1),
                ]
            )

        def evaluate_suite(self, eval_cases, runtime):
            assert eval_cases
            assert runtime.agent_def
            return next(self.evaluations)

    monkeypatch.setattr("src.optimizer.AgentRuntime", FakeRuntime)
    (tmp_path / "policy.txt").write_text("Policy.", encoding="utf-8")
    base = _agent()
    result = CriticOptimizer(FakeLLM(), FakeJudge()).optimize(
        base,
        _requirements(),
        [EvalCase(id="case-1", question="Question?")],
        str(tmp_path),
        max_iterations=2,
    )

    assert result["iteration_logs"][0].status == "reverted_due_to_no_improvement"
    assert result["iteration_logs"][0].accepted is False
    assert result["iteration_logs"][1].status == "accepted"
    assert result["best_agent"].system_prompt.endswith(
        "Never use unsupported facts."
    )
    assert result["best_agent"].system_prompt == (
        base.system_prompt + "\n\nNever use unsupported facts."
    )


def test_optimizer_stops_cleanly_and_checkpoints_invalid_critic_patch(
    monkeypatch, tmp_path, capsys
):
    class FakeLLM:
        call_count = 0
        total_tokens = 0

        def chat_structured(self, messages, schema, role):
            assert role == "critic"
            assert schema is CriticPatch
            system_prompt = messages[0]["content"]
            assert '"append_instructions"' in system_prompt
            assert 'Do not use "append"' in system_prompt
            try:
                CriticPatch.model_validate(
                    {
                        "change_summary": "Bad append key",
                        "change_reason": "Test malformed patch.",
                        "system_prompt_patch": {"append": ["Invalid field"]},
                    }
                )
            except ValidationError as error:
                raise error
            raise AssertionError("Invalid CriticPatch unexpectedly validated")

    class FakeRuntime:
        def __init__(self, agent_def, docs_folder, llm_client=None):
            self.agent_def = agent_def
            self.docs_folder = docs_folder
            self.llm_client = llm_client

    class FakeJudge:
        def evaluate_suite(self, eval_cases, runtime):
            assert eval_cases
            assert runtime.agent_def
            return _evaluation(0.5)

    monkeypatch.setattr("src.optimizer.AgentRuntime", FakeRuntime)
    (tmp_path / "policy.txt").write_text("Ten day policy.", encoding="utf-8")
    base = _agent()
    checkpoints = []

    result = CriticOptimizer(FakeLLM(), FakeJudge()).optimize(
        base,
        _requirements(),
        [EvalCase(id="case-1", question="How long?")],
        str(tmp_path),
        max_iterations=3,
        on_checkpoint=checkpoints.append,
    )

    assert result["stopped_reason"] == "critic_patch_invalid"
    assert result["best_agent"] == base
    assert result["iteration_logs"] == []
    assert len(checkpoints) == 2
    assert checkpoints[-1]["stopped_reason"] == "critic_patch_invalid"
    assert checkpoints[-1]["best_agent"] == base
    assert "CriticPatch validation failed after JSON repairs" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("score", "initial_tokens", "budget", "expected_reason", "expected_calls"),
    [
        (1.0, 0, None, "perfect_score", 0),
        (0.5, 100, 50, "token_budget_exceeded", 0),
    ],
)
def test_optimizer_stops_for_perfect_score_or_token_budget(
    monkeypatch,
    tmp_path,
    score,
    initial_tokens,
    budget,
    expected_reason,
    expected_calls,
):
    class FakeLLM:
        def __init__(self):
            self.call_count = 0
            self.total_tokens = initial_tokens

        def chat_structured(self, *args, **kwargs):
            pytest.fail(f"Unexpected critic invocation: {args}, {kwargs}")

    class FakeRuntime:
        def __init__(self, agent_def, docs_folder, llm_client=None):
            self.agent_def = agent_def
            self.docs_folder = docs_folder
            self.llm_client = llm_client

    class FakeJudge:
        def evaluate_suite(self, eval_cases, runtime):
            assert eval_cases
            assert runtime.agent_def
            return _evaluation(score, failed=score < 1.0)

    monkeypatch.setattr("src.optimizer.AgentRuntime", FakeRuntime)
    (tmp_path / "policy.txt").write_text("Policy.", encoding="utf-8")
    client = FakeLLM()
    result = CriticOptimizer(client, FakeJudge()).optimize(
        _agent(),
        _requirements(),
        [EvalCase(id="case-1", question="Question?")],
        str(tmp_path),
        max_iterations=3,
        token_budget=budget,
    )

    assert result["stopped_reason"] == expected_reason
    assert client.call_count == expected_calls


def test_reporter_builds_scorecard_and_lists_every_remaining_failure():
    requirements = _requirements(
        gaps=[
            GroundabilityGap(
                description="Unsupported legal advice",
                severity="warning",
                suggested_resolution="Add reviewed legal sources",
            )
        ]
    )
    agent = _agent()
    baseline = _evaluation(0.5)
    final = {
        **_evaluation(0.5),
        "results": [
            EvalResult(
                eval_id="eval_01",
                passed=False,
                score=0.0,
                actual_output="It is 10 days.",
                failure_category="retrieval_miss",
                question="How long?",
                category="answerable",
                retrieved_sources=[],
                judge_notes="The policy file was not retrieved.",
            ),
            EvalResult(
                eval_id="eval_02",
                passed=False,
                score=0.0,
                actual_output="Unsupported answer.",
                failure_category="hallucination",
                question="What is the unsupported rule?",
                category="out_of_scope",
                retrieved_sources=["policy.txt"],
                judge_notes="The answer is not supported.",
            ),
        ],
        "total": 2,
        "passed": 0,
        "pass_rate": 0.0,
        "failure_breakdown": {
            "retrieval_miss": 1,
            "prompt_defect": 0,
            "hallucination": 1,
            "wrong_refusal": 0,
        },
    }
    opt_result = {
        "baseline_agent": agent,
        "best_agent": agent,
        "baseline_eval": baseline,
        "final_eval": final,
        "iteration_scorecards": [
            {
                "iteration": 0,
                "passed": 0,
                "total": 2,
                "pass_rate": 0.0,
                "category_scores": {"answerable": 0.0},
                "failure_breakdown": final["failure_breakdown"],
                "status": "baseline",
            }
        ],
        "iteration_logs": [],
        "stopped_reason": "max_iterations_reached",
        "usage": {"total_calls": 3, "total_tokens": 120},
    }
    reporter = ReportGenerator()
    scorecard = reporter.build_scorecard(opt_result, requirements)
    report = reporter.generate_markdown_report(
        requirements,
        opt_result,
        [
            EvalCase(id="eval_01", category="answerable", question="How long?"),
            EvalCase(
                id="eval_02",
                category="out_of_scope",
                question="What is the unsupported rule?",
            ),
        ],
    )

    json.dumps(scorecard)
    assert scorecard["final"]["pass_rate"] == 0.0
    assert "eval_01" in report and "retrieval_miss" in report
    assert "eval_02" in report and "hallucination" in report
    assert "The policy file was not retrieved." in report
    assert "Unsupported answer." in report


def test_reporter_blocked_report_lists_each_blocking_gap_and_perfect_caveat():
    requirements = _requirements(
        groundable=False,
        gaps=[
            GroundabilityGap(
                description="Unsupported legal advice",
                severity="blocking",
                evidence=["No legal documents"],
                suggested_resolution="Add reviewed legal sources",
            ),
            GroundabilityGap(
                description="Unavailable live pricing",
                severity="blocking",
                evidence=["No pricing data"],
                suggested_resolution="Provide a pricing source",
            ),
        ],
    )
    blocked = ReportGenerator().generate_blocked_report(requirements)
    assert "Unsupported legal advice" in blocked
    assert "Unavailable live pricing" in blocked
    assert "No agent definition was generated." in blocked

    agent = _agent()
    perfect = _evaluation(1.0, failed=False)
    report = ReportGenerator().generate_markdown_report(
        _requirements(),
        {
            "best_agent": agent,
            "baseline_eval": perfect,
            "final_eval": perfect,
            "iteration_scorecards": [],
            "iteration_logs": [],
            "stopped_reason": "perfect_score",
            "usage": {"total_calls": 0, "total_tokens": 0},
        },
        [],
    )
    assert "finite evaluation set" in report
    assert "small-model limitations" in report
    assert "possible blind spots" in report


def test_forge_unattended_writes_artifacts_and_agent_loads_in_runtime(
    monkeypatch, tmp_path, capsys
):
    docs = tmp_path / "docs"
    docs.mkdir()
    out = tmp_path / "factory-output"
    requirements = _requirements()
    agent = AgentDefinition(
        name="Factory assistant",
        description="Answers from docs",
        system_prompt="Use source documents.",
    )
    cases = [
        EvalCase(id="eval_01", question="Question one?"),
        EvalCase(id="eval_02", question="Question two?"),
    ]
    evaluation = _evaluation(1.0, failed=False)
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
                "category_scores": {"answerable": 1.0},
                "failure_breakdown": {
                    "retrieval_miss": 0,
                    "prompt_defect": 0,
                    "hallucination": 0,
                    "wrong_refusal": 0,
                },
                "status": "baseline",
            }
        ],
        "iteration_logs": [],
        "stopped_reason": "perfect_score",
        "usage": {"total_calls": 1, "total_tokens": 10},
    }

    class FakeClient:
        token_count = 0

    class FakeInterviewer:
        def __init__(self, llm_client):
            assert llm_client is not None

        def run_intake(self, brief, docs_folder, unattended):
            assert unattended is True
            assert docs_folder == str(docs)
            return requirements.model_copy(update={"brief": brief})

    class FakeAgentGenerator:
        def __init__(self, llm_client):
            assert llm_client is not None

        def generate(self, requirements, docs_folder, allow_partial):
            assert requirements is not None
            assert docs_folder == str(docs)
            assert allow_partial is False
            return agent

    class FakeEvalGenerator:
        def __init__(self, llm_client):
            assert llm_client is not None

        def generate(self, requirements, docs_folder, min_cases):
            assert requirements is not None
            assert docs_folder == str(docs)
            assert min_cases == 2
            return cases

    class FakeOptimizer:
        def __init__(self, llm_client):
            assert llm_client is not None

        def optimize(
            self,
            agent_def,
            requirements,
            eval_cases,
            docs_folder,
            max_iterations,
            token_budget,
            on_checkpoint,
        ):
            assert agent_def is agent
            assert requirements is not None
            assert eval_cases is cases
            assert docs_folder == str(docs)
            assert max_iterations == 1
            assert token_budget is None
            assert on_checkpoint is not None
            return optimization

    monkeypatch.setattr(forge, "ResilientLLMClient", FakeClient)
    monkeypatch.setattr(forge, "IntakeInterviewer", FakeInterviewer)
    monkeypatch.setattr(forge, "AgentGenerator", FakeAgentGenerator)
    monkeypatch.setattr(forge, "EvalGenerator", FakeEvalGenerator)
    monkeypatch.setattr(forge, "CriticOptimizer", FakeOptimizer)

    exit_code = forge.main(
        [
            "--brief",
            "A literal brief",
            "--docs",
            str(docs),
            "--out",
            str(out),
            "--unattended",
            "--max-iterations",
            "1",
            "--eval-cases",
            "2",
        ]
    )

    assert exit_code == 0
    expected_files = {
        "requirements.json",
        "agent_definition_v0.json",
        "agent_definition.json",
        "eval_set.json",
        "iteration_logs.json",
        "scorecard.json",
        "report.md",
    }
    assert expected_files == {path.name for path in out.iterdir()}
    saved_agent = AgentDefinition.model_validate_json(
        (out / "agent_definition.json").read_text(encoding="utf-8")
    )
    runtime = AgentRuntime(saved_agent, str(docs), llm_client=SimpleNamespace())
    assert runtime.agent_def.name == "Factory assistant"
    assert "run_agent.py --agent" in capsys.readouterr().out


def test_forge_loads_precomputed_requirements_without_running_intake(
    monkeypatch, tmp_path
):
    docs = tmp_path / "docs"
    docs.mkdir()
    out = tmp_path / "factory-output"
    requirements_path = tmp_path / "requirements.json"
    requirements = _requirements(
        groundable=False,
        gaps=[
            GroundabilityGap(
                description="Unsupported capability",
                severity="blocking",
                suggested_resolution="Add source documents",
            )
        ],
    )
    requirements_path.write_text(
        requirements.model_dump_json(),
        encoding="utf-8",
    )

    class FakeClient:
        pass

    class UnexpectedIntake:
        def __init__(self, *_args, **_kwargs):
            pytest.fail(
                f"Precomputed requirements should skip intake: {_args}, {_kwargs}"
            )

    class BlockedGenerator:
        def __init__(self, llm_client):
            assert isinstance(llm_client, FakeClient)

        def generate(self, loaded_requirements, docs_folder, allow_partial):
            assert loaded_requirements.clarifying_qa == requirements.clarifying_qa
            assert docs_folder == str(docs)
            assert allow_partial is False
            from src.intake import GroundabilityError

            raise GroundabilityError(loaded_requirements)

    monkeypatch.setattr(forge, "ResilientLLMClient", FakeClient)
    monkeypatch.setattr(forge, "IntakeInterviewer", UnexpectedIntake)
    monkeypatch.setattr(forge, "AgentGenerator", BlockedGenerator)

    exit_code = forge.main(
        [
            "--brief",
            "A literal brief",
            "--docs",
            str(docs),
            "--out",
            str(out),
            "--unattended",
            "--requirements-path",
            str(requirements_path),
        ]
    )

    assert exit_code == 2
    saved_requirements = RequirementsDoc.model_validate_json(
        (out / "requirements.json").read_text(encoding="utf-8")
    )
    assert saved_requirements.groundability_gaps[0].description == (
        "Unsupported capability"
    )
    assert "Unsupported capability" in (out / "report.md").read_text(
        encoding="utf-8"
    )


def test_forge_blocked_run_writes_requirements_and_report_with_exit_two(
    monkeypatch, tmp_path
):
    docs = tmp_path / "docs"
    docs.mkdir()
    out = tmp_path / "blocked-output"
    requirements = _requirements(
        groundable=False,
        gaps=[
            GroundabilityGap(
                description="Unsupported legal advice",
                severity="blocking",
                evidence=["No legal sources"],
                suggested_resolution="Add reviewed legal references",
            )
        ],
    )

    class FakeClient:
        token_count = 0

    class FakeInterviewer:
        def __init__(self, llm_client):
            assert llm_client is not None

        def run_intake(self, brief, docs_folder, unattended):
            assert brief == "A blocked brief"
            assert docs_folder == str(docs)
            assert unattended is True
            return requirements

    class BlockedGenerator:
        def __init__(self, llm_client):
            assert llm_client is not None

        def generate(self, requirements_arg, docs_folder, allow_partial):
            assert requirements_arg is requirements
            assert docs_folder == str(docs)
            assert allow_partial is False
            from src.intake import GroundabilityError

            raise GroundabilityError(requirements)

    monkeypatch.setattr(forge, "ResilientLLMClient", FakeClient)
    monkeypatch.setattr(forge, "IntakeInterviewer", FakeInterviewer)
    monkeypatch.setattr(forge, "AgentGenerator", BlockedGenerator)

    exit_code = forge.main(
        [
            "--brief",
            "A blocked brief",
            "--docs",
            str(docs),
            "--out",
            str(out),
            "--unattended",
        ]
    )

    assert exit_code == 2
    assert (out / "requirements.json").exists()
    blocked_report = (out / "report.md").read_text(encoding="utf-8")
    assert "Unsupported legal advice" in blocked_report
    assert not (out / "agent_definition.json").exists()
