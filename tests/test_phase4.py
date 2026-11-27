import json
from types import SimpleNamespace

from src.eval_generator import EvalCaseBatch, EvalGenerator
from src.judge import EvalJudge, JudgeAssessment
from src.schemas import AgentDefinition, EvalCase, OutputContract, RequirementsDoc


def _case(
    case_id,
    category,
    question,
    expected_sources=None,
    expected_facts=None,
    should_refuse=False,
):
    return EvalCase(
        id=case_id,
        category=category,
        question=question,
        expected_sources=expected_sources or [],
        expected_facts=expected_facts or [],
        should_refuse=should_refuse,
    )


def _batch_cases():
    cases = [
        _case(
            "candidate-1",
            "answerable",
            "Alpha first question?",
            ["alpha.txt", "fabricated.pdf"],
            ["Alpha fact is 10"],
        ),
        _case(
            "candidate-2",
            "out_of_scope",
            "What is the unsupported policy?",
        ),
        _case(
            "candidate-3",
            "edge_ambiguous",
            "Does it apply here?",
            ["alpha.txt"],
            ["Alpha fact is 10"],
        ),
        _case(
            "candidate-4",
            "edge_multi_doc",
            "Combine Alpha and Beta facts?",
            ["alpha.txt", "beta.md"],
            ["Alpha fact is 10", "Beta fact is 20"],
        ),
    ]
    cases.append(
        _case(
            "duplicate",
            "answerable",
            "  ALPHA FIRST QUESTION? ",
            ["alpha.txt"],
            ["Alpha fact is 10"],
        )
    )
    for index in range(5, 21):
        if index % 4 == 1:
            category, sources, facts = "answerable", ["alpha.txt"], [f"Alpha fact {index}"]
        elif index % 4 == 2:
            category, sources, facts = "out_of_scope", [], []
        elif index % 4 == 3:
            category, sources, facts = "edge_ambiguous", ["beta.md"], [f"Beta fact {index}"]
        else:
            category, sources, facts = (
                "edge_multi_doc",
                ["alpha.txt", "beta.md"],
                [f"Alpha fact {index}", f"Beta fact {index}"],
            )
        cases.append(
            _case(
                f"candidate-{index}",
                category,
                f"Unique evaluation question {index}?",
                sources,
                facts,
                should_refuse=category == "out_of_scope",
            )
        )
    return cases


def test_eval_generator_deduplicates_filters_sources_and_tops_up(tmp_path):
    (tmp_path / "alpha.txt").write_text(
        "Alpha facts.\n\nSecond Alpha section.", encoding="utf-8"
    )
    (tmp_path / "beta.md").write_text(
        "# Beta\nBeta facts.", encoding="utf-8"
    )
    candidates = _batch_cases()
    batches = [
        SimpleNamespace(cases=candidates[:4]),
        SimpleNamespace(cases=candidates[4:]),
    ]

    class FakeLLM:
        def __init__(self):
            self.calls = []

        def chat_structured(self, messages, schema, role):
            assert schema is EvalCaseBatch
            assert role == "generator"
            self.calls.append(json.loads(messages[-1]["content"]))
            if len(self.calls) == 2:
                assert "top-up batch" in messages[0]["content"].casefold()
                assert self.calls[1]["existing_questions"]
            return batches.pop(0)

    client = FakeLLM()
    generated = EvalGenerator(client).generate(
        RequirementsDoc(agent_name="Helper", purpose="Use source files"),
        str(tmp_path),
        min_cases=20,
    )

    assert len(generated) == 20
    assert len({case.question.casefold().strip() for case in generated}) == 20
    assert {case.category for case in generated} == {
        "answerable",
        "out_of_scope",
        "edge_ambiguous",
        "edge_multi_doc",
    }
    assert [case.id for case in generated] == [
        f"eval_{index:02d}" for index in range(1, 21)
    ]
    answerable = next(case for case in generated if case.category == "answerable")
    assert answerable.expected_sources == ["alpha.txt"]
    out_of_scope = next(case for case in generated if case.category == "out_of_scope")
    assert out_of_scope.should_refuse is True
    assert out_of_scope.expected_sources == []
    assert out_of_scope.expected_facts == []
    multi_doc = next(case for case in generated if case.category == "edge_multi_doc")
    assert set(multi_doc.expected_sources) == {"alpha.txt", "beta.md"}
    assert len(client.calls) == 2
    assert client.calls[0]["requested_case_count"] == 6
    assert client.calls[1]["requested_case_count"] == 6
    assert {
        excerpt["filename"] for excerpt in client.calls[0]["document_excerpts"]
    } == {"alpha.txt", "beta.md"}


def test_judge_deterministic_helpers_detect_refusal_sources_and_numbers():
    assert EvalJudge.detect_refusal("I cannot answer that.", "Specific phrase")
    assert EvalJudge.detect_refusal(
        "Specific refusal phrase.", "  Specific   refusal phrase "
    )
    assert EvalJudge.check_source_retrieval(
        ["a.pdf", "b.csv"],
        ["a.pdf", "b.csv", "extra.txt"],
    )
    assert not EvalJudge.check_source_retrieval(["a.pdf"], ["b.csv"])
    assert EvalJudge.check_citation_present(
        "The rule is 10 days [guide.pdf].",
        ["guide.pdf"],
        require_citations=True,
    )
    assert not EvalJudge.check_citation_present(
        "The rule is 10 days.",
        ["guide.pdf"],
        require_citations=True,
    )
    assert EvalJudge.check_fact_overlap(
        "The fee is $120.",
        ["The fee is $120."],
    ) == 1.0
    assert EvalJudge.check_fact_overlap(
        "The fee is $121.",
        ["The fee is $120."],
    ) == 0.0


def test_judge_uses_judge_role_and_shuffles_evidence_and_expected_facts():
    verdict = JudgeAssessment(
        grounded=True,
        correct=True,
        refusal_correct=True,
        unsupported_claims=[],
        missing_facts=[],
        notes="All atomic facts are supported.",
    )

    class FakeLLM:
        def __init__(self):
            self.role = None
            self.schema = None
            self.payload = None

        def chat_structured(self, messages, schema, role):
            self.role = role
            self.schema = schema
            self.payload = json.loads(messages[-1]["content"])
            return verdict

    client = FakeLLM()
    judge = EvalJudge(client, seed=42)
    case = _case(
        "shuffle-case",
        "answerable",
        "What are these facts?",
        ["guide.txt"],
        ["Alpha rule is 10", "Beta date is 2020", "Gamma name is Ada"],
    )
    chunks = [
        {"source": "guide.txt", "chunk_id": f"chunk-{index}", "text": f"evidence {index}"}
        for index in range(3)
    ]
    result = judge.evaluate_case(
        case,
        {
            "answer": "Alpha rule is 10. Beta date is 2020. Gamma name is Ada. [guide.txt]",
            "retrieved_sources": ["guide.txt"],
            "retrieved_chunks": chunks,
        },
        AgentDefinition(
            name="Agent",
            description="Test",
            system_prompt="Answer from sources",
        ),
    )

    shuffled_chunks = client.payload["retrieved_chunks"]
    shuffled_facts = client.payload["case"]["expected_facts"]
    assert client.role == "judge"
    assert client.schema.__name__ == "JudgeAssessment"
    assert [chunk["chunk_id"] for chunk in shuffled_chunks] != [
        chunk["chunk_id"] for chunk in chunks
    ]
    assert shuffled_facts != case.expected_facts
    assert sorted(shuffled_facts) == sorted(case.expected_facts)
    assert result.passed is True


def test_judge_classifies_all_four_failure_categories():
    verdicts = [
        JudgeAssessment(
            grounded=True,
            correct=True,
            refusal_correct=True,
            unsupported_claims=[],
            missing_facts=[],
            notes="",
        ),
        JudgeAssessment(
            grounded=True,
            correct=True,
            refusal_correct=True,
            unsupported_claims=[],
            missing_facts=[],
            notes="",
        ),
        JudgeAssessment(
            grounded=False,
            correct=True,
            refusal_correct=True,
            unsupported_claims=["Silver is 99"],
            missing_facts=[],
            notes="Unsupported claim.",
        ),
        JudgeAssessment(
            grounded=True,
            correct=False,
            refusal_correct=True,
            unsupported_claims=[],
            missing_facts=["A missing explanation"],
            notes="The answer is incomplete.",
        ),
    ]

    class FakeLLM:
        def __init__(self):
            self.roles = []

        def chat_structured(self, messages, schema, role):
            assert messages[0]["role"] == "system"
            assert schema is JudgeAssessment
            assert role == "judge"
            self.roles.append(role)
            return verdicts.pop(0)

    client = FakeLLM()
    judge = EvalJudge(client)
    agent = AgentDefinition(
        name="Agent",
        description="Test",
        system_prompt="Answer from sources",
        output_contract=OutputContract(refusal_phrase="Exact refusal"),
    )
    cases_and_turns = [
        (
            _case("wrong", "answerable", "Answer?", should_refuse=False),
            {
                "answer": "Exact refusal",
                "retrieved_sources": [],
                "retrieved_chunks": [],
            },
        ),
        (
            _case(
                "retrieval",
                "answerable",
                "Price?",
                ["prices.txt"],
                ["Gold costs 5"],
            ),
            {
                "answer": "Gold costs 5",
                "retrieved_sources": [],
                "retrieved_chunks": [],
            },
        ),
        (
            _case(
                "hallucination",
                "answerable",
                "Price?",
                ["prices.txt"],
                ["Gold costs 5"],
            ),
            {
                "answer": "Gold costs 5. Silver is 99.",
                "retrieved_sources": ["prices.txt"],
                "retrieved_chunks": [{"source": "prices.txt", "text": "Gold costs 5"}],
            },
        ),
        (
            _case(
                "prompt",
                "answerable",
                "Explain the price?",
                ["prices.txt"],
                ["Gold costs 5"],
            ),
            {
                "answer": "Gold costs 5",
                "retrieved_sources": ["prices.txt"],
                "retrieved_chunks": [{"source": "prices.txt", "text": "Gold costs 5"}],
            },
        ),
    ]

    results = [
        judge.evaluate_case(case, turn, agent)
        for case, turn in cases_and_turns
    ]

    assert [result.failure_category for result in results] == [
        "wrong_refusal",
        "retrieval_miss",
        "hallucination",
        "prompt_defect",
    ]
    assert client.roles == ["judge"] * 4


def test_judge_evaluate_suite_summarizes_pass_rates_and_failures(capsys):
    verdicts = [
        JudgeAssessment(
            grounded=True,
            correct=True,
            refusal_correct=True,
            unsupported_claims=[],
            missing_facts=[],
            notes="Supported answer.",
        ),
        JudgeAssessment(
            grounded=True,
            correct=True,
            refusal_correct=True,
            unsupported_claims=[],
            missing_facts=[],
            notes="Should have refused.",
        ),
    ]

    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            assert messages[0]["role"] == "system"
            assert schema is JudgeAssessment
            assert role == "judge"
            return verdicts.pop(0)

    agent = AgentDefinition(
        name="Agent",
        description="Test",
        system_prompt="Answer from sources",
        output_contract=OutputContract(refusal_phrase="Exact refusal"),
    )

    class FakeRuntime:
        agent_def = agent

        def run_turn(self, query):
            if query == "answer":
                return {
                    "answer": "Alpha is 1.",
                    "retrieved_sources": [],
                    "retrieved_chunks": [],
                }
            return {
                "answer": "Here is an unsupported answer.",
                "retrieved_sources": [],
                "retrieved_chunks": [],
            }

    cases = [
        _case("pass", "answerable", "answer", expected_facts=["Alpha is 1"]),
        _case("wrong-refusal", "out_of_scope", "refuse", should_refuse=True),
    ]
    summary = EvalJudge(FakeLLM()).evaluate_suite(cases, FakeRuntime())

    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["pass_rate"] == 0.5
    assert summary["category_scores"] == {
        "answerable": 1.0,
        "out_of_scope": 0.0,
        "edge_ambiguous": 0.0,
        "edge_multi_doc": 0.0,
    }
    assert summary["failure_breakdown"] == {
        "wrong_refusal": 1,
        "retrieval_miss": 0,
        "hallucination": 0,
        "prompt_defect": 0,
    }
    assert capsys.readouterr().err.splitlines() == [
        "[eval] case 1/2 (pass): PASS",
        "[eval] case 2/2 (wrong-refusal): FAIL",
    ]
