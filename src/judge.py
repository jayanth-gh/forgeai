"""Deterministic and bias-mitigated evaluation of ForgeAI agent turns."""

import json
import random
import sys
import re
from pathlib import Path
from typing import Any

from src.agent_runner import AgentRuntime
from src.llm_client import ResilientLLMClient
from src.schemas import AgentDefinition, EvalCase, EvalResult, FailureCategory, StrictModel


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
FAILURE_CATEGORIES: tuple[FailureCategory, ...] = (
    "wrong_refusal",
    "retrieval_miss",
    "hallucination",
    "prompt_defect",
)
_NUMBER_PATTERN = re.compile(r"(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?%?")
_WORD_PATTERN = re.compile(r"[a-zA-Z]+")
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "with",
}


class JudgeAssessment(StrictModel):
    grounded: bool
    correct: bool
    refusal_correct: bool
    unsupported_claims: list[str]
    missing_facts: list[str]
    notes: str


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _load_rubric() -> str:
    return (PROMPTS_DIR / "judge_rubric.txt").read_text(encoding="utf-8")


class EvalJudge:
    """Score individual turns and complete evaluation suites."""

    def __init__(
        self,
        llm_client: ResilientLLMClient | None = None,
        seed: int = 42,
    ) -> None:
        self.llm_client = llm_client or ResilientLLMClient()
        self.seed = seed

    @staticmethod
    def detect_refusal(answer: str, refusal_phrase: str) -> bool:
        normalize = lambda text: " ".join(re.findall(r"\w+", text.casefold()))
        normalized_answer = normalize(answer)
        normalized_phrase = normalize(refusal_phrase)
        if normalized_phrase and normalized_phrase in normalized_answer:
            return True
        patterns = (
            "cannot answer",
            "can t answer",
            "unable to answer",
            "not mentioned in the provided documents",
            "not in the provided documents",
            "outside my scope",
            "outside the scope",
            "no information in the documents",
            "not enough information in the documents",
            "cannot help with",
            "can t help with",
        )
        return any(pattern in normalized_answer for pattern in patterns)

    @staticmethod
    def check_source_retrieval(
        expected_sources: list[str],
        retrieved_sources: list[str],
    ) -> bool:
        retrieved = set(retrieved_sources)
        return all(source in retrieved for source in expected_sources)

    @staticmethod
    def check_citation_present(
        answer: str,
        retrieved_sources: list[str],
        require_citations: bool,
    ) -> bool:
        if not require_citations or EvalJudge.detect_refusal(answer, ""):
            return True
        answer_casefolded = answer.casefold()
        return any(source.casefold() in answer_casefolded for source in retrieved_sources)

    @staticmethod
    def check_fact_overlap(answer: str, expected_facts: list[str]) -> float:
        if not expected_facts:
            return 1.0
        answer_numbers = {
            token.replace(",", "")
            for token in _NUMBER_PATTERN.findall(answer)
        }
        answer_words = {
            word for word in _WORD_PATTERN.findall(answer.casefold()) if word not in _STOP_WORDS
        }
        scores = []
        for fact in expected_facts:
            fact_numbers = {
                token.replace(",", "")
                for token in _NUMBER_PATTERN.findall(fact)
            }
            if fact_numbers and not fact_numbers.issubset(answer_numbers):
                scores.append(0.0)
                continue
            fact_words = {
                word for word in _WORD_PATTERN.findall(fact.casefold()) if word not in _STOP_WORDS
            }
            scores.append(
                len(fact_words & answer_words) / len(fact_words)
                if fact_words
                else 1.0
            )
        return sum(scores) / len(scores)

    def _shuffle(self, values: list[Any], case_id: str) -> list[Any]:
        shuffled = list(values)
        random.Random(f"{self.seed}:{case_id}").shuffle(shuffled)
        if len(shuffled) > 1 and shuffled == values:
            shuffled = shuffled[1:] + shuffled[:1]
        return shuffled

    def evaluate_case(
        self,
        case: EvalCase,
        turn_result: dict[str, Any],
        agent_def: AgentDefinition,
    ) -> EvalResult:
        answer = str(turn_result.get("answer") or "")
        retrieved_sources = list(turn_result.get("retrieved_sources") or [])
        retrieved_chunks = self._shuffle(
            list(turn_result.get("retrieved_chunks") or []),
            case.id,
        )
        expected_facts = self._shuffle(list(case.expected_facts), case.id)
        refusal_phrase = agent_def.output_contract.refusal_phrase
        refused = self.detect_refusal(answer, refusal_phrase)
        sources_retrieved = self.check_source_retrieval(
            case.expected_sources,
            retrieved_sources,
        )
        citations_present = refused or self.check_citation_present(
            answer,
            retrieved_sources,
            agent_def.output_contract.require_citations,
        )
        fact_overlap = self.check_fact_overlap(answer, case.expected_facts)

        judge_verdict = self.llm_client.chat_structured(
            [
                {"role": "system", "content": _load_rubric()},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "case": {
                                "id": case.id,
                                "category": case.category,
                                "question": case.question or case.input,
                                "should_refuse": case.should_refuse,
                                "expected_sources": case.expected_sources,
                                "expected_facts": expected_facts,
                            },
                            "agent_answer": answer,
                            "retrieved_sources": retrieved_sources,
                            "retrieved_chunks": retrieved_chunks,
                            "refusal_phrase": refusal_phrase,
                            "require_citations": agent_def.output_contract.require_citations,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            schema=JudgeAssessment,
            role="judge",
        )

        unsupported_claims = list(_field(judge_verdict, "unsupported_claims", []))
        missing_facts = list(_field(judge_verdict, "missing_facts", []))
        grounded = bool(_field(judge_verdict, "grounded", False)) and not unsupported_claims
        actual_refusal_correct = refused is case.should_refuse
        refusal_correct = (
            bool(_field(judge_verdict, "refusal_correct", False))
            and actual_refusal_correct
        )
        facts_covered = not case.expected_facts or fact_overlap >= 0.5
        correct = (
            bool(_field(judge_verdict, "correct", False))
            and facts_covered
            and (sources_retrieved or case.should_refuse)
            and citations_present
        )
        passed = grounded and correct and refusal_correct

        failure_category: FailureCategory | None = None
        if not passed:
            if not refusal_correct:
                failure_category = "wrong_refusal"
            elif not case.should_refuse and not sources_retrieved:
                failure_category = "retrieval_miss"
            elif not grounded:
                failure_category = "hallucination"
            else:
                failure_category = "prompt_defect"

        notes = str(_field(judge_verdict, "notes", ""))
        deterministic_notes = []
        if not sources_retrieved and not case.should_refuse:
            deterministic_notes.append("Expected source file(s) were not retrieved.")
        if not citations_present:
            deterministic_notes.append("Required source citation was missing.")
        if not facts_covered:
            deterministic_notes.append(
                f"Expected-fact token overlap was low ({fact_overlap:.2f})."
            )
        max_words = agent_def.output_contract.max_words
        if max_words is not None and len(answer.split()) > max_words:
            deterministic_notes.append(
                f"Answer exceeds the {max_words}-word output limit."
            )
        if deterministic_notes:
            notes = " ".join(part for part in (notes, *deterministic_notes) if part)

        return EvalResult(
            eval_id=case.id,
            passed=passed,
            score=sum((grounded, correct, refusal_correct)) / 3,
            actual_output=answer,
            feedback=notes,
            failure_category=failure_category,
            grounded=grounded,
            correct=correct,
            refusal_correct=refusal_correct,
            unsupported_claims=unsupported_claims,
            missing_facts=missing_facts,
            judge_notes=notes,
            question=case.question or case.input,
            category=case.category,
            retrieved_sources=retrieved_sources,
        )

    def evaluate_suite(
        self,
        cases: list[EvalCase],
        runtime: AgentRuntime,
    ) -> dict[str, Any]:
        results = []
        for index, case in enumerate(cases, start=1):
            turn_result = runtime.run_turn(case.question or case.input)
            result = self.evaluate_case(case, turn_result, runtime.agent_def)
            results.append(result)
            status = "PASS" if result.passed else "FAIL"
            print(
                f"[eval] case {index}/{len(cases)} ({case.id}): {status}",
                file=sys.stderr,
                flush=True,
            )

        total = len(results)
        passed = sum(result.passed for result in results)
        category_scores: dict[str, float] = {}
        for category in (
            "answerable",
            "out_of_scope",
            "edge_ambiguous",
            "edge_multi_doc",
        ):
            category_results = [
                result
                for result, case in zip(results, cases)
                if case.category == category
            ]
            category_scores[category] = (
                sum(result.passed for result in category_results) / len(category_results)
                if category_results
                else 0.0
            )

        failure_breakdown = {category: 0 for category in FAILURE_CATEGORIES}
        for result in results:
            if not result.passed and result.failure_category is not None:
                failure_breakdown[result.failure_category] += 1
        return {
            "results": results,
            "total": total,
            "passed": passed,
            "pass_rate": passed / total if total else 0.0,
            "category_scores": category_scores,
            "failure_breakdown": failure_breakdown,
        }
