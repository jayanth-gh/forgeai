"""Generate document-grounded evaluation suites."""

import json
import re
import sys
from pathlib import Path
from typing import Any

from src.doc_loader import load_documents
from src.llm_client import ResilientLLMClient
from src.schemas import EvalCase, EvalCategory, RequirementsDoc, StrictModel


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
MAX_GENERATION_CALLS = 5
MAX_CASES_PER_CALL = 6
MAX_TOTAL_EXCERPT_CHARS = 5500
CATEGORY_WEIGHTS = {
    "answerable": 0.50,
    "out_of_scope": 0.25,
    "edge_ambiguous": 0.15,
    "edge_multi_doc": 0.10,
}


class EvalCaseBatch(StrictModel):
    cases: list[EvalCase]


def _supports_multi_doc_cases(documents: list[dict[str, Any]]) -> bool:
    if len(documents) >= 2:
        return True
    if not documents:
        return False

    document = documents[0]
    if document["file_type"] == "csv":
        return document.get("metadata", {}).get("row_count", 0) >= 2
    if document["file_type"] == "pdf":
        return document.get("metadata", {}).get("page_count", 0) >= 2

    content = document["content"]
    headings = re.findall(r"(?m)^\s*#{1,6}\s+\S", content)
    if len(headings) >= 2:
        return True
    sections = [section for section in re.split(r"\n\s*\n", content) if section.strip()]
    if len(sections) >= 2:
        return True
    return len([line for line in content.splitlines() if line.strip()]) >= 2


def _normalise_question(question: str) -> str:
    return " ".join(question.casefold().split())


def _prompt_text() -> str:
    return (PROMPTS_DIR / "eval_generator.txt").read_text(encoding="utf-8")


class EvalGenerator:
    """Create and validate a diverse suite of grounded EvalCase records."""

    def __init__(
        self,
        llm_client: ResilientLLMClient | None = None,
    ) -> None:
        self.llm_client = llm_client or ResilientLLMClient()

    @staticmethod
    def _excerpts(documents: list[dict[str, Any]]) -> list[dict[str, str]]:
        if not documents:
            return []
        budget_per_document = MAX_TOTAL_EXCERPT_CHARS // len(documents)
        excerpts = []
        for document in documents:
            content = document["content"]
            if len(content) > budget_per_document:
                marker = "\n[...excerpt omitted...]\n"
                if budget_per_document <= len(marker):
                    content = content[:budget_per_document]
                else:
                    content_budget = budget_per_document - len(marker)
                    head_size = content_budget // 2
                    tail_size = content_budget - head_size
                    content = (
                        content[:head_size]
                        + marker
                        + (content[-tail_size:] if tail_size else "")
                    )
            excerpts.append(
                {
                    "filename": document["source"],
                    "text": content,
                }
            )
        return excerpts

    @staticmethod
    def _compact_requirements(requirements: RequirementsDoc) -> dict[str, Any]:
        values = requirements.model_dump(mode="json")
        compact = {
            key: values[key]
            for key in (
                "agent_name",
                "purpose",
                "brief",
                "scope",
                "audience",
                "must_answer_topics",
                "must_refuse_topics",
            )
            if values.get(key)
        }
        gaps = [
            {"description": gap["description"], "severity": gap["severity"]}
            for gap in values["groundability_gaps"]
        ]
        if gaps:
            compact["groundability_gaps"] = gaps
        return compact

    @staticmethod
    def _category_counts(
        min_cases: int,
        supported_categories: list[EvalCategory],
    ) -> dict[str, int]:
        target_total = max(min_cases, len(supported_categories))
        counts = {
            category: max(1, round(target_total * CATEGORY_WEIGHTS[category]))
            for category in supported_categories
        }
        while sum(counts.values()) < target_total:
            target = "answerable" if "answerable" in counts else supported_categories[0]
            counts[target] += 1
        while sum(counts.values()) > target_total:
            reducible = [
                category for category, count in counts.items() if count > 1
            ]
            if not reducible:
                break
            target = max(
                reducible,
                key=lambda category: counts[category] - target_total * CATEGORY_WEIGHTS[category],
            )
            counts[target] -= 1
        return counts

    @staticmethod
    def _batch_distribution(
        distribution: dict[str, int],
        categories: list[EvalCategory],
        batch_size: int,
    ) -> dict[str, int]:
        batch = {category: 0 for category in categories}
        for category in categories:
            if distribution.get(category, 0) > 0 and sum(batch.values()) < batch_size:
                batch[category] = 1

        while sum(batch.values()) < batch_size:
            available = [
                category
                for category in categories
                if batch[category] < distribution.get(category, 0)
            ]
            if not available:
                available = categories
            target = max(
                available,
                key=lambda category: (
                    distribution.get(category, 0) - batch[category],
                    -categories.index(category),
                ),
            )
            batch[target] += 1
        return {category: count for category, count in batch.items() if count}

    def _validated_case(
        self,
        case: EvalCase,
        source_names: dict[str, str],
        supports_multiple: bool,
    ) -> EvalCase | None:
        question = (case.question or case.input).strip()
        if not question:
            return None

        expected_sources = list(
            dict.fromkeys(
                source_names[source.casefold()]
                for source in case.expected_sources
                if source.casefold() in source_names
            )
        )
        expected_facts = list(dict.fromkeys(fact.strip() for fact in case.expected_facts if fact.strip()))
        should_refuse = case.should_refuse

        if case.category == "out_of_scope":
            expected_sources = []
            expected_facts = []
            should_refuse = True
        elif case.category == "answerable":
            should_refuse = False
            if not expected_sources or not expected_facts:
                return None
        elif case.category == "edge_multi_doc":
            should_refuse = False
            if not expected_sources or not expected_facts:
                return None
            if supports_multiple and len(source_names) >= 2 and len(expected_sources) < 2:
                return None
            if supports_multiple and len(source_names) == 1 and len(expected_facts) < 2:
                return None
        return case.model_copy(
            update={
                "input": question,
                "question": question,
                "expected_sources": expected_sources,
                "expected_facts": expected_facts,
                "should_refuse": should_refuse,
            }
        )

    def generate(
        self,
        requirements: RequirementsDoc,
        docs_folder: str,
        min_cases: int = 20,
    ) -> list[EvalCase]:
        if min_cases < 1:
            raise ValueError("min_cases must be at least 1")
        documents = load_documents(docs_folder)
        excerpts = self._excerpts(documents)
        source_names = {document["source"].casefold(): document["source"] for document in documents}

        supported_categories: list[EvalCategory] = ["out_of_scope", "edge_ambiguous"]
        if documents:
            supported_categories.insert(0, "answerable")
        supports_multiple = _supports_multi_doc_cases(documents)
        if supports_multiple:
            supported_categories.append("edge_multi_doc")
        targets = self._category_counts(min_cases, supported_categories)

        cases: list[EvalCase] = []
        seen_questions: set[str] = set()
        prompt = _prompt_text()
        compact_requirements = self._compact_requirements(requirements)
        for batch_index in range(1, MAX_GENERATION_CALLS + 1):
            missing_categories = [
                category
                for category in supported_categories
                if not any(case.category == category for case in cases)
            ]
            if len(cases) >= min_cases and not missing_categories:
                break

            remaining = max(min_cases - len(cases), 0)
            existing_counts = {
                category: sum(case.category == category for case in cases)
                for category in supported_categories
            }
            distribution = {
                category: max(targets.get(category, 0) - existing_counts[category], 0)
                for category in supported_categories
            }
            for category in missing_categories:
                distribution[category] = max(distribution[category], 1)
            request_count = min(
                MAX_CASES_PER_CALL,
                max(remaining, len(missing_categories)),
            )
            distribution = self._batch_distribution(
                distribution,
                supported_categories,
                request_count,
            )
            request_count = sum(distribution.values())
            existing_case_count = len(cases)
            batch_prompt = prompt
            if cases:
                batch_prompt += (
                    "\n\nThis is a top-up batch. The existing_questions list in "
                    "the user payload is authoritative. Do not repeat, paraphrase, "
                    "or lightly reword any listed question. Generate new questions "
                    "using different document facts, rows, suppliers, or policy "
                    "topics while meeting the requested category counts."
                )
            response = self.llm_client.chat_structured(
                [
                    {"role": "system", "content": batch_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "requirements": compact_requirements,
                                "document_excerpts": excerpts,
                                "requested_case_count": request_count,
                                "requested_category_distribution": distribution,
                                "categories_still_needed": missing_categories,
                                "existing_questions": [
                                    case.question for case in cases
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                schema=EvalCaseBatch,
                role="generator",
            )
            for candidate in response.cases:
                validated = self._validated_case(
                    candidate,
                    source_names,
                    supports_multiple,
                )
                if validated is None:
                    continue
                normalized_question = _normalise_question(validated.question)
                if normalized_question in seen_questions:
                    continue
                seen_questions.add(normalized_question)
                cases.append(validated)
            print(
                f"[eval] batch {batch_index}/{MAX_GENERATION_CALLS}: "
                f"+{len(cases) - existing_case_count} cases "
                f"(total {len(cases)}/{min_cases})",
                file=sys.stderr,
                flush=True,
            )

        missing_categories = [
            category
            for category in supported_categories
            if not any(case.category == category for case in cases)
        ]
        if len(cases) < min_cases or missing_categories:
            raise RuntimeError(
                "Evaluation generation did not meet the requested size/category "
                f"coverage in {MAX_GENERATION_CALLS} calls "
                f"(got {len(cases)}/{min_cases}; missing {missing_categories})"
            )

        return [
            case.model_copy(update={"id": f"eval_{index:02d}"})
            for index, case in enumerate(cases, start=1)
        ]
