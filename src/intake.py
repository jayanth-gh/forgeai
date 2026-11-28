"""Interview users and validate requested capabilities against available evidence."""

import json
from pathlib import Path
from typing import Any, Callable

from pydantic import Field

from src.doc_loader import (
    build_document_excerpts,
    load_documents,
    summarize_folder_inventory,
)
from src.llm_client import ResilientLLMClient
from src.schemas import RequirementsDoc, StrictModel


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class GroundabilityError(Exception):
    """Raised when an agent request cannot be grounded in its sources."""

    def __init__(self, requirements: RequirementsDoc) -> None:
        self.requirements = requirements
        super().__init__(
            "The requested agent has blocking groundability gaps and cannot be generated."
        )


class ClarifyingQuestions(StrictModel):
    questions: list[str] = Field(default_factory=list)


def _load_prompt(filename: str) -> str:
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8")


class IntakeInterviewer:
    """Collect clarifying answers and create a guarded RequirementsDoc."""

    def __init__(
        self,
        llm_client: ResilientLLMClient | None = None,
    ) -> None:
        self.llm_client = llm_client or ResilientLLMClient()

    def generate_clarifying_questions(
        self,
        brief: str,
        folder_inventory: str,
    ) -> list[str]:
        response = self.llm_client.chat_structured(
            [
                {"role": "system", "content": _load_prompt("intake_questions.txt")},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "brief": brief,
                            "folder_inventory": folder_inventory,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            schema=ClarifyingQuestions,
            role="generator",
        )
        return [
            question.strip() for question in response.questions if question.strip()
        ][:5]

    def run_intake(
        self,
        brief: str,
        docs_folder: str,
        unattended: bool = False,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], Any] = print,
        prefetched_questions: list[str] | None = None,
    ) -> RequirementsDoc:
        inventory = summarize_folder_inventory(docs_folder)
        document_excerpts = [
            {
                "filename": excerpt["source"],
                "file_type": excerpt["file_type"],
                "truncated": excerpt["truncated"],
                "text": excerpt["text"],
            }
            for excerpt in build_document_excerpts(load_documents(docs_folder))
        ]
        inventory_text = json.dumps(inventory, ensure_ascii=False, indent=2)
        clarifying_qa: list[dict[str, str]] = []

        if not unattended:
            questions = (
                prefetched_questions
                if prefetched_questions is not None
                else self.generate_clarifying_questions(brief, inventory_text)
            )[:5]
            for question in questions:
                output_fn(question)
                answer = input_fn("Answer (press Enter to skip): ")
                if answer.strip():
                    clarifying_qa.append(
                        {"question": question, "answer": answer.strip()}
                    )

        requirements = self.llm_client.chat_structured(
            [
                {
                    "role": "system",
                    "content": _load_prompt("requirements_and_groundability.txt"),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "brief": brief,
                            "folder_inventory": inventory,
                            "document_excerpts": document_excerpts,
                            "clarifying_qa": clarifying_qa,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            schema=RequirementsDoc,
            role="generator",
        )

        must_refuse_topics = list(requirements.must_refuse_topics)
        for gap in requirements.groundability_gaps:
            if gap.description not in must_refuse_topics:
                must_refuse_topics.append(gap.description)
        has_blocking_gap = any(
            gap.severity == "blocking" for gap in requirements.groundability_gaps
        )
        return requirements.model_copy(
            update={
                "brief": brief,
                "clarifying_qa": clarifying_qa,
                "must_refuse_topics": must_refuse_topics,
                "is_groundable": requirements.is_groundable and not has_blocking_gap,
            }
        )
