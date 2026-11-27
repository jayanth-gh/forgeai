"""Critic-driven, regression-guarded agent optimization."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from src.agent_runner import AgentRuntime
from src.doc_loader import load_documents
from src.judge import EvalJudge
from src.llm_client import ResilientLLMClient
from src.schemas import (
    AgentDefinition,
    CriticPatch,
    EvalCase,
    IterationLog,
    RequirementsDoc,
)
from src.tools import TOOL_REGISTRY


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
MAX_OPTIMIZATION_ITERATIONS = 3
RETRIEVAL_FIELDS = {
    "enabled",
    "strategy",
    "top_k",
    "score_threshold",
    "min_similarity",
    "chunk_size",
    "chunk_overlap",
}
OUTPUT_CONTRACT_FIELDS = {
    "format",
    "required_fields",
    "json_schema",
    "instructions",
    "require_citations",
    "refusal_phrase",
    "max_words",
}
CRITIC_PATCH_FIELD_TEMPLATE = """Exact CriticPatch field-name template:
{
  "change_summary": "string",
  "change_reason": "string",
  "targeted_failure_ids": [],
  "retrieval_patch": null,
  "system_prompt_patch": {
    "append_instructions": [],
    "replace_rules": {},
    "refined_system_prompt": null
  },
  "output_contract_patch": null,
  "tools_patch": {"add": [], "remove": []}
}
Use only these exact property names. Do not use "append"; the valid nested key is
"append_instructions". Do not add any fields outside this template."""


def _value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _number(client: Any, attribute: str, counter: str) -> int:
    value = getattr(client, attribute, None)
    if value is not None:
        return int(value)
    counters = getattr(client, "counters", {})
    if isinstance(counters, dict):
        return int(counters.get(counter, 0))
    return 0


def _scorecard(iteration: int, evaluation: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "iteration": iteration,
        "passed": evaluation["passed"],
        "total": evaluation["total"],
        "pass_rate": evaluation["pass_rate"],
        "category_scores": evaluation["category_scores"],
        "failure_breakdown": evaluation["failure_breakdown"],
        **extra,
    }


def _failure_count(evaluation: dict[str, Any], category: str) -> int:
    return int(evaluation.get("failure_breakdown", {}).get(category, 0))


class CriticOptimizer:
    """Apply minimal critic patches and keep only non-regressing agents."""

    def __init__(
        self,
        llm_client: ResilientLLMClient | None = None,
        judge: EvalJudge | None = None,
    ) -> None:
        self.llm_client = llm_client or ResilientLLMClient()
        self.judge = judge or EvalJudge(llm_client=self.llm_client)

    @staticmethod
    def _apply_patch(
        agent: AgentDefinition,
        patch: CriticPatch,
        has_csv: bool,
    ) -> tuple[AgentDefinition, dict[str, dict[str, Any]]]:
        updated = agent.model_copy(deep=True)

        retrieval_values = updated.retrieval.model_dump()
        for field, raw_value in (patch.retrieval_patch or {}).items():
            if field not in RETRIEVAL_FIELDS:
                continue
            if field in {"top_k", "chunk_size", "chunk_overlap"}:
                if isinstance(raw_value, (int, float)):
                    retrieval_values[field] = int(raw_value)
            elif field in {"score_threshold", "min_similarity"}:
                if isinstance(raw_value, (int, float)):
                    retrieval_values[field] = float(raw_value)
                elif field == "min_similarity" and raw_value is None:
                    retrieval_values[field] = None
            elif field == "enabled" and isinstance(raw_value, bool):
                retrieval_values[field] = raw_value
            elif field == "strategy" and raw_value in {
                "semantic",
                "keyword",
                "hybrid",
            }:
                retrieval_values[field] = raw_value

        retrieval_values["top_k"] = min(12, max(1, int(retrieval_values["top_k"])))
        retrieval_values["chunk_size"] = min(
            2000, max(150, int(retrieval_values["chunk_size"]))
        )
        retrieval_values["score_threshold"] = min(
            1.0, max(0.0, float(retrieval_values["score_threshold"]))
        )
        if retrieval_values["min_similarity"] is not None:
            retrieval_values["min_similarity"] = min(
                0.9, max(0.0, float(retrieval_values["min_similarity"]))
            )
        retrieval_values["chunk_overlap"] = min(
            max(0, int(retrieval_values["chunk_overlap"])),
            retrieval_values["chunk_size"] - 1,
        )
        updated.retrieval = updated.retrieval.model_validate(retrieval_values)

        prompt_patch = patch.system_prompt_patch
        if prompt_patch is not None:
            system_prompt = prompt_patch.refined_system_prompt
            if system_prompt is None:
                system_prompt = updated.system_prompt
            for old_rule, new_rule in prompt_patch.replace_rules.items():
                if old_rule:
                    system_prompt = system_prompt.replace(old_rule, new_rule)
            for instruction in prompt_patch.append_instructions:
                instruction = instruction.strip()
                if instruction and instruction not in system_prompt:
                    system_prompt = f"{system_prompt.rstrip()}\n\n{instruction}"
            updated.system_prompt = system_prompt

        if patch.output_contract_patch:
            contract_values = updated.output_contract.model_dump()
            contract_values.update(
                {
                    field: value
                    for field, value in patch.output_contract_patch.items()
                    if field in OUTPUT_CONTRACT_FIELDS
                }
            )
            updated.output_contract = updated.output_contract.model_validate(
                contract_values
            )

        tools_patch = patch.tools_patch
        tools = list(updated.tools)
        if tools_patch is not None:
            removed = set(tools_patch.remove)
            tools = [tool for tool in tools if tool not in removed]
            for tool in tools_patch.add:
                if tool not in tools:
                    tools.append(tool)
        if not has_csv:
            tools = [tool for tool in tools if tool != "csv_lookup"]
        updated.tools = tools
        updated = AgentDefinition.model_validate(updated.model_dump())

        diff: dict[str, dict[str, Any]] = {}
        for section in ("retrieval", "output_contract"):
            before_values = getattr(agent, section).model_dump(mode="json")
            after_values = getattr(updated, section).model_dump(mode="json")
            for field in before_values:
                if before_values[field] != after_values[field]:
                    diff[f"{section}.{field}"] = {
                        "before": before_values[field],
                        "after": after_values[field],
                    }
        for field in ("system_prompt", "tools"):
            before_value = getattr(agent, field)
            after_value = getattr(updated, field)
            if before_value != after_value:
                diff[field] = {
                    "before": before_value,
                    "after": after_value,
                }
        return updated, diff

    @staticmethod
    def _failing_records(
        evaluation: dict[str, Any],
        eval_cases: list[EvalCase],
    ) -> list[dict[str, Any]]:
        cases_by_id = {case.id: case for case in eval_cases}
        records = []
        for result in evaluation["results"]:
            if _value(result, "passed", False):
                continue
            eval_id = _value(result, "eval_id", "")
            case = cases_by_id.get(eval_id)
            records.append(
                {
                    "eval_id": eval_id,
                    "question": _value(result, "question")
                    or (case.question if case else ""),
                    "category": _value(result, "category")
                    or (case.category if case else ""),
                    "agent_answer": _value(result, "actual_output", ""),
                    "retrieved_sources": _value(result, "retrieved_sources", []),
                    "failure_category": _value(result, "failure_category"),
                    "judge_notes": _value(result, "judge_notes")
                    or _value(result, "feedback", ""),
                }
            )
        return records

    def optimize(
        self,
        agent_def: AgentDefinition,
        requirements: RequirementsDoc,
        eval_cases: list[EvalCase],
        docs_folder: str,
        max_iterations: int = 3,
        token_budget: int | None = None,
        on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        max_iterations = min(MAX_OPTIMIZATION_ITERATIONS, max(0, max_iterations))
        total_calls_before = _number(self.llm_client, "call_count", "calls")
        total_tokens_before = _number(
            self.llm_client,
            "total_tokens",
            "tokens",
        )
        baseline_agent = agent_def.model_copy(deep=True)
        baseline_runtime = AgentRuntime(
            baseline_agent,
            docs_folder,
            llm_client=self.llm_client,
        )
        baseline_eval = self.judge.evaluate_suite(eval_cases, baseline_runtime)
        print(
            "[forge] Baseline score: "
            f"{baseline_eval['pass_rate']:.1%} "
            f"({baseline_eval['passed']}/{baseline_eval['total']})",
            file=sys.stderr,
            flush=True,
        )
        best_agent = baseline_agent.model_copy(deep=True)
        best_eval = baseline_eval
        best_score = float(baseline_eval["pass_rate"])
        iteration_scorecards = [_scorecard(0, baseline_eval, status="baseline")]
        iteration_logs: list[IterationLog] = []

        def notify_checkpoint(stopped_reason: str) -> None:
            if on_checkpoint is None:
                return
            on_checkpoint(
                {
                    "baseline_agent": baseline_agent,
                    "best_agent": best_agent,
                    "baseline_eval": baseline_eval,
                    "final_eval": best_eval,
                    "iteration_scorecards": list(iteration_scorecards),
                    "iteration_logs": list(iteration_logs),
                    "stopped_reason": stopped_reason,
                    "usage": {
                        "total_calls": max(
                            0,
                            _number(self.llm_client, "call_count", "calls")
                            - total_calls_before,
                        ),
                        "total_tokens": max(
                            0,
                            _number(self.llm_client, "total_tokens", "tokens")
                            - total_tokens_before,
                        ),
                    },
                }
            )

        notify_checkpoint("in_progress")
        documents = load_documents(docs_folder)
        has_csv = any(document["file_type"] == "csv" for document in documents)
        stopped_reason = "max_iterations_reached"

        if best_score >= 1.0:
            stopped_reason = "perfect_score"
        elif token_budget is not None and _number(
            self.llm_client, "total_tokens", "tokens"
        ) >= token_budget:
            stopped_reason = "token_budget_exceeded"
        else:
            for iteration in range(1, max_iterations + 1):
                if best_score >= 1.0:
                    stopped_reason = "perfect_score"
                    break
                if token_budget is not None and _number(
                    self.llm_client, "total_tokens", "tokens"
                ) >= token_budget:
                    stopped_reason = "token_budget_exceeded"
                    break

                print(
                    f"[forge] Optimizer iteration {iteration}/{max_iterations} "
                    f"before: {best_score:.1%}",
                    file=sys.stderr,
                    flush=True,
                )
                failing_records = self._failing_records(best_eval, eval_cases)
                prompt = (
                    PROMPTS_DIR / "critic_patcher.txt"
                ).read_text(encoding="utf-8")
                file_types = sorted({document["file_type"] for document in documents})
                try:
                    patch = self.llm_client.chat_structured(
                        [
                            {
                                "role": "system",
                                "content": f"{prompt}\n\n{CRITIC_PATCH_FIELD_TEMPLATE}",
                            },
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "current_agent": best_agent.model_dump(mode="json"),
                                        "failure_breakdown": best_eval["failure_breakdown"],
                                        "failing_eval_results": failing_records,
                                        "requirements": requirements.model_dump(mode="json"),
                                        "available_tools": sorted(TOOL_REGISTRY),
                                        "document_file_types": file_types,
                                        "has_csv": has_csv,
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        ],
                        schema=CriticPatch,
                        role="critic",
                    )
                except ValidationError:
                    print(
                        "[forge] CriticPatch validation failed after JSON repairs; "
                        "stopping optimization with the best agent checkpoint.",
                        file=sys.stderr,
                        flush=True,
                    )
                    stopped_reason = "critic_patch_invalid"
                    notify_checkpoint(stopped_reason)
                    break
                candidate, diff = self._apply_patch(best_agent, patch, has_csv)
                candidate_runtime = AgentRuntime(
                    candidate,
                    docs_folder,
                    llm_client=self.llm_client,
                )
                candidate_eval = self.judge.evaluate_suite(
                    eval_cases,
                    candidate_runtime,
                )
                score_before = best_score
                score_after = float(candidate_eval["pass_rate"])
                hallucinations_after = _failure_count(
                    candidate_eval,
                    "hallucination",
                )
                hallucinations_before = _failure_count(best_eval, "hallucination")
                accepted = score_after > best_score or (
                    score_after == best_score
                    and hallucinations_after < hallucinations_before
                )
                status = (
                    "accepted"
                    if accepted
                    else "reverted_due_to_no_improvement"
                )
                print(
                    f"[forge] Optimizer iteration {iteration}/{max_iterations} "
                    f"after: {score_after:.1%} ({status})",
                    file=sys.stderr,
                    flush=True,
                )
                if accepted:
                    best_agent = candidate
                    best_eval = candidate_eval
                    best_score = score_after
                iteration_scorecards.append(
                    _scorecard(
                        iteration,
                        candidate_eval,
                        score_before=score_before,
                        accepted=accepted,
                        status=status,
                    )
                )
                iteration_logs.append(
                    IterationLog(
                        iteration=iteration,
                        agent_version=f"v{iteration}",
                        eval_score=score_after,
                        critique=(
                            patch.change_reason
                            if accepted
                            else (
                                patch.change_reason
                                + " Patch reverted_due_to_no_improvement."
                            )
                        ),
                        changes_made=list(diff) or [patch.change_summary],
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        score_before=score_before,
                        score_after=score_after,
                        targeted_failures=patch.targeted_failure_ids,
                        change_summary=patch.change_summary,
                        change_reason=patch.change_reason,
                        diff=diff,
                        accepted=accepted,
                        status=status,
                    )
                )
                notify_checkpoint("in_progress")
                if best_score >= 1.0:
                    stopped_reason = "perfect_score"
                    break
                if token_budget is not None and _number(
                    self.llm_client, "total_tokens", "tokens"
                ) >= token_budget:
                    stopped_reason = "token_budget_exceeded"
                    break

        return {
            "baseline_agent": baseline_agent,
            "best_agent": best_agent,
            "baseline_eval": baseline_eval,
            "final_eval": best_eval,
            "iteration_scorecards": iteration_scorecards,
            "iteration_logs": iteration_logs,
            "stopped_reason": stopped_reason,
            "usage": {
                "total_calls": max(
                    0,
                    _number(self.llm_client, "call_count", "calls")
                    - total_calls_before,
                ),
                "total_tokens": max(
                    0,
                    _number(self.llm_client, "total_tokens", "tokens")
                    - total_tokens_before,
                ),
            },
        }
