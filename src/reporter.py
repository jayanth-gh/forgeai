"""Build machine-readable scorecards and candid Markdown reports."""

import json
from datetime import datetime, timezone
from typing import Any

from src.schemas import AgentDefinition, EvalCase, RequirementsDoc


FAILURE_CATEGORIES = (
    "retrieval_miss",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
)


def _value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _plain(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _evaluation_fields(evaluation: dict[str, Any]) -> dict[str, Any]:
    return {
        "pass_rate": float(evaluation.get("pass_rate", 0.0)),
        "passed": int(evaluation.get("passed", 0)),
        "total": int(evaluation.get("total", 0)),
        "category_scores": evaluation.get("category_scores", {}),
        "failure_breakdown": evaluation.get("failure_breakdown", {}),
    }


class ReportGenerator:
    """Create scorecard objects, optimization reports, and blocked-run reports."""

    def build_scorecard(
        self,
        opt_result: dict[str, Any],
        requirements: RequirementsDoc,
    ) -> dict[str, Any]:
        final_agent = opt_result["best_agent"]
        baseline_eval = opt_result["baseline_eval"]
        final_eval = opt_result["final_eval"]
        return {
            "run_metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "agent_name": _value(final_agent, "name", requirements.agent_name),
                "brief": requirements.brief,
                "stopped_reason": opt_result["stopped_reason"],
            },
            "groundability": {
                "is_groundable": requirements.is_groundable,
                "gaps": [
                    gap.model_dump(mode="json")
                    for gap in requirements.groundability_gaps
                ],
            },
            "baseline": _evaluation_fields(baseline_eval),
            "iterations": opt_result["iteration_scorecards"],
            "final": _evaluation_fields(final_eval),
            "usage": opt_result["usage"],
        }

    def generate_markdown_report(
        self,
        requirements: RequirementsDoc,
        opt_result: dict[str, Any],
        eval_cases: list[EvalCase],
    ) -> str:
        final_agent: AgentDefinition = opt_result["best_agent"]
        baseline_eval = opt_result["baseline_eval"]
        final_eval = opt_result["final_eval"]
        scorecards = opt_result["iteration_scorecards"]
        logs = opt_result["iteration_logs"]
        usage = opt_result["usage"]
        case_by_id = {case.id: case for case in eval_cases}

        lines = [
            "# ForgeAI Quality Report",
            "",
            "## Run Overview",
            "",
            f"- Agent: {_plain(final_agent.name)}",
            f"- Brief: {_plain(requirements.brief or requirements.purpose)}",
            f"- Groundable: {'yes' if requirements.is_groundable else 'no'}",
            f"- Selected tools: {_plain(', '.join(final_agent.tools) or 'none')}",
            (
                "- Retrieval: "
                + _plain(json.dumps(final_agent.retrieval.model_dump(mode="json")))
            ),
            (
                f"- Pass rate: {baseline_eval['pass_rate']:.1%} baseline → "
                f"{final_eval['pass_rate']:.1%} final"
            ),
            f"- Optimization iterations: {len(logs)}",
            f"- Stopped reason: {_plain(opt_result['stopped_reason'])}",
            (
                f"- LLM usage: {usage.get('total_calls', 0)} calls, "
                f"{usage.get('total_tokens', 0)} tokens"
            ),
            "",
            "### Groundability gaps",
            "",
        ]
        if requirements.groundability_gaps:
            for gap in requirements.groundability_gaps:
                lines.append(
                    f"- **{_plain(gap.severity)}** — {_plain(gap.description)} "
                    f"(resolution: {_plain(gap.suggested_resolution)})"
                )
        else:
            lines.append("- None reported.")

        lines.extend(
            [
                "",
                "## Per-Iteration Scorecard",
                "",
                "| Iteration | Pass rate | Passed / total | Category pass rates | "
                "retrieval_miss | prompt_defect | hallucination | wrong_refusal | Status |",
                "|---:|---:|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for scorecard in scorecards:
            categories = scorecard.get("category_scores", {})
            category_text = "; ".join(
                f"{category}: {categories.get(category, 0.0):.1%}"
                for category in (
                    "answerable",
                    "out_of_scope",
                    "edge_ambiguous",
                    "edge_multi_doc",
                )
            )
            failures = scorecard.get("failure_breakdown", {})
            lines.append(
                f"| {scorecard['iteration']} | {scorecard['pass_rate']:.1%} | "
                f"{scorecard['passed']} / {scorecard['total']} | "
                f"{_plain(category_text)} | "
                f"{failures.get('retrieval_miss', 0)} | "
                f"{failures.get('prompt_defect', 0)} | "
                f"{failures.get('hallucination', 0)} | "
                f"{failures.get('wrong_refusal', 0)} | "
                f"{_plain(scorecard.get('status', ''))} |"
            )

        lines.extend(["", "## Optimization Change Log", ""])
        if not logs:
            lines.append("- No optimization patches were run.")
        for log in logs:
            lines.extend(
                [
                    f"### Iteration {log.iteration}: {_plain(log.status or '')}",
                    "",
                    f"- Change: {_plain(log.change_summary or log.critique)}",
                    f"- Reason: {_plain(log.change_reason or log.critique)}",
                    (
                        f"- Targeted failures: "
                        f"{_plain(', '.join(log.targeted_failures) or 'none specified')}"
                    ),
                    (
                        f"- Score: {log.score_before if log.score_before is not None else 0:.1%} "
                        f"→ {log.score_after if log.score_after is not None else log.eval_score:.1%}"
                    ),
                    f"- Status: {_plain(log.status or 'unknown')}",
                    "- Exact field diffs:",
                ]
            )
            if log.diff:
                lines.extend(
                    f"  - `{_plain(field)}`: "
                    f"`{_plain(json.dumps(change.get('before'), ensure_ascii=False))}` "
                    f"→ `{_plain(json.dumps(change.get('after'), ensure_ascii=False))}`"
                    for field, change in log.diff.items()
                )
            else:
                lines.append("  - No effective field changes.")
            lines.append("")

        failures = [
            result
            for result in final_eval["results"]
            if not _value(result, "passed", False)
        ]
        lines.extend(
            [
                "## Honest Failure Analysis — What Still Fails & Why",
                "",
            ]
        )
        if failures:
            for result in failures:
                eval_id = _value(result, "eval_id", "")
                case = case_by_id.get(eval_id)
                question = _value(result, "question") or (
                    case.question if case else ""
                )
                category = _value(result, "category") or (
                    case.category if case else "unknown"
                )
                answer = str(_value(result, "actual_output", ""))
                answer_excerpt = answer[:400] + ("..." if len(answer) > 400 else "")
                retrieved_sources = _value(result, "retrieved_sources", [])
                failure_category = _value(result, "failure_category") or "unclassified"
                notes = _value(result, "judge_notes") or _value(
                    result,
                    "feedback",
                    "No judge diagnosis was recorded.",
                )
                lines.extend(
                    [
                        f"### {_plain(eval_id)} ({_plain(category)} / "
                        f"{_plain(failure_category)})",
                        "",
                        f"- Question: {_plain(question)}",
                        (
                            "- Retrieved sources: "
                            + _plain(", ".join(retrieved_sources) or "none")
                        ),
                        f"- Agent answer: {_plain(answer_excerpt)}",
                        f"- Judge notes: {_plain(notes)}",
                        "",
                    ]
                )
            remaining = final_eval.get("failure_breakdown", {})
            lines.append(
                "Remaining failures indicate unresolved coverage or behavior issues: "
                + "; ".join(
                    f"{category}: {remaining.get(category, 0)}"
                    for category in FAILURE_CATEGORIES
                )
                + "."
            )
        else:
            lines.extend(
                [
                    "All cases in this evaluation set passed. This is not a guarantee "
                    "of correctness: the result reflects a finite evaluation set, "
                    "small-model limitations, and possible blind spots in the source "
                    "documents and generated cases.",
                ]
            )
        return "\n".join(lines).rstrip() + "\n"

    def generate_blocked_report(self, requirements: RequirementsDoc) -> str:
        lines = [
            "# ForgeAI Run Blocked",
            "",
            f"Agent generation was skipped for **{_plain(requirements.agent_name)}** "
            "because the groundability guard rejected the requested capabilities.",
            "",
            f"- Brief: {_plain(requirements.brief or requirements.purpose)}",
            f"- Groundable: {'yes' if requirements.is_groundable else 'no'}",
            "",
            "## Blocking Groundability Gaps",
            "",
        ]
        blocking_gaps = [
            gap for gap in requirements.groundability_gaps if gap.severity == "blocking"
        ]
        if blocking_gaps:
            for gap in blocking_gaps:
                lines.extend(
                    [
                        f"### {_plain(gap.description)}",
                        "",
                        f"- Evidence: {_plain('; '.join(gap.evidence) or 'Not specified')}",
                        f"- Resolution: {_plain(gap.suggested_resolution)}",
                        "",
                    ]
                )
        else:
            lines.append(
                "No gap was explicitly marked blocking, but `is_groundable` is false."
            )
            lines.append("")
        lines.append("No agent definition was generated.")
        return "\n".join(lines).rstrip() + "\n"
