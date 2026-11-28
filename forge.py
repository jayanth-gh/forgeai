"""Autonomous ForgeAI agent factory CLI."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter
from rich.console import Console
from rich.table import Table

from src.agent_generator import AgentGenerator
from src.eval_generator import EvalGenerator
from src.intake import GroundabilityError, IntakeInterviewer
from src.llm_client import ResilientLLMClient
from src.optimizer import CriticOptimizer
from src.reporter import ReportGenerator
from src.schemas import AgentDefinition, EvalCase, RequirementsDoc


def _read_brief(value: str) -> str:
    path = Path(value)
    if path.suffix.lower() in {".txt", ".md"} and path.is_file():
        return path.read_text(encoding="utf-8")
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    serialized = json.dumps(_jsonable(value), ensure_ascii=False, indent=2) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(serialized)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _quote(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'


def _status(message: str) -> None:
    print(f"[forge] {message}", file=sys.stderr, flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build, evaluate, and optimize a grounded ForgeAI agent."
    )
    parser.add_argument(
        "--brief",
        required=True,
        help="Brief text or a path to a .txt/.md brief file",
    )
    parser.add_argument("--docs", required=True, help="Folder containing source documents")
    parser.add_argument("--out", required=True, help="Output directory for factory artifacts")
    parser.add_argument(
        "--unattended",
        action="store_true",
        help="Skip interactive clarifying questions",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Generate an agent that refuses unsupported groundability gaps",
    )
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--eval-cases", type=int, default=20)
    parser.add_argument("--token-budget", type=int)
    parser.add_argument(
        "--provider",
        choices=("auto", "gemini", "groq", "ollama"),
        help="LLM backend (defaults to LLM_PROVIDER or automatic key detection)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing requirements, agent v0, and evaluation artifacts",
    )
    parser.add_argument(
        "--requirements-path",
        type=Path,
        help="Load precomputed requirements from this JSON file instead of running intake",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.eval_cases < 1:
        parser.error("--eval-cases must be at least 1")
    if args.token_budget is not None and args.token_budget < 1:
        parser.error("--token-budget must be at least 1")

    max_iterations = min(3, max(0, args.max_iterations))
    docs_folder = Path(args.docs)
    output_folder = Path(args.out)
    output_folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "requirements": output_folder / "requirements.json",
        "agent_v0": output_folder / "agent_definition_v0.json",
        "eval_set": output_folder / "eval_set.json",
        "agent": output_folder / "agent_definition.json",
        "iteration_logs": output_folder / "iteration_logs.json",
        "scorecard": output_folder / "scorecard.json",
        "report": output_folder / "report.md",
    }

    client = (
        ResilientLLMClient(provider=args.provider)
        if args.provider is not None
        else ResilientLLMClient()
    )
    if args.requirements_path is not None:
        if not args.requirements_path.is_file():
            parser.error(f"Requirements file not found: {args.requirements_path}")
        requirements = RequirementsDoc.model_validate_json(
            args.requirements_path.read_text(encoding="utf-8")
        )
        _status("[intake] Loaded precomputed requirements")
        _write_json(paths["requirements"], requirements)
    elif args.resume and paths["requirements"].is_file():
        requirements = RequirementsDoc.model_validate_json(
            paths["requirements"].read_text(encoding="utf-8")
        )
        _status("[resume] Loaded existing requirements.json")
    else:
        requirements = IntakeInterviewer(llm_client=client).run_intake(
            _read_brief(args.brief),
            str(docs_folder),
            unattended=args.unattended,
        )
        _status("Intake done")
        _write_json(paths["requirements"], requirements)
    reporter = ReportGenerator()

    reuse_agent = args.resume and paths["agent_v0"].is_file()
    try:
        if reuse_agent:
            if not requirements.is_groundable and not args.allow_partial:
                raise GroundabilityError(requirements)
            agent_v0 = AgentDefinition.model_validate_json(
                paths["agent_v0"].read_text(encoding="utf-8")
            )
            _status("[resume] Loaded existing agent_definition_v0.json")
        else:
            agent_v0 = AgentGenerator(llm_client=client).generate(
                requirements,
                str(docs_folder),
                allow_partial=args.allow_partial,
            )
            _write_json(paths["agent_v0"], agent_v0)
    except GroundabilityError as error:
        _write_json(paths["requirements"], error.requirements)
        paths["report"].write_text(
            reporter.generate_blocked_report(error.requirements),
            encoding="utf-8",
        )
        console = Console()
        console.print("[bold red]Agent generation blocked by groundability gaps.[/bold red]")
        for gap in error.requirements.groundability_gaps:
            if gap.severity == "blocking":
                console.print(f"- {gap.description}: {gap.suggested_resolution}")
        console.print(f"Requirements: {paths['requirements']}")
        console.print(f"Report: {paths['report']}")
        return 2

    if not reuse_agent:
        _status("Agent v0 done")
    if args.resume and paths["eval_set"].is_file():
        eval_cases = TypeAdapter(list[EvalCase]).validate_json(
            paths["eval_set"].read_text(encoding="utf-8")
        )
        _status("[resume] Loaded existing eval_set.json")
    else:
        eval_cases = EvalGenerator(llm_client=client).generate(
            requirements,
            str(docs_folder),
            min_cases=args.eval_cases,
        )
        _write_json(paths["eval_set"], eval_cases)
        _status(f"Eval done ({len(eval_cases)} cases)")

    def save_checkpoint(optimization_snapshot: dict[str, Any]) -> None:
        _write_json(paths["agent"], optimization_snapshot["best_agent"])
        _write_json(
            paths["iteration_logs"],
            optimization_snapshot["iteration_logs"],
        )
        _write_json(
            paths["scorecard"],
            reporter.build_scorecard(optimization_snapshot, requirements),
        )
        _status("Checkpoint written (agent, iteration logs, scorecard)")

    optimization = CriticOptimizer(llm_client=client).optimize(
        agent_v0,
        requirements,
        eval_cases,
        str(docs_folder),
        max_iterations=max_iterations,
        token_budget=args.token_budget,
        on_checkpoint=save_checkpoint,
    )

    _write_json(paths["agent"], optimization["best_agent"])
    _write_json(paths["iteration_logs"], optimization["iteration_logs"])
    _write_json(
        paths["scorecard"],
        reporter.build_scorecard(optimization, requirements),
    )
    paths["report"].write_text(
        reporter.generate_markdown_report(
            requirements,
            optimization,
            eval_cases,
        ),
        encoding="utf-8",
    )
    _status("Artifacts written")

    console = Console()
    table = Table(title="ForgeAI Factory Results")
    table.add_column("Metric")
    table.add_column("Baseline")
    table.add_column("Final")
    table.add_row(
        "Pass rate",
        f"{optimization['baseline_eval']['pass_rate']:.1%}",
        f"{optimization['final_eval']['pass_rate']:.1%}",
    )
    table.add_row(
        "Passed / total",
        (
            f"{optimization['baseline_eval']['passed']} / "
            f"{optimization['baseline_eval']['total']}"
        ),
        (
            f"{optimization['final_eval']['passed']} / "
            f"{optimization['final_eval']['total']}"
        ),
    )
    console.print(table)
    console.print("Artifacts:")
    for path in paths.values():
        console.print(f"- {path}")
    run_command = (
        "python run_agent.py --agent "
        + _quote(str(paths["agent"].resolve()))
        + " --docs "
        + _quote(str(docs_folder.resolve()))
    )
    console.print(f"Chat with this agent: {run_command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
