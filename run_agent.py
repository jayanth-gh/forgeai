"""Command-line chat runner for declarative ForgeAI agents."""

import argparse
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.text import Text

from src.agent_runner import AgentRuntime
from src.llm_client import ResilientLLMClient
from src.schemas import AgentDefinition


def _display_turn(console: Console, result: dict[str, Any]) -> None:
    sources = ", ".join(result["retrieved_sources"]) or "none"
    tools = ", ".join(result["tools_called"]) or "none"
    answer = result["answer"]
    encoding = getattr(console.file, "encoding", None)
    if encoding:
        answer = answer.encode(encoding, errors="replace").decode(encoding)
    console.print(f"[bold]Retrieved sources:[/bold] {sources}")
    console.print(f"[bold]Tools called:[/bold] {tools}")
    console.print(Panel(Text(answer), title="Answer"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a ForgeAI agent against documents.")
    parser.add_argument("--agent", required=True, help="Path to AgentDefinition JSON")
    parser.add_argument("--docs", required=True, help="Path to the document folder")
    parser.add_argument("--query", help="Ask one question instead of starting chat")
    parser.add_argument(
        "--provider",
        choices=("auto", "gemini", "groq", "ollama"),
        help="LLM backend (defaults to LLM_PROVIDER or automatic key detection)",
    )
    args = parser.parse_args(argv)

    agent_path = Path(args.agent)
    agent_def = AgentDefinition.model_validate_json(agent_path.read_text(encoding="utf-8"))
    if args.provider is None:
        runtime = AgentRuntime(agent_def, args.docs)
    else:
        runtime = AgentRuntime(
            agent_def,
            args.docs,
            llm_client=ResilientLLMClient(provider=args.provider),
        )
    console = Console()
    active_tools = ", ".join(agent_def.tools) or "none"
    console.print(
        Panel(
            f"[bold]{agent_def.name}[/bold]\nActive tools: {active_tools}",
            title="ForgeAI Agent",
        )
    )

    if args.query is not None:
        _display_turn(console, runtime.run_turn(args.query))
        return 0

    history: list[dict[str, str]] = []
    while True:
        query = Prompt.ask("[bold cyan]You[/bold cyan]")
        if query.strip().lower() in {"exit", "quit"}:
            break
        if not query.strip():
            continue
        result = runtime.run_turn(query, history=history)
        _display_turn(console, result)
        history.extend(
            [
                {"role": "user", "content": query},
                {"role": "assistant", "content": result["answer"]},
            ]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
