"""Streamlit interface for ForgeAI demos and custom agent builds."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

import streamlit as st
from openai import APIError
from streamlit.errors import StreamlitSecretNotFoundError

from src.agent_runner import AgentRuntime
from src.llm_client import ResilientLLMClient
from src.schemas import AgentDefinition


ROOT = Path(__file__).resolve().parent
DEMOS_DIR = ROOT / "demos"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}
PROVIDERS = ("auto", "gemini", "groq", "ollama")
PROVIDER_KEYS = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}


def _read_secret(name: str) -> str:
    try:
        value = st.secrets.get(name, "")
    except StreamlitSecretNotFoundError:
        return ""
    return str(value).strip() if value else ""


def _configured_provider() -> str:
    provider = (
        os.environ.get("LLM_PROVIDER")
        or _read_secret("LLM_PROVIDER")
        or "auto"
    ).strip().casefold()
    if provider not in PROVIDERS:
        raise ValueError("LLM_PROVIDER must be auto, gemini, groq, or ollama")
    return provider


def _resolve_api_key(provider: str, override: str = "") -> tuple[str | None, str]:
    if provider == "ollama":
        return None, ""
    override = override.strip()
    if override:
        if provider == "auto":
            key_name = (
                PROVIDER_KEYS["groq"]
                if override.startswith("gsk_")
                else PROVIDER_KEYS["gemini"]
            )
        else:
            key_name = PROVIDER_KEYS[provider]
        return key_name, override

    candidates = (
        (PROVIDER_KEYS["gemini"], PROVIDER_KEYS["groq"])
        if provider == "auto"
        else (PROVIDER_KEYS[provider],)
    )
    for key_name in candidates:
        value = _read_secret(key_name) or os.environ.get(key_name, "").strip()
        if value:
            return key_name, value
    return (candidates[0], "") if candidates else (None, "")


def _effective_provider(provider: str, key_name: str | None, api_key: str) -> str:
    if provider == "auto" and api_key:
        if key_name == PROVIDER_KEYS["groq"]:
            return "groq"
        if key_name == PROVIDER_KEYS["gemini"]:
            return "gemini"
    return provider


def _demo_label(name: str, agent_name: str) -> str:
    display_name = "HR Policy" if name == "hr_policy" else name.replace("_", " ").title()
    return f"{display_name} — {agent_name}"


@contextmanager
def _temporary_api_key(key_name: str | None, api_key: str) -> Generator[None, None, None]:
    if not key_name or not api_key:
        yield
        return
    previous_value = os.environ.get(key_name)
    os.environ[key_name] = api_key
    try:
        yield
    finally:
        if previous_value is None:
            os.environ.pop(key_name, None)
        else:
            os.environ[key_name] = previous_value


def _available_demos() -> dict[str, dict[str, Any]]:
    demos: dict[str, dict[str, Any]] = {}
    for folder in DEMOS_DIR.iterdir():
        agent_path = folder / "artifacts" / "agent_definition.json"
        docs_path = folder / "docs"
        if not folder.is_dir() or not agent_path.is_file() or not docs_path.is_dir():
            continue
        agent = AgentDefinition.model_validate_json(
            agent_path.read_text(encoding="utf-8")
        )
        demos[folder.name] = {
            "folder": folder,
            "agent_path": agent_path,
            "docs_path": docs_path,
            "name": agent.name,
            "agent": agent,
        }
    return dict(
        sorted(
            demos.items(),
            key=lambda item: (item[0] != "ship_spares", item[0].casefold()),
        )
    )


def _get_runtime(
    demo_name: str,
    demo: dict[str, Any],
    provider: str,
    key_name: str | None,
    api_key: str,
) -> AgentRuntime:
    agent_path = demo["agent_path"]
    effective_provider = _effective_provider(provider, key_name, api_key)
    signature = (
        demo_name,
        effective_provider,
        hashlib.sha256(api_key.encode("utf-8")).hexdigest(),
        agent_path.stat().st_mtime_ns,
    )
    if st.session_state.get("runtime_signature") == signature:
        runtime = st.session_state.get("agent_runtime")
        if runtime is not None:
            return runtime

    with _temporary_api_key(key_name, api_key):
        client = ResilientLLMClient(provider=effective_provider)
    runtime = AgentRuntime(
        demo["agent"],
        str(demo["docs_path"]),
        llm_client=client,
    )
    st.session_state["runtime_signature"] = signature
    st.session_state["agent_runtime"] = runtime
    return runtime


def _render_sources(result: dict[str, Any]) -> None:
    with st.expander("Sources & Tool Calls"):
        st.write("Sources")
        st.table([{"Source": source} for source in result["retrieved_sources"]] or [])
        st.write("Tools called")
        st.table([{"Tool": tool} for tool in result["tools_called"]] or [])
        chunks = [
            {
                "Source": chunk["source"],
                "Chunk": chunk["chunk_id"],
                "Score": round(float(chunk["score"]), 3),
                "Excerpt": chunk["text"][:500],
            }
            for chunk in result["retrieved_chunks"]
        ]
        if chunks:
            st.write("Retrieved evidence")
            st.table(chunks)
        st.caption(f"Turn latency: {result['latency_ms']:.0f} ms")


def _sample_prompts(demo: dict[str, Any]) -> list[tuple[str, str]]:
    if {"csv_lookup", "calculator"}.issubset(demo["agent"].tools):
        return [
            (
                "Build a quote",
                "Quote 12 units of VLV-301 from Northstar Pump & Valve. Look up "
                "the unit price and applicable discount, calculate the documented "
                "order total, and cite the catalogue and supplier terms.",
            ),
            (
                "Check availability",
                "For ENG-101, what stock is available and what lead time is listed?",
            ),
            (
                "Out of scope",
                "What is the live weather forecast along my vessel's route tomorrow?",
            ),
        ]
    return [
        ("Policy question", "How many annual leave days are provided?"),
        ("Missing detail", "What should I do if a policy detail is not stated?"),
        ("Out of scope", "Can you provide legal advice about my employment rights?"),
    ]


def _render_chat_tab(
    demo_name: str,
    demo: dict[str, Any],
    provider: str,
    key_name: str | None,
    api_key: str,
) -> None:
    agent = demo["agent"]
    st.subheader(agent.name)
    st.caption("Active tools: " + (", ".join(agent.tools) if agent.tools else "none"))

    columns = st.columns(3)
    for index, (label, prompt) in enumerate(_sample_prompts(demo)):
        if columns[index].button(label, key=f"sample_{demo_name}_{index}"):
            st.session_state["pending_prompt"] = prompt

    histories = st.session_state.setdefault("demo_chats", {})
    history = histories.setdefault(demo_name, [])
    for turn in history:
        with st.chat_message("user"):
            st.markdown(turn["query"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            _render_sources(turn)

    query = st.chat_input("Ask this agent a question")
    pending_query = st.session_state.pop("pending_prompt", None)
    query = pending_query or query
    if not query:
        return

    with st.chat_message("user"):
        st.markdown(query)
    try:
        runtime = _get_runtime(demo_name, demo, provider, key_name, api_key)
        prior_messages = [
            message
            for turn in history
            for message in (
                {"role": "user", "content": turn["query"]},
                {"role": "assistant", "content": turn["answer"]},
            )
        ]
        with st.chat_message("assistant"):
            with st.spinner("Finding evidence and preparing an answer..."):
                result = runtime.run_turn(query, history=prior_messages)
            st.markdown(result["answer"])
            _render_sources(result)
        history.append({"query": query, **result})
    except (APIError, FileNotFoundError, OSError, ValueError):
        st.error(
            "The agent request failed. Check the selected provider, credentials, "
            "model availability, and demo files. Secret values are not displayed."
        )


def _scorecard_rows(scorecard: dict[str, Any]) -> None:
    baseline = scorecard.get("baseline", {})
    final = scorecard.get("final", {})
    if not baseline or not final:
        st.info("No complete scorecard is available for this demo yet.")
        return
    baseline_rate = float(baseline.get("pass_rate", 0))
    final_rate = float(final.get("pass_rate", 0))
    baseline_passed = f"{baseline.get('passed', 0)} / {baseline.get('total', 0)}"
    final_passed = f"{final.get('passed', 0)} / {final.get('total', 0)}"
    metric_columns = st.columns(3)
    metric_columns[0].metric("Baseline", f"{baseline_rate:.1%}", baseline_passed)
    metric_columns[1].metric(
        "Final",
        f"{final_rate:.1%}",
        f"{final_passed} · {final_rate - baseline_rate:+.1%}",
    )
    metric_columns[2].metric(
        "Optimizer iterations",
        str(max(0, len(scorecard.get("iterations", [])) - 1)),
    )


def _render_scorecard_tab(demo: dict[str, Any]) -> None:
    artifacts = demo["folder"] / "artifacts"
    scorecard_path = artifacts / "scorecard.json"
    logs_path = artifacts / "iteration_logs.json"
    report_path = artifacts / "report.md"
    agent_path = artifacts / "agent_definition.json"

    if scorecard_path.is_file():
        scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
        _scorecard_rows(scorecard)
    else:
        st.info("No scorecard has been generated for this demo.")

    if logs_path.is_file():
        logs = json.loads(logs_path.read_text(encoding="utf-8"))
        rows = [
            {
                "Iteration": log.get("iteration"),
                "Score": f"{float(log.get('eval_score', 0)):.1%}",
                "Status": log.get("status", ""),
                "Summary": log.get("change_summary", ""),
                "Targeted failures": ", ".join(log.get("targeted_failures", [])),
            }
            for log in logs
        ]
        st.subheader("Iteration log")
        st.table(rows or [{"Iteration": "No optimizer iterations recorded"}])

    if agent_path.is_file():
        st.subheader("Generated agent definition")
        st.json(json.loads(agent_path.read_text(encoding="utf-8")))

    if report_path.is_file():
        st.subheader("Factory report")
        st.markdown(report_path.read_text(encoding="utf-8"))


def _custom_run(
    brief: str,
    uploads: list[Any],
    provider: str,
    key_name: str | None,
    api_key: str,
    allow_partial: bool,
    max_iterations: int,
) -> tuple[int, dict[str, bytes]]:
    with tempfile.TemporaryDirectory(prefix="forgeai-streamlit-") as temp_root:
        workspace = Path(temp_root)
        docs_path = workspace / "docs"
        docs_path.mkdir()
        names: set[str] = set()
        for upload in uploads:
            filename = Path(upload.name).name
            if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Unsupported document type: {filename}")
            if filename in names:
                raise ValueError(f"Duplicate uploaded filename: {filename}")
            names.add(filename)
            (docs_path / filename).write_bytes(upload.getvalue())

        brief_path = workspace / "brief.md"
        brief_path.write_text(brief, encoding="utf-8")
        output_path = workspace / "artifacts"
        effective_provider = _effective_provider(provider, key_name, api_key)
        command = [
            sys.executable,
            str(ROOT / "forge.py"),
            "--brief",
            str(brief_path),
            "--docs",
            str(docs_path),
            "--out",
            str(output_path),
            "--unattended",
            "--max-iterations",
            str(max_iterations),
            "--provider",
            effective_provider,
        ]
        if allow_partial:
            command.append("--allow-partial")

        env = os.environ.copy()
        if key_name and api_key:
            env[key_name] = api_key
        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=1800,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 124, {}
        if completed.returncode not in {0, 2}:
            return completed.returncode, {}

        files = {
            path.name: path.read_bytes()
            for path in sorted(output_path.iterdir())
            if path.is_file()
        }
        return completed.returncode, files


def _zip_artifacts(files: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename, contents in files.items():
            archive.writestr(filename, contents)
    return output.getvalue()


def _render_custom_tab(
    provider: str,
    key_name: str | None,
    api_key: str,
) -> None:
    st.subheader("Build a custom document-grounded agent")
    brief = st.text_area(
        "Agent brief",
        placeholder="Describe the questions this agent should answer and what it must refuse.",
        height=120,
    )
    uploads = st.file_uploader(
        "Source documents",
        type=["pdf", "txt", "md", "csv"],
        accept_multiple_files=True,
    )
    options = st.columns(2)
    allow_partial = options[0].checkbox(
        "Allow partial generation",
        help="Permit an agent that refuses requirements unsupported by the uploaded documents.",
    )
    max_iterations = options[1].number_input(
        "Maximum optimizer iterations",
        min_value=0,
        max_value=3,
        value=1,
        step=1,
    )
    run_clicked = st.button(
        "Build agent",
        type="primary",
        disabled=not brief.strip() or not uploads,
    )
    if run_clicked:
        try:
            with st.spinner("Running the ForgeAI factory..."):
                exit_code, files = _custom_run(
                    brief.strip(),
                    uploads or [],
                    provider,
                    key_name,
                    api_key,
                    allow_partial,
                    int(max_iterations),
                )
        except ValueError as error:
            st.error(str(error))
            return
        if exit_code == 124:
            st.error("The factory run timed out after 30 minutes.")
            return
        if exit_code != 0 and not files:
            st.error(
                f"The factory exited with status {exit_code}. Check provider "
                "configuration and uploaded documents; secrets are not displayed."
            )
            return
        st.session_state["custom_artifacts"] = files
        if exit_code == 0:
            st.success("Factory run completed.")
        else:
            st.warning(
                "The factory stopped on a groundability gap; generated reports "
                "and available artifacts are ready to inspect."
            )

    files = st.session_state.get("custom_artifacts", {})
    if not files:
        return

    st.download_button(
        "Download all artifacts (.zip)",
        data=_zip_artifacts(files),
        file_name="forgeai-artifacts.zip",
        mime="application/zip",
    )
    if "agent_definition.json" in files:
        st.subheader("Generated agent definition")
        st.json(json.loads(files["agent_definition.json"]))
    if "report.md" in files:
        st.subheader("Factory report")
        st.markdown(files["report.md"].decode("utf-8"))
    st.subheader("Artifact downloads")
    download_columns = st.columns(3)
    for index, (filename, contents) in enumerate(files.items()):
        download_columns[index % len(download_columns)].download_button(
            filename,
            data=contents,
            file_name=filename,
            key=f"download_{filename}",
        )


def main() -> None:
    st.set_page_config(page_title="ForgeAI", page_icon="F", layout="wide")
    st.title("ForgeAI")
    st.caption("Build, evaluate, and chat with document-grounded agents.")

    demos = _available_demos()
    if not demos:
        st.error("No demos with agent artifacts and document folders were found.")
        return

    st.sidebar.header("Workspace")
    try:
        provider = _configured_provider()
    except ValueError as error:
        st.sidebar.error(str(error))
        return
    demo_names = list(demos)
    demo_name = st.sidebar.selectbox(
        "Demo",
        demo_names,
        format_func=lambda value: _demo_label(value, demos[value]["name"]),
    )
    override = ""
    with st.sidebar.expander("Custom API key (optional)", expanded=False):
        if provider == "ollama":
            key_name = None
            api_key = ""
            st.caption("Ollama runs locally and does not require an API key.")
        else:
            override = st.text_input(
                "API key",
                type="password",
                help=(
                    "Entering a key overrides configured secrets or environment "
                    "credentials for this session only. In auto mode, gsk_ keys "
                    "use Groq; other keys use Gemini."
                ),
            )
            key_name, api_key = _resolve_api_key(provider, override)
            if override.strip():
                st.caption(
                    "Entered key overrides configured credentials for this session only."
                )
            elif api_key:
                st.caption(
                    "Configured provider key found. Entering a key overrides it "
                    "for this session only."
                )
            else:
                st.caption(
                    "No configured key found. Enter one above for this session only."
                )

    chat_tab, scorecard_tab, custom_tab = st.tabs(
        ["Chat with Agent", "Factory Scorecard & Report", "Build Custom Agent"]
    )
    with chat_tab:
        _render_chat_tab(
            demo_name,
            demos[demo_name],
            provider,
            key_name,
            api_key,
        )
    with scorecard_tab:
        _render_scorecard_tab(demos[demo_name])
    with custom_tab:
        _render_custom_tab(provider, key_name, api_key)


if __name__ == "__main__":
    main()
