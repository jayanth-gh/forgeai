"""Streamlit interface for ForgeAI demos and custom agent builds."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

import streamlit as st
from openai import APIError
from streamlit.errors import StreamlitSecretNotFoundError

from src.agent_runner import AgentRuntime
from src.doc_loader import summarize_folder_inventory
from src.intake import IntakeInterviewer
from src.llm_client import ResilientLLMClient
from src.schemas import AgentDefinition, RequirementsDoc


ROOT = Path(__file__).resolve().parent
DEMOS_DIR = ROOT / "demos"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}
PROVIDERS = ("auto", "gemini", "groq", "ollama")
PROVIDER_KEYS = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}
FORGE_TIMEOUT_SECONDS = 1200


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
    if name == "custom":
        return f"Custom — {agent_name}"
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
            "demo_id": folder.name,
            "folder": folder,
            "agent_path": agent_path,
            "docs_path": docs_path,
            "artifacts_dir": folder / "artifacts",
            "name": agent.name,
            "agent": agent,
        }
    return dict(
        sorted(
            demos.items(),
            key=lambda item: (item[0] != "ship_spares", item[0].casefold()),
        )
    )


def _cleanup_custom_directory(directory: str | Path) -> None:
    custom_directory = Path(directory).resolve()
    if (
        custom_directory.parent != Path(tempfile.gettempdir()).resolve()
        or not custom_directory.name.startswith("forgeai_custom_")
    ):
        raise ValueError("Refusing to remove an unrecognized custom-agent directory")
    if custom_directory.exists():
        shutil.rmtree(custom_directory)


def _persist_custom_demo(
    uploads: list[Any],
    files: dict[str, bytes],
    session_state: Any = None,
) -> dict[str, Any]:
    state = st.session_state if session_state is None else session_state
    agent_contents = files.get("agent_definition.json")
    if agent_contents is None:
        raise ValueError("Successful factory output is missing agent_definition.json")

    session_directory = Path(
        tempfile.mkdtemp(prefix="forgeai_custom_")
    ).resolve()
    docs_directory = session_directory / "docs"
    artifacts_directory = session_directory / "artifacts"
    try:
        docs_directory.mkdir()
        artifacts_directory.mkdir()
        uploaded_names: set[str] = set()
        for upload in uploads:
            filename = Path(upload.name).name
            if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Unsupported document type: {filename}")
            if filename in uploaded_names:
                raise ValueError(f"Duplicate uploaded filename: {filename}")
            uploaded_names.add(filename)
            (docs_directory / filename).write_bytes(upload.getvalue())

        for filename, contents in files.items():
            if Path(filename).name != filename:
                raise ValueError(f"Invalid artifact filename: {filename}")
            (artifacts_directory / filename).write_bytes(contents)

        agent_path = artifacts_directory / "agent_definition.json"
        agent = AgentDefinition.model_validate_json(
            agent_path.read_text(encoding="utf-8")
        )
        previous_demo = state.get("custom_demo")
        if previous_demo:
            _cleanup_custom_directory(previous_demo["session_dir"])
    except (OSError, ValueError):
        _cleanup_custom_directory(session_directory)
        raise

    custom_demo = {
        "session_dir": session_directory,
        "agent_path": agent_path,
        "docs_dir": docs_directory,
        "artifacts_dir": artifacts_directory,
        "agent": agent,
    }
    state["custom_demo"] = custom_demo
    state.pop("agent_runtime", None)
    state.pop("runtime_signature", None)
    demo_chats = state.get("demo_chats")
    if isinstance(demo_chats, dict):
        demo_chats.pop("custom", None)
    state["select_custom_demo"] = True
    return custom_demo


def _register_custom_demo(
    demos: dict[str, dict[str, Any]],
    custom_demo: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    registered = dict(demos)
    if custom_demo is None:
        return registered
    registered["custom"] = {
        "demo_id": "custom",
        "folder": custom_demo["session_dir"],
        "agent_path": custom_demo["agent_path"],
        "docs_path": custom_demo["docs_dir"],
        "artifacts_dir": custom_demo["artifacts_dir"],
        "name": custom_demo["agent"].name,
        "agent": custom_demo["agent"],
        "is_custom": True,
    }
    return dict(
        sorted(
            registered.items(),
            key=lambda item: (
                item[0] != "ship_spares",
                item[0] not in {"ship_spares", "custom"},
                item[0].casefold(),
            ),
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
    demo_id = demo.get("demo_id")
    if demo_id == "ship_spares":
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
    if demo_id == "hr_policy":
        return [
            ("Policy question", "How many annual leave days are provided?"),
            ("Missing detail", "What should I do if a policy detail is not stated?"),
            ("Out of scope", "Can you provide legal advice about my employment rights?"),
        ]

    eval_source = demo.get("eval_set")
    if isinstance(eval_source, (str, Path)):
        eval_path = Path(eval_source)
        if eval_path.is_dir():
            eval_path = eval_path / "eval_set.json"
        try:
            eval_source = json.loads(eval_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            eval_source = None
    elif eval_source is None:
        artifacts_dir = demo.get("artifacts_dir")
        if artifacts_dir is not None:
            try:
                eval_source = json.loads(
                    (Path(artifacts_dir) / "eval_set.json").read_text(
                        encoding="utf-8"
                    )
                )
            except (OSError, ValueError):
                eval_source = None

    if isinstance(eval_source, dict):
        eval_source = eval_source.get("cases", eval_source.get("eval_cases"))
    eval_cases = (
        [case for case in eval_source if isinstance(case, dict)]
        if isinstance(eval_source, list)
        else []
    )

    def case_prompt(case: dict[str, Any]) -> str:
        return str(case.get("question") or case.get("input") or "").strip()

    eval_cases = [case for case in eval_cases if case_prompt(case)]
    if eval_cases:
        answerable = [case for case in eval_cases if case.get("category") == "answerable"]
        edge_cases = [
            case for case in eval_cases if case.get("category") == "edge_multi_doc"
        ]
        if not edge_cases:
            edge_cases = [
                case for case in eval_cases if case.get("category") == "edge_ambiguous"
            ]
        if not edge_cases:
            edge_cases = answerable[1:] or answerable[:1]
        refusal_cases = [
            case
            for case in eval_cases
            if case.get("category") == "out_of_scope" or case.get("should_refuse")
        ]
        core_case = answerable[0] if answerable else eval_cases[0]
        if not edge_cases:
            edge_cases = [
                case
                for case in (answerable[1:] or eval_cases[1:] or eval_cases)
                if case != core_case
            ]
        edge_case = edge_cases[0] if edge_cases else core_case
        if not refusal_cases:
            refusal_cases = [
                case
                for case in reversed(eval_cases)
                if case not in (core_case, edge_case)
            ]
        refusal_case = refusal_cases[0] if refusal_cases else eval_cases[-1]
        return [
            ("Core question", case_prompt(core_case)),
            ("Multi-doc / edge case", case_prompt(edge_case)),
            ("Out of scope", case_prompt(refusal_case)),
        ]

    requirements: dict[str, Any] = {}
    artifacts_dir = demo.get("artifacts_dir")
    if artifacts_dir is not None:
        try:
            requirements = json.loads(
                (Path(artifacts_dir) / "requirements.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            requirements = {}
    answer_topics = requirements.get("must_answer_topics") or ["the documented topic"]
    refuse_topics = requirements.get("must_refuse_topics") or [
        "a topic outside the documented scope"
    ]
    answer_topic = str(answer_topics[0])
    edge_topic = str(answer_topics[1] if len(answer_topics) > 1 else answer_topic)
    refuse_topic = str(refuse_topics[0])
    return [
        ("Core question", f"What does the documentation say about {answer_topic}?"),
        (
            "Multi-doc / edge case",
            f"What related details should I consider about {edge_topic}?",
        ),
        ("Out of scope", f"Can you help me with {refuse_topic}?"),
    ]


def _sample_prompt_key_scope(demo_name: str, demo: dict[str, Any]) -> str:
    scope = str(demo.get("demo_id") or demo_name)
    if scope == "custom":
        scope += ":" + str(demo.get("agent_path") or demo.get("folder") or "")
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()[:16]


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
    prompt_key_scope = _sample_prompt_key_scope(demo_name, demo)
    for index, (label, prompt) in enumerate(_sample_prompts(demo)):
        if columns[index].button(
            label,
            key=f"sample_{prompt_key_scope}_{index}",
        ):
            st.session_state["pending_prompt"] = prompt

    messages_container = st.container()
    histories = st.session_state.setdefault("demo_chats", {})
    history = histories.setdefault(demo_name, [])
    with messages_container:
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

    with messages_container:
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
    artifacts = demo.get("artifacts_dir", demo["folder"] / "artifacts")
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


def _run_forge_in_paths(
    brief_path: Path,
    docs_path: Path,
    output_path: Path,
    provider: str,
    key_name: str | None,
    api_key: str,
    allow_partial: bool,
    max_iterations: int,
    requirements_path: Path,
) -> tuple[int, dict[str, bytes]]:
    effective_provider = _effective_provider(provider, key_name, api_key)
    command = [
        sys.executable,
        "-u",
        "forge.py",
        "--brief",
        str(brief_path),
        "--docs",
        str(docs_path),
        "--out",
        str(output_path),
        "--requirements-path",
        str(requirements_path),
        "--unattended",
        "--max-iterations",
        str(max_iterations),
        "--provider",
        effective_provider,
    ]
    if allow_partial:
        command.append("--allow-partial")

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("REQUEST_TIMEOUT_SECONDS", "45")
    if key_name and api_key:
        env[key_name] = api_key

    with st.status("Building agent...", expanded=True) as status:
        log_placeholder = st.empty()
        log_lines: list[str] = []
        timed_out = threading.Event()
        process: subprocess.Popen[str] | None = None

        def terminate_after_timeout() -> None:
            if process is not None and process.poll() is None:
                timed_out.set()
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()

        timer = threading.Timer(FORGE_TIMEOUT_SECONDS, terminate_after_timeout)
        timer.daemon = True
        try:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                errors="replace",
            )
            timer.start()
            if process.stdout is None:
                raise OSError("Forge process did not provide a stdout stream")
            for line in process.stdout:
                log_lines.append(line.rstrip("\r\n"))
                log_placeholder.code("\n".join(log_lines))
            return_code = process.wait()
        except OSError:
            status.update(label="Build could not be started", state="error")
            raise
        finally:
            timer.cancel()
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

        if timed_out.is_set():
            status.update(
                label=f"Build timed out after {FORGE_TIMEOUT_SECONDS} seconds",
                state="error",
            )
            return 124, {}
        status.update(
            label="Build complete" if return_code == 0 else "Build failed",
            state="complete" if return_code == 0 else "error",
        )
    if return_code not in {0, 2}:
        return return_code, {}

    files = {
        path.name: path.read_bytes()
        for path in sorted(output_path.iterdir())
        if path.is_file()
    }
    return return_code, files


def _cleanup_intake_workspace(workspace: str | Path) -> None:
    directory = Path(workspace).resolve()
    if (
        directory.parent != Path(tempfile.gettempdir()).resolve()
        or not directory.name.startswith("forgeai_intake_")
    ):
        raise ValueError("Refusing to remove an unrecognized intake workspace")
    if directory.exists():
        shutil.rmtree(directory)


def _save_intake_workspace(brief: str, uploads: list[Any]) -> dict[str, Any]:
    workspace = Path(tempfile.mkdtemp(prefix="forgeai_intake_")).resolve()
    docs_path = workspace / "docs"
    artifacts_path = workspace / "artifacts"
    names: set[str] = set()
    try:
        docs_path.mkdir()
        artifacts_path.mkdir()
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
    except (OSError, ValueError):
        _cleanup_intake_workspace(workspace)
        raise
    return {
        "workspace_dir": workspace,
        "docs_path": docs_path,
        "artifacts_path": artifacts_path,
        "brief_path": brief_path,
        "brief": brief,
    }


def _generate_intake_questions(
    brief: str,
    uploads: list[Any],
    provider: str,
    key_name: str | None,
    api_key: str,
) -> dict[str, Any]:
    workspace = _save_intake_workspace(brief, uploads)
    completed = False
    try:
        effective_provider = _effective_provider(provider, key_name, api_key)
        with _temporary_api_key(key_name, api_key):
            client = ResilientLLMClient(provider=effective_provider)
        inventory = json.dumps(
            summarize_folder_inventory(str(workspace["docs_path"])),
            ensure_ascii=False,
            indent=2,
        )
        workspace["questions"] = IntakeInterviewer(
            llm_client=client
        ).generate_clarifying_questions(brief, inventory)[:5]
        completed = True
    finally:
        if not completed:
            _cleanup_intake_workspace(workspace["workspace_dir"])
    return workspace


def _intake_fingerprint(brief: str, uploads: list[Any]) -> str:
    uploaded_files = sorted(
        (Path(upload.name).name, len(upload.getvalue()))
        for upload in uploads
    )
    payload = json.dumps(
        {"brief": brief, "uploads": uploaded_files},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _collect_interactive_requirements(
    workspace: dict[str, Any],
    answers: list[str],
    llm_client: Any = None,
    unattended: bool = False,
) -> RequirementsDoc:
    answer_iterator = iter(answers)
    displayed_questions: list[str] = []

    def read_answer(prompt: str) -> str:
        if not prompt:
            raise ValueError("Intake requested an empty answer prompt")
        return next(answer_iterator, "")

    requirements = IntakeInterviewer(llm_client=llm_client).run_intake(
        workspace["brief"],
        str(workspace["docs_path"]),
        unattended=unattended,
        input_fn=read_answer,
        output_fn=displayed_questions.append,
        prefetched_questions=workspace["questions"],
    )
    if displayed_questions != workspace["questions"][:5]:
        raise ValueError("Intake questions changed while collecting answers")
    requirements_path = Path(workspace["artifacts_path"]) / "requirements.json"
    requirements_path.write_text(
        json.dumps(requirements.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return requirements


def _run_custom_intake_build(
    workspace: dict[str, Any],
    answers: list[str],
    provider: str,
    key_name: str | None,
    api_key: str,
    allow_partial: bool,
    max_iterations: int,
) -> tuple[int, dict[str, bytes]]:
    effective_provider = _effective_provider(provider, key_name, api_key)
    with _temporary_api_key(key_name, api_key):
        client = ResilientLLMClient(provider=effective_provider)
    _collect_interactive_requirements(
        workspace,
        answers,
        llm_client=client,
        unattended=not workspace["questions"],
    )
    return _run_forge_in_paths(
        workspace["brief_path"],
        workspace["docs_path"],
        workspace["artifacts_path"],
        provider,
        key_name,
        api_key,
        allow_partial,
        max_iterations,
        Path(workspace["artifacts_path"]) / "requirements.json",
    )


def _start_custom_build(
    brief: str,
    uploads: list[Any],
    provider: str,
    key_name: str | None,
    api_key: str,
    allow_partial: bool,
    max_iterations: int,
) -> tuple[dict[str, Any], tuple[int, dict[str, bytes]] | None]:
    workspace = _generate_intake_questions(
        brief,
        uploads,
        provider,
        key_name,
        api_key,
    )
    if workspace["questions"]:
        return workspace, None
    try:
        result = _run_custom_intake_build(
            workspace,
            [],
            provider,
            key_name,
            api_key,
            allow_partial,
            max_iterations,
        )
    except (APIError, OSError, ValueError):
        _cleanup_intake_workspace(workspace["workspace_dir"])
        raise
    return workspace, result


def _zip_artifacts(files: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename, contents in files.items():
            archive.writestr(filename, contents)
    return output.getvalue()


def _custom_build_result(
    files: dict[str, bytes],
    custom_demo: dict[str, Any] | None,
) -> dict[str, Any]:
    agent_definition = (
        json.loads(files["agent_definition.json"])
        if "agent_definition.json" in files
        else None
    )
    scorecard = (
        json.loads(files["scorecard.json"])
        if "scorecard.json" in files
        else None
    )
    eval_set = (
        json.loads(files["eval_set.json"])
        if "eval_set.json" in files
        else None
    )
    requirements = (
        json.loads(files["requirements.json"])
        if "requirements.json" in files
        else None
    )
    eval_cases = eval_set if isinstance(eval_set, list) else []
    if isinstance(eval_set, dict):
        eval_cases = eval_set.get("cases", eval_set.get("eval_cases", []))
    category_counts: dict[str, int] = {}
    for case in eval_cases if isinstance(eval_cases, list) else []:
        category = str(case.get("category", "unknown"))
        category_counts[category] = category_counts.get(category, 0) + 1

    artifacts_dir = (
        Path(custom_demo["artifacts_dir"])
        if custom_demo is not None
        else None
    )
    return {
        "agent_name": (agent_definition or {}).get("name", ""),
        "agent_definition": agent_definition,
        "requirements": requirements,
        "scorecard": scorecard,
        "eval_summary": {
            "total": len(eval_cases) if isinstance(eval_cases, list) else 0,
            "categories": category_counts,
        },
        "report": files.get("report.md", b"").decode("utf-8"),
        "artifacts": files,
        "artifact_paths": {
            filename: str(artifacts_dir / filename)
            for filename in files
        }
        if artifacts_dir is not None
        else {},
        "ready": custom_demo is not None,
    }


def _render_custom_tab(
    provider: str,
    key_name: str | None,
    api_key: str,
) -> None:
    build_result = st.session_state.get("custom_build_result")
    if build_result and build_result.get("ready"):
        st.success(
            f"Custom agent '{build_result['agent_name']}' is ready and selected "
            "in the sidebar. Inspect the generated JSON, evaluation report, and "
            "downloads below, or go to the 'Chat with Agent' tab to chat with it."
        )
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
    uploads = uploads or []
    fingerprint = _intake_fingerprint(brief, uploads)
    previous_fingerprint = st.session_state.get("custom_intake_fingerprint")
    if previous_fingerprint is not None and previous_fingerprint != fingerprint:
        previous_workspace = st.session_state.pop("custom_intake_workspace", None)
        if previous_workspace:
            _cleanup_intake_workspace(previous_workspace["workspace_dir"])
    st.session_state["custom_intake_fingerprint"] = fingerprint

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
    if st.button(
        "Build Agent",
        type="primary",
        disabled=not brief.strip() or not uploads,
    ):
        previous_workspace = st.session_state.pop("custom_intake_workspace", None)
        if previous_workspace:
            _cleanup_intake_workspace(previous_workspace["workspace_dir"])
        try:
            with st.spinner("Assessing the brief and preparing the build..."):
                workspace, build_result = _start_custom_build(
                    brief.strip(),
                    uploads,
                    provider,
                    key_name,
                    api_key,
                    allow_partial,
                    int(max_iterations),
                )
            st.session_state["custom_intake_workspace"] = workspace
            if build_result is not None:
                with st.spinner("Running intake and building the agent..."):
                    exit_code, files = build_result
                _finish_custom_build(
                    exit_code,
                    files,
                    uploads,
                    intake_workspace=workspace,
                )
        except (APIError, OSError, ValueError) as error:
            st.error(f"Intake or build failed: {error}")
            return

    workspace = st.session_state.get("custom_intake_workspace")
    if workspace and workspace["questions"]:
        st.subheader("A few quick clarifications needed before building")
        with st.form("custom_intake_answers"):
            answers = [
                st.text_input(
                    question,
                    key=(
                        "custom_intake_answer_"
                        + str(index)
                        + "_"
                        + hashlib.sha256(question.encode("utf-8")).hexdigest()[:12]
                    ),
                    help="Optional — leave blank to use defaults.",
                )
                for index, question in enumerate(workspace["questions"])
            ]
            submit_answers = st.form_submit_button(
                "Continue & Build Agent",
                type="primary",
            )
        if submit_answers:
            try:
                with st.spinner("Running intake and building the agent..."):
                    exit_code, files = _run_custom_intake_build(
                        workspace,
                        answers,
                        provider,
                        key_name,
                        api_key,
                        allow_partial,
                        int(max_iterations),
                    )
            except (APIError, OSError, ValueError) as error:
                st.error(f"Intake or build failed: {error}")
                return
            _finish_custom_build(
                exit_code,
                files,
                uploads,
                intake_workspace=workspace,
            )

    build_result = st.session_state.get("custom_build_result", {})
    files = build_result.get(
        "artifacts",
        st.session_state.get("custom_artifacts", {}),
    )
    if not files:
        return

    requirements = build_result.get("requirements")
    if requirements is not None:
        gaps = [
            gap for gap in requirements.get("groundability_gaps", [])
            if gap.get("severity") == "blocking"
        ]
        if gaps and not requirements.get("is_groundable", True):
            st.error(
                "The agent build is blocked by unsupported requirements. "
                "Enable 'Allow partial generation' and rebuild to continue."
            )
            st.table(
                [
                    {
                        "Gap": gap.get("description", ""),
                        "Suggested resolution": gap.get("suggested_resolution", ""),
                    }
                    for gap in gaps
                ]
            )
        st.subheader("Requirements and clarifying answers")
        st.json(requirements)

    scorecard = build_result.get("scorecard")
    if scorecard:
        st.subheader("Evaluation scorecard")
        _scorecard_rows(scorecard)
    eval_summary = build_result.get("eval_summary", {})
    if eval_summary.get("total"):
        st.subheader("Evaluation set")
        st.table(
            [
                {"Category": category, "Cases": count}
                for category, count in eval_summary["categories"].items()
            ]
        )

    st.download_button(
        "Download all artifacts (.zip)",
        data=_zip_artifacts(files),
        file_name="forgeai-artifacts.zip",
        mime="application/zip",
    )
    if build_result.get("agent_definition") is not None:
        st.subheader("Generated agent definition")
        st.json(build_result["agent_definition"])
    report = build_result.get("report", "")
    if report:
        st.subheader("Factory report")
        st.markdown(report)
    st.subheader("Artifact downloads")
    download_columns = st.columns(3)
    for index, (filename, contents) in enumerate(files.items()):
        download_columns[index % len(download_columns)].download_button(
            filename,
            data=contents,
            file_name=filename,
            key=f"download_{filename}",
        )


def _finish_custom_build(
    exit_code: int,
    files: dict[str, bytes],
    uploads: list[Any],
    intake_workspace: dict[str, Any] | None = None,
) -> None:
    if exit_code == 124:
        st.error(
            f"The factory run timed out after {FORGE_TIMEOUT_SECONDS // 60} minutes."
        )
        return
    if exit_code not in {0, 2} or not files:
        st.error(
            f"The factory exited with status {exit_code}. Check provider "
            "configuration and uploaded documents; secrets are not displayed."
        )
        return
    custom_demo = None
    if exit_code == 0:
        try:
            custom_demo = _persist_custom_demo(uploads, files)
        except (OSError, ValueError):
            st.error(
                "The build completed, but its agent could not be retained for "
                "chat. Check uploaded files and generated artifacts."
            )
            return
    st.session_state["custom_artifacts"] = files
    st.session_state["custom_build_result"] = _custom_build_result(files, custom_demo)
    workspace_to_clean = intake_workspace or st.session_state.get(
        "custom_intake_workspace"
    )
    if workspace_to_clean is not None:
        _cleanup_intake_workspace(workspace_to_clean["workspace_dir"])
        st.session_state.pop("custom_intake_workspace", None)
    if exit_code == 0:
        if st.session_state.get("active_tab") != "Build Custom Agent":
            st.session_state["pending_active_tab"] = "Build Custom Agent"
        st.rerun()
    else:
        st.warning(
            "The factory stopped on a groundability gap; generated requirements "
            "and blocked report are available below."
        )


def main() -> None:
    st.set_page_config(page_title="ForgeAI", page_icon="F", layout="wide")
    st.title("ForgeAI")
    st.caption("Build, evaluate, and chat with document-grounded agents.")

    pending_active_tab = st.session_state.pop("pending_active_tab", None)
    if pending_active_tab:
        st.session_state["active_tab"] = pending_active_tab
    if st.session_state.pop("select_custom_demo", False):
        st.session_state["selected_demo"] = "custom"
    demos = _register_custom_demo(
        _available_demos(),
        st.session_state.get("custom_demo"),
    )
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
        key="selected_demo",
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

    st.session_state.setdefault("active_tab", "Chat with Agent")
    chat_tab, scorecard_tab, custom_tab = st.tabs(
        ["Chat with Agent", "Factory Scorecard & Report", "Build Custom Agent"],
        default="Chat with Agent",
        key="active_tab",
        on_change="rerun",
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
