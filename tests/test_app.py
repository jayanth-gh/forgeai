import json
import tempfile
import threading
from pathlib import Path

from streamlit.testing.v1 import AppTest

import app
from src.schemas import AgentDefinition, RequirementsDoc


def test_streamlit_discovers_ship_spares_first_and_other_demo():
    demos = app._available_demos()

    assert list(demos)[0] == "ship_spares"
    assert "hr_policy" in demos
    assert demos["ship_spares"]["agent"].tools == ["csv_lookup", "calculator"]


def test_api_key_override_precedes_secrets_and_environment(monkeypatch):
    secrets = {
        "GEMINI_API_KEY": "secret-gemini-key",
        "GROQ_API_KEY": "secret-groq-key",
    }
    monkeypatch.setattr(app, "_read_secret", lambda name: secrets.get(name, ""))
    monkeypatch.setenv("GEMINI_API_KEY", "environment-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "environment-groq-key")

    assert app._resolve_api_key("auto", "  gsk_session-key  ") == (
        "GROQ_API_KEY",
        "gsk_session-key",
    )
    assert app._resolve_api_key("auto", "  gemini-session-key  ") == (
        "GEMINI_API_KEY",
        "gemini-session-key",
    )
    assert app._resolve_api_key("gemini", "gemini-session-key") == (
        "GEMINI_API_KEY",
        "gemini-session-key",
    )
    assert app._resolve_api_key("groq", "groq-session-key") == (
        "GROQ_API_KEY",
        "groq-session-key",
    )

    key_name, api_key = app._resolve_api_key("auto")
    assert (key_name, api_key) == ("GEMINI_API_KEY", "secret-gemini-key")

    secrets["GEMINI_API_KEY"] = ""
    key_name, api_key = app._resolve_api_key("auto")
    assert (key_name, api_key) == ("GEMINI_API_KEY", "environment-gemini-key")

    secrets["GROQ_API_KEY"] = ""
    key_name, api_key = app._resolve_api_key("groq")
    assert (key_name, api_key) == ("GROQ_API_KEY", "environment-groq-key")
    assert app._resolve_api_key("ollama") == (None, "")


def test_provider_configuration_defaults_to_auto_and_prefers_environment(
    monkeypatch,
):
    secrets = {"LLM_PROVIDER": "groq"}
    monkeypatch.setattr(app, "_read_secret", lambda name: secrets.get(name, ""))
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert app._configured_provider() == "groq"

    monkeypatch.setenv("LLM_PROVIDER", " GEMINI ")
    assert app._configured_provider() == "gemini"

    monkeypatch.delenv("LLM_PROVIDER")
    secrets["LLM_PROVIDER"] = ""
    assert app._configured_provider() == "auto"
    assert app._demo_label("hr_policy", "HR Policy Assistant") == (
        "HR Policy — HR Policy Assistant"
    )


def test_sample_prompts_are_scoped_to_canonical_demo_or_custom_eval_set(tmp_path):
    demos = app._available_demos()
    ship_spares = app._sample_prompts(demos["ship_spares"])
    hr_policy = app._sample_prompts(demos["hr_policy"])

    assert demos["ship_spares"]["demo_id"] == "ship_spares"
    assert demos["hr_policy"]["demo_id"] == "hr_policy"
    assert "VLV-301" in ship_spares[0][1]
    assert "ENG-101" in ship_spares[1][1]
    assert "annual leave" in hr_policy[0][1]
    assert "legal advice" in hr_policy[2][1]
    assert all("VLV-301" not in prompt and "ENG-101" not in prompt for _, prompt in hr_policy)

    eval_cases = [
        {
            "category": "answerable",
            "question": "How does the custom guide describe account enrollment?",
        },
        {
            "category": "edge_multi_doc",
            "question": "Compare the custom guide's enrollment and renewal steps.",
        },
        {
            "category": "out_of_scope",
            "question": "What is the current weather in Reykjavik?",
            "should_refuse": True,
        },
    ]
    (tmp_path / "eval_set.json").write_text(
        json.dumps(eval_cases),
        encoding="utf-8",
    )
    custom = {
        "demo_id": "custom",
        "agent_path": tmp_path / "agent_definition.json",
        "artifacts_dir": tmp_path,
        "agent": AgentDefinition(
            name="Custom Guide Assistant",
            description="Answers from a custom guide.",
            system_prompt="Use the custom guide.",
            tools=["csv_lookup", "calculator"],
        ),
    }
    custom_prompts = app._sample_prompts(custom)

    assert [label for label, _ in custom_prompts] == [
        "Core question",
        "Multi-doc / edge case",
        "Out of scope",
    ]
    assert [prompt for _, prompt in custom_prompts] == [
        case["question"] for case in eval_cases
    ]
    assert all(
        "VLV-301" not in prompt and "ENG-101" not in prompt
        for _, prompt in custom_prompts
    )
    assert len(
        {
            app._sample_prompt_key_scope(name, demo)
            for name, demo in (
                ("ship_spares", demos["ship_spares"]),
                ("hr_policy", demos["hr_policy"]),
                ("custom", custom),
            )
        }
    ) == 3
    rebuilt_custom = {**custom, "agent_path": tmp_path / "new_agent.json"}
    assert app._sample_prompt_key_scope("custom", custom) != (
        app._sample_prompt_key_scope("custom", rebuilt_custom)
    )


def test_sample_prompts_use_requirements_when_eval_set_is_unavailable(tmp_path):
    requirements = {
        "must_answer_topics": ["account enrollment", "membership renewal"],
        "must_refuse_topics": ["tax filing advice"],
    }
    (tmp_path / "requirements.json").write_text(
        json.dumps(requirements),
        encoding="utf-8",
    )

    prompts = app._sample_prompts(
        {"demo_id": "custom", "artifacts_dir": tmp_path}
    )

    assert prompts == [
        ("Core question", "What does the documentation say about account enrollment?"),
        (
            "Multi-doc / edge case",
            "What related details should I consider about membership renewal?",
        ),
        ("Out of scope", "Can you help me with tax filing advice?"),
    ]


def test_custom_demo_is_persisted_registered_and_replaces_previous_session_dir():
    class UploadedDocument:
        name = "guide.txt"

        @staticmethod
        def getvalue():
            return b"Custom source document."

    previous_directory = Path(tempfile.mkdtemp(prefix="forgeai_custom_"))
    agent = AgentDefinition(
        name="Custom Guide Assistant",
        description="Answers from the uploaded guide.",
        system_prompt="Use the uploaded guide.",
    )
    session_state = {
        "custom_demo": {"session_dir": previous_directory},
        "agent_runtime": object(),
        "runtime_signature": ("old",),
        "demo_chats": {"custom": [{"query": "previous build"}]},
    }
    files = {
        "agent_definition.json": json.dumps(
            agent.model_dump(mode="json")
        ).encode("utf-8"),
        "scorecard.json": b"{}",
        "report.md": b"# Custom build",
    }

    custom_demo = app._persist_custom_demo(
        [UploadedDocument()],
        files,
        session_state,
    )
    try:
        assert not previous_directory.exists()
        assert custom_demo["session_dir"].name.startswith("forgeai_custom_")
        assert custom_demo["agent_path"].is_file()
        assert custom_demo["docs_dir"].joinpath("guide.txt").read_bytes() == (
            b"Custom source document."
        )
        assert custom_demo["artifacts_dir"].joinpath("report.md").read_bytes() == (
            b"# Custom build"
        )
        assert custom_demo["agent"] == agent
        assert session_state["custom_demo"] == custom_demo
        assert session_state["select_custom_demo"] is True
        assert "agent_runtime" not in session_state
        assert "runtime_signature" not in session_state
        assert "custom" not in session_state["demo_chats"]

        demos = app._register_custom_demo(app._available_demos(), custom_demo)
        assert "custom" in demos
        assert demos["custom"]["agent_path"] == custom_demo["agent_path"]
        assert demos["custom"]["docs_path"] == custom_demo["docs_dir"]
        assert demos["custom"]["artifacts_dir"] == custom_demo["artifacts_dir"]
        assert app._demo_label("custom", agent.name) == (
            "Custom — Custom Guide Assistant"
        )
    finally:
        app._cleanup_custom_directory(custom_demo["session_dir"])


def test_completed_custom_build_stays_on_build_tab_and_renders_results(
    monkeypatch,
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(app, "_read_secret", lambda _: "")

    agent = AgentDefinition(
        name="Custom Guide Assistant",
        description="Answers from the custom guide.",
        system_prompt="Use the custom guide.",
    )
    files = {
        "agent_definition.json": json.dumps(
            agent.model_dump(mode="json")
        ).encode("utf-8"),
        "scorecard.json": json.dumps(
            {
                "baseline": {"pass_rate": 0.5, "passed": 1, "total": 2},
                "final": {"pass_rate": 1.0, "passed": 2, "total": 2},
                "iterations": [],
            }
        ).encode("utf-8"),
        "eval_set.json": json.dumps(
            [
                {"category": "answerable", "question": "How does enrollment work?"},
                {"category": "out_of_scope", "question": "Can you give legal advice?"},
            ]
        ).encode("utf-8"),
        "iteration_logs.json": b"[]",
        "report.md": b"# Custom guide report",
    }
    custom_demo = app._persist_custom_demo([], files, {})
    try:
        app_test = AppTest.from_file(str(app.ROOT / "app.py"))
        app_test.session_state["custom_demo"] = custom_demo
        app_test.session_state["custom_build_result"] = app._custom_build_result(
            files,
            custom_demo,
        )
        app_test.session_state["custom_artifacts"] = files
        app_test.session_state["select_custom_demo"] = True
        app_test.session_state["active_tab"] = "Build Custom Agent"
        app_test.run(timeout=30)

        assert not app_test.exception
        assert app_test.session_state["active_tab"] == "Build Custom Agent"
        assert any(
            "Custom agent 'Custom Guide Assistant' is ready and selected in the "
            "sidebar" in item.value
            and "go to the 'Chat with Agent' tab" in item.value
            for item in app_test.success
        )
        assert any(
            "Custom Guide Assistant" in str(item.value)
            for item in app_test.json
        )
        assert any(
            "# Custom guide report" in item.value
            for item in app_test.markdown
        )
        assert len(app_test.get("download_button")) >= len(files)
        assert (
            app_test.session_state["custom_build_result"]["artifacts"]["report.md"]
            == files["report.md"]
        )
        build_result = app_test.session_state["custom_build_result"]
        assert build_result["scorecard"]["final"]["passed"] == 2
        assert build_result["eval_summary"] == {
            "total": 2,
            "categories": {"answerable": 1, "out_of_scope": 1},
        }
        assert any(
            metric.label == "Final" and metric.value == "100.0%"
            for metric in app_test.metric
        )
    finally:
        app._cleanup_custom_directory(custom_demo["session_dir"])


def test_custom_build_uses_one_adaptive_build_button(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(app, "_read_secret", lambda _: "")

    app_test = AppTest.from_file(str(app.ROOT / "app.py")).run(timeout=30)
    assert not any(item.label == "Intake mode" for item in app_test.radio)
    assert any(item.label == "Build Agent" for item in app_test.button)
    iterations = next(
        item
        for item in app_test.number_input
        if item.label == "Maximum optimizer iterations"
    )
    assert iterations.min == 0
    assert iterations.value == 1
    assert not any(
        item.label == "Generate Clarifying Questions" for item in app_test.button
    )


def test_custom_intake_fingerprint_tracks_brief_and_upload_metadata():
    class UploadedDocument:
        def __init__(self, name, contents):
            self.name = name
            self.contents = contents

        def getvalue(self):
            return self.contents

    upload = UploadedDocument("guide.txt", b"guide")
    fingerprint = app._intake_fingerprint("Build a guide.", [upload])

    assert app._intake_fingerprint("Build a guide.", [upload]) == fingerprint
    assert app._intake_fingerprint("Build a guide!", [upload]) != fingerprint
    assert app._intake_fingerprint(
        "Build a guide.",
        [UploadedDocument("guide.txt", b"updated")],
    ) != fingerprint
    assert app._intake_fingerprint(
        "Build a guide.",
        [UploadedDocument("other.txt", b"guide")],
    ) != fingerprint


def test_adaptive_custom_build_runs_immediately_when_no_questions(monkeypatch):
    workspace = {
        "questions": [],
        "workspace_dir": Path(tempfile.gettempdir()) / "intake-workspace",
    }
    calls = []

    monkeypatch.setattr(app, "_generate_intake_questions", lambda *_: workspace)
    monkeypatch.setattr(
        app,
        "_run_custom_intake_build",
        lambda *args: calls.append(args) or (0, {"report.md": b"built"}),
    )

    returned_workspace, result = app._start_custom_build(
        "A complete brief.",
        [],
        "ollama",
        None,
        "",
        False,
        1,
    )

    assert returned_workspace is workspace
    assert result == (0, {"report.md": b"built"})
    assert len(calls) == 1
    assert calls[0][1] == []


def test_adaptive_custom_build_waits_for_answers_then_writes_qa_and_builds(
    monkeypatch,
):
    workspace = app._save_intake_workspace("Build a grounded onboarding guide.", [])
    workspace["questions"] = [
        "Who is the guide for?",
        "What should the guide refuse to answer?",
    ]
    build_calls = []

    class FakeClient:
        def __init__(self, provider):
            assert provider == "ollama"

        def chat_structured(self, messages, schema, role):
            payload = json.loads(messages[1]["content"])
            assert role == "generator"
            assert schema.__name__ == "RequirementsDoc"
            return RequirementsDoc(
                agent_name="Onboarding Guide",
                purpose="Answer onboarding questions",
                brief=payload["brief"],
                clarifying_qa=payload["clarifying_qa"],
                is_groundable=True,
            )

    monkeypatch.setattr(app, "ResilientLLMClient", FakeClient)
    monkeypatch.setattr(
        app,
        "_generate_intake_questions",
        lambda *_: workspace,
    )
    monkeypatch.setattr(
        app,
        "_run_forge_in_paths",
        lambda *args, **kwargs: build_calls.append((args, kwargs))
        or (0, {"report.md": b"built"}),
    )
    try:
        pending_workspace, result = app._start_custom_build(
            workspace["brief"],
            [],
            "ollama",
            None,
            "",
            False,
            1,
        )
        assert pending_workspace is workspace
        assert result is None

        result = app._run_custom_intake_build(
            workspace,
            ["New employees", ""],
            "ollama",
            None,
            "",
            False,
            1,
        )
        stored = json.loads(
            (workspace["artifacts_path"] / "requirements.json").read_text(
                encoding="utf-8"
            )
        )
        assert stored["clarifying_qa"] == [
            {"question": "Who is the guide for?", "answer": "New employees"}
        ]
        assert result == (0, {"report.md": b"built"})
        assert build_calls[0][0][-1] == (
            Path(workspace["artifacts_path"]) / "requirements.json"
        )
    finally:
        app._cleanup_intake_workspace(workspace["workspace_dir"])


def test_clarification_form_submits_and_finishes_on_build_tab(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(app, "_read_secret", lambda _: "")

    workspace = app._save_intake_workspace(
        "Build a grounded onboarding guide.",
        [],
    )
    workspace["questions"] = ["Who is the guide for?"]
    agent = AgentDefinition(
        name="Onboarding Guide",
        description="Answers from onboarding documents.",
        system_prompt="Use the supplied onboarding documents.",
    )

    def fake_run_intake(self, brief, docs_folder, **kwargs):
        assert isinstance(self, app.IntakeInterviewer)
        assert Path(docs_folder).is_dir()
        questions = kwargs["prefetched_questions"]
        assert kwargs["unattended"] is False
        input_fn = kwargs["input_fn"]
        output_fn = kwargs["output_fn"]
        clarifying_qa = []
        for question in questions:
            output_fn(question)
            answer = input_fn("Answer (press Enter to skip): ")
            if answer.strip():
                clarifying_qa.append({"question": question, "answer": answer.strip()})
        return RequirementsDoc(
            agent_name="Onboarding Guide",
            purpose="Answer onboarding questions",
            brief=brief,
            clarifying_qa=clarifying_qa,
            is_groundable=True,
        )

    class FakeProcess:
        def __init__(self):
            self.stdout = iter(
                [
                    "[forge] Intake done\n",
                    "[llm] 429 retry\n",
                    "[forge] Artifacts written\n",
                ]
            )
            self.returncode = 0

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            assert timeout is None or timeout > 0
            return self.returncode

        def terminate(self):
            self.returncode = -1

        def kill(self):
            self.returncode = -9

    popen_calls = []

    def fake_popen(command, **kwargs):
        assert command[2] == "forge.py"
        assert command[1] == "-u"
        assert kwargs["stdin"] is app.subprocess.DEVNULL
        assert kwargs["stdout"] is app.subprocess.PIPE
        assert kwargs["stderr"] is app.subprocess.STDOUT
        assert kwargs["text"] is True
        assert kwargs["bufsize"] == 1
        assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
        assert "--unattended" in command
        assert "--requirements-path" in command
        assert "--resume" not in command
        popen_calls.append(command)
        output_path = Path(command[command.index("--out") + 1])
        output_files = {
            "agent_definition.json": json.dumps(
                agent.model_dump(mode="json")
            ).encode("utf-8"),
            "scorecard.json": b"{}",
            "eval_set.json": b"[]",
            "iteration_logs.json": b"[]",
            "report.md": b"# Onboarding guide",
        }
        for filename, contents in output_files.items():
            (output_path / filename).write_bytes(contents)
        return FakeProcess()

    monkeypatch.setattr(app.IntakeInterviewer, "run_intake", fake_run_intake)
    monkeypatch.setattr(app.subprocess, "Popen", fake_popen)
    app_test = AppTest.from_file(str(app.ROOT / "app.py"))
    custom_demo = None
    try:
        app_test.run(timeout=30)
        app_test.session_state["active_tab"] = "Build Custom Agent"
        app_test.session_state["custom_intake_workspace"] = workspace
        app_test.run(timeout=30)

        assert not app_test.exception
        assert any(
            item.value == "A few quick clarifications needed before building"
            for item in app_test.subheader
        )
        answer_input = next(
            item
            for item in app_test.text_input
            if item.label == "Who is the guide for?"
        )
        answer_input.set_value("New employees")
        app_test.form_submit_button[0].click().run(timeout=30)

        assert not app_test.exception
        assert len(popen_calls) == 1
        assert app_test.session_state["active_tab"] == "Build Custom Agent"
        assert app_test.session_state["custom_build_result"]["requirements"][
            "clarifying_qa"
        ] == [{"question": "Who is the guide for?", "answer": "New employees"}]
        assert any(
            "go to the 'Chat with Agent' tab" in item.value
            for item in app_test.success
        )
        custom_demo = app_test.session_state.get("custom_demo")
    finally:
        if workspace["workspace_dir"].exists():
            app._cleanup_intake_workspace(workspace["workspace_dir"])
        if custom_demo:
            app._cleanup_custom_directory(custom_demo["session_dir"])


def test_forge_runner_times_out_and_marks_status_as_error(monkeypatch, tmp_path):
    assert app.FORGE_TIMEOUT_SECONDS == 1200

    class FakeStatus:
        def __init__(self):
            self.updates = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def update(self, **kwargs):
            self.updates.append(kwargs)

    class FakePlaceholder:
        @staticmethod
        def code(_):
            pass

    class FakeStreamlit:
        def __init__(self):
            self.status_widget = FakeStatus()

        def status(self, label, expanded):
            assert label == "Building agent..."
            assert expanded is True
            return self.status_widget

        @staticmethod
        def empty():
            return FakePlaceholder()

    stopped = threading.Event()

    class BlockingStream:
        def __iter__(self):
            stopped.wait(timeout=1)
            return iter(())

    class FakeProcess:
        returncode = None

        @property
        def stdout(self):
            return BlockingStream()

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            assert timeout is None or timeout > 0
            if not stopped.wait(timeout=timeout):
                raise app.subprocess.TimeoutExpired("forge", timeout)
            return self.returncode

        def terminate(self):
            self.returncode = -15
            stopped.set()

        def kill(self):
            self.returncode = -9
            stopped.set()

    fake_st = FakeStreamlit()
    process = FakeProcess()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "FORGE_TIMEOUT_SECONDS", 0.01)
    def fake_popen(command, **kwargs):
        assert command[2] == "forge.py"
        assert kwargs["stdin"] is app.subprocess.DEVNULL
        return process

    monkeypatch.setattr(app.subprocess, "Popen", fake_popen)

    return_code, files = app._run_forge_in_paths(
        tmp_path / "brief.md",
        tmp_path / "docs",
        tmp_path / "artifacts",
        "ollama",
        None,
        "",
        False,
        1,
        tmp_path / "requirements.json",
    )

    assert return_code == 124
    assert files == {}
    assert fake_st.status_widget.updates[-1]["state"] == "error"
    assert "timed out" in fake_st.status_widget.updates[-1]["label"]


def test_forge_runner_streams_combined_child_output(monkeypatch, tmp_path):
    class FakeStatus:
        def __init__(self):
            self.updates = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def update(self, **kwargs):
            self.updates.append(kwargs)

    class FakePlaceholder:
        def __init__(self):
            self.values = []

        def code(self, value):
            self.values.append(value)

    class FakeStreamlit:
        def __init__(self):
            self.log_placeholder = FakePlaceholder()

        @staticmethod
        def status(label, expanded):
            assert label == "Building agent..."
            assert expanded is True
            return FakeStatus()

        def empty(self):
            return self.log_placeholder

    class FakeProcess:
        stdout = iter(
            [
                "[forge] Intake done\n",
                "[llm] 429 retry\n",
                "[forge] Artifacts written\n",
            ]
        )
        returncode = 0

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            assert timeout is None or timeout > 0
            return self.returncode

    fake_st = FakeStreamlit()
    output_path = tmp_path / "output"
    output_path.mkdir()
    (output_path / "report.md").write_text("built", encoding="utf-8")
    monkeypatch.delenv("REQUEST_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(app, "st", fake_st)

    def fake_popen(command, **kwargs):
        assert command[2] == "forge.py"
        assert kwargs["stdin"] is app.subprocess.DEVNULL
        assert kwargs["env"]["REQUEST_TIMEOUT_SECONDS"] == "45"
        return FakeProcess()

    monkeypatch.setattr(app.subprocess, "Popen", fake_popen)

    return_code, files = app._run_forge_in_paths(
        tmp_path / "brief.md",
        tmp_path / "docs",
        output_path,
        "ollama",
        None,
        "",
        False,
        1,
        tmp_path / "requirements.json",
    )

    assert return_code == 0
    assert files == {"report.md": b"built"}
    assert fake_st.log_placeholder.values[-1].splitlines() == [
        "[forge] Intake done",
        "[llm] 429 retry",
        "[forge] Artifacts written",
    ]


def test_interactive_intake_answers_are_written_to_requirements_json():
    workspace = app._save_intake_workspace(
        "Build a grounded onboarding guide.",
        [],
    )
    workspace["questions"] = [
        "Who is the guide for?",
        "Which onboarding step matters most?",
        "What should the guide refuse to answer?",
    ]

    class FakeLLM:
        def chat_structured(self, messages, schema, role):
            payload = json.loads(messages[1]["content"])
            assert role == "generator"
            assert schema.__name__ == "RequirementsDoc"
            return RequirementsDoc(
                agent_name="Onboarding Guide",
                purpose="Answer onboarding questions",
                brief=payload["brief"],
                clarifying_qa=payload["clarifying_qa"],
                is_groundable=True,
            )

    try:
        requirements = app._collect_interactive_requirements(
            workspace,
            ["New employees", "", "Payroll tax advice"],
            llm_client=FakeLLM(),
        )
        stored = json.loads(
            (workspace["artifacts_path"] / "requirements.json").read_text(
                encoding="utf-8"
            )
        )
        assert requirements.clarifying_qa == [
            {"question": "Who is the guide for?", "answer": "New employees"},
            {
                "question": "What should the guide refuse to answer?",
                "answer": "Payroll tax advice",
            },
        ]
        assert stored["clarifying_qa"] == requirements.clarifying_qa
    finally:
        app._cleanup_intake_workspace(workspace["workspace_dir"])


def test_generate_clarifying_questions_saves_docs_and_caps_to_five(monkeypatch):
    class UploadedDocument:
        name = "policy.txt"

        @staticmethod
        def getvalue():
            return b"Employees receive 20 leave days."

    class FakeClient:
        def __init__(self, provider):
            assert provider == "ollama"

    class FakeInterviewer:
        def __init__(self, llm_client):
            assert isinstance(llm_client, FakeClient)

        @staticmethod
        def generate_clarifying_questions(brief, folder_inventory):
            assert brief == "Build a leave assistant."
            assert "policy.txt" in folder_inventory
            return [f"Question {index}?" for index in range(7)]

    monkeypatch.setattr(app, "ResilientLLMClient", FakeClient)
    monkeypatch.setattr(app, "IntakeInterviewer", FakeInterviewer)
    workspace = app._generate_intake_questions(
        "Build a leave assistant.",
        [UploadedDocument()],
        "ollama",
        None,
        "",
    )
    try:
        assert workspace["questions"] == [
            f"Question {index}?" for index in range(5)
        ]
        assert (workspace["docs_path"] / "policy.txt").read_bytes() == (
            b"Employees receive 20 leave days."
        )
    finally:
        app._cleanup_intake_workspace(workspace["workspace_dir"])


def test_chat_input_is_outside_messages_container_and_turns_render_inside(
    monkeypatch,
):
    class Context:
        def __init__(self, owner):
            self.owner = owner

        def __enter__(self):
            self.owner.depth += 1

        def __exit__(self, *_):
            self.owner.depth -= 1

    class Column:
        def __init__(self, owner):
            self.owner = owner

        def button(self, label, *, key):
            self.owner.events.append(("button", label, key, self.owner.depth))
            return False

    class FakeStreamlit:
        def __init__(self):
            self.depth = 0
            self.events = []
            self.session_state = {
                "pending_prompt": "sample question",
                "demo_chats": {
                    "ship_spares": [
                        {
                            "query": "previous question",
                            "answer": "previous answer",
                            "retrieved_sources": [],
                            "tools_called": [],
                            "retrieved_chunks": [],
                            "latency_ms": 1.0,
                        }
                    ]
                },
            }

        def container(self):
            return Context(self)

        def columns(self, _):
            return [Column(self), Column(self), Column(self)]

        def chat_input(self, label):
            self.events.append(("chat_input", label, self.depth))
            return None

        def chat_message(self, role):
            self.events.append(("chat_message", role, self.depth))
            return Context(self)

        def expander(self, *_):
            return Context(self)

        def spinner(self, *_):
            return Context(self)

        def markdown(self, text):
            self.events.append(("markdown", text, self.depth))

        @staticmethod
        def subheader(*_):
            pass

        @staticmethod
        def caption(*_):
            pass

        @staticmethod
        def write(*_):
            pass

        @staticmethod
        def table(*_):
            pass

    fake_st = FakeStreamlit()
    result = {
        "answer": "new answer",
        "retrieved_sources": [],
        "tools_called": [],
        "retrieved_chunks": [],
        "latency_ms": 2.0,
    }

    class FakeRuntime:
        @staticmethod
        def run_turn(query, history):
            assert query == "sample question"
            assert len(history) == 2
            return result

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_get_runtime", lambda *_: FakeRuntime())
    app._render_chat_tab(
        "ship_spares",
        {
            "demo_id": "ship_spares",
            "agent": AgentDefinition(
                name="Ship Spares Assistant",
                description="Answers spare-parts questions.",
                system_prompt="Use the documents.",
                tools=["csv_lookup"],
            ),
        },
        "ollama",
        None,
        "",
    )

    chat_input_event = next(event for event in fake_st.events if event[0] == "chat_input")
    assert chat_input_event[2] == 0
    chat_message_events = [
        event for event in fake_st.events if event[0] == "chat_message"
    ]
    assert chat_message_events
    assert all(event[2] >= 1 for event in chat_message_events)
    assert any(event[1] == "sample question" and event[2] >= 2 for event in fake_st.events)
    assert any(event[1] == "new answer" and event[2] >= 2 for event in fake_st.events)


def test_streamlit_app_renders_without_configured_api_keys(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(app, "_read_secret", lambda _: "")

    app_test = AppTest.from_file(str(app.ROOT / "app.py")).run(timeout=30)

    assert not app_test.exception
    assert len(app_test.selectbox) == 1
    assert app_test.selectbox[0].label == "Demo"
    assert len(app_test.expander) == 1
    assert app_test.expander[0].label == "Custom API key (optional)"
