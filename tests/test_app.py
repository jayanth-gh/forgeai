import json
import tempfile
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


def test_custom_intake_mode_defaults_interactive_and_can_select_unattended(
    monkeypatch,
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(app, "_read_secret", lambda _: "")

    app_test = AppTest.from_file(str(app.ROOT / "app.py")).run(timeout=30)
    intake_radio = next(item for item in app_test.radio if item.label == "Intake mode")
    assert intake_radio.value == "Interactive (ask up to 5 clarifying questions)"
    assert any(item.label == "Generate Clarifying Questions" for item in app_test.button)

    intake_radio.set_value("Unattended (skip questions)").run(timeout=30)
    assert any(item.label == "Build agent" for item in app_test.button)
    assert not any(
        item.label == "Generate Clarifying Questions" for item in app_test.button
    )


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
