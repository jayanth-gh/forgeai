from streamlit.testing.v1 import AppTest

import app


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
