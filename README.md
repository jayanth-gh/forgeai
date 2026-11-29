# ForgeAI

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://forgeai-jayanth.streamlit.app/)

**Live Demo:** [Open ForgeAI on Streamlit](https://forgeai-jayanth.streamlit.app/)

ForgeAI builds agents grounded in documents, evaluates them against cases derived
from those documents, and applies up to three rounds of changes while reverting
regressions.

## Architecture

1. **Intake** converts a brief and extracted document evidence into requirements.
   Blocking groundability gaps stop generation unless partial generation is
   enabled.
2. **Agent generation** creates a declarative agent with a minimal set of tools
   and retrieval and output settings.
3. **Evaluation generation** builds answerable, out-of-scope, ambiguous, and
   multi-document cases from the supplied files.
4. **Baseline judging** scores each case with deterministic checks and an
   LLM judge.
5. **Critic optimization** proposes targeted patches for up to three rounds and
   reverts regressions.
6. **Reporting** writes the final agent, evaluation set, iteration logs,
   scorecard, and Markdown report.

The client routes `generator`, `agent`, `judge`, and `critic` requests to
`MODEL_GENERATOR`, `MODEL_AGENT`, `MODEL_JUDGE`, and `MODEL_CRITIC`. Requests use
a finite timeout (`REQUEST_TIMEOUT_SECONDS`, 90 seconds by default). Tab 3 uses
45 seconds when this setting is unset. `MAX_RETRY_SLEEP_SECONDS` caps 429
backoff at 25 seconds by default. Daily quota errors and longer `Retry-After`
values trigger a local Ollama fallback (`FALLBACK_MODEL`).

Both CLIs accept `--provider auto|gemini|groq|ollama`; set `LLM_PROVIDER` in
`.env` to choose a default. `auto` selects Gemini, then Groq, then local Ollama
based on available API keys. Gemini uses `GEMINI_BASE_URL` and role-specific
`GEMINI_MODEL_*` settings. It falls back to Groq when configured, or Ollama
otherwise. Ollama uses `FALLBACK_BASE_URL` and `FALLBACK_MODEL`; optional
`OLLAMA_MODEL_GENERATOR`, `OLLAMA_MODEL_AGENT`, `OLLAMA_MODEL_JUDGE`, and
`OLLAMA_MODEL_CRITIC` variables override models by role.

### Grounding and judge-bias safeguards

Intake checks extracted document excerpts, not only filenames or short inventory
snippets. It records unsupported capabilities as groundability gaps. Blocking
gaps stop normal generation; partial agents are instructed to refuse those
topics.

The judge scores each answer against an atomic factual checklist. It does not
rank answers. Evidence and expected-fact order are shuffled deterministically to
reduce position bias. The separate `judge` model role receives no agent
identity, which reduces self-preference. The rubric ignores style, length, and
polish; deterministic source, citation, refusal, and numeric checks supplement
the model verdict.

## Setup and quickstart

Use Python 3.11 or newer:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set provider and model options in `.env` as needed. Local runs do not require a
Groq API key. The copy command preserves an existing `.env`. See `.env.example`
for settings and defaults.

Run the factory interactively:

```powershell
python forge.py --brief "Answer staff questions from the policy files." --docs .\docs --out .\runs\staff-policy
```

For local runs without an API key, pull the configured model in Ollama. On
slower CPU-only machines, increase the request timeout as needed:

```powershell
$env:FALLBACK_MODEL = "qwen3:4b-instruct"
$env:REQUEST_TIMEOUT_SECONDS = "300"
$env:MIN_DELAY_SECONDS = "0"
python forge.py --brief "Answer staff questions from the policy files." --docs .\docs --out .\runs\staff-policy --provider ollama
```

Use `--resume` to reuse existing `requirements.json`,
`agent_definition_v0.json`, and `eval_set.json` files in the output folder.
Baseline and optimizer evaluations are checkpointed as they finish.

Run it unattended:

```powershell
python forge.py --brief .\demos\hr_policy\brief.txt --docs .\demos\hr_policy\docs --out .\runs\hr-policy --unattended --max-iterations 3 --eval-cases 20
```

Chat with a generated agent for one question:

```powershell
python run_agent.py --agent .\runs\hr-policy\agent_definition.json --docs .\demos\hr_policy\docs --query "How many annual leave days are provided?"
```

Add `--provider ollama` to run a generated agent locally without an API key.
For a CPU-hosted Ollama model, the same `FALLBACK_MODEL` and
`REQUEST_TIMEOUT_SECONDS` settings can be used for longer generations.

Omit `--query` to start an interactive chat session.

## Demonstrations

Rebuild both demo datasets with `python demos\build_demo_docs.py`. Their briefs,
synthesis specifications, source files, and factory artifacts are under
`demos/`.

| Demo | Baseline → final pass rate | Selected tools | Report |
|---|---:|---|---|
| Shore Staff HR Policy | 85% → 85% (17/20) | none | [Run report](demos/hr_policy/artifacts/report.md) |
| Ship-Spares Procurement | 65.0% (13/20) → 85.0% (17/20) | `csv_lookup`, `calculator` | [Run report](demos/ship_spares/artifacts/report.md) |

Ship-Spares iteration 1 was reverted at 65.0%
(`reverted_due_to_no_improvement`). Iteration 2 raised the score to 85.0%. The
verified run used Gemini
`gemini-3.5-flash-lite` for generator/agent and `gemini-3.1-flash-lite` for
judge/critic.

Both committed demos were run with `--unattended` to make the runs reproducible
and match the unseen-brief review mode. Their `clarifying_qa` arrays are empty
by design. In Tab 3, **Build Agent** checks brief completeness and asks zero to
five questions when high-impact details are missing; complete briefs proceed
directly to the build. The CLI asks clarifying questions by default; pass
`--unattended` to skip them.

## Provider quickstarts

Both CLIs accept the provider choices above. Configure Gemini or Groq credentials
in `.env` or Streamlit secrets; Ollama needs no API key. Start the Streamlit UI
with `streamlit run app.py` and choose a provider in the sidebar.

### Gemini

```powershell
python forge.py --brief demos\ship_spares\brief.txt --docs demos\ship_spares\docs --out runs\ship-spares-gemini --unattended --max-iterations 1 --provider gemini
python run_agent.py --agent runs\ship-spares-gemini\agent_definition.json --docs demos\ship_spares\docs --query "Quote 12 units of VLV-301 from Northstar Pump & Valve." --provider gemini
streamlit run app.py
```

### Groq

```powershell
python forge.py --brief demos\ship_spares\brief.txt --docs demos\ship_spares\docs --out runs\ship-spares-groq --unattended --max-iterations 1 --provider groq
python run_agent.py --agent runs\ship-spares-groq\agent_definition.json --docs demos\ship_spares\docs --query "Quote 12 units of VLV-301 from Northstar Pump & Valve." --provider groq
streamlit run app.py
```

### Zero-key Ollama

```powershell
$env:FALLBACK_MODEL = "qwen3:4b-instruct"
$env:REQUEST_TIMEOUT_SECONDS = "300"
$env:MIN_DELAY_SECONDS = "0"
python forge.py --brief demos\ship_spares\brief.txt --docs demos\ship_spares\docs --out runs\ship-spares-ollama --unattended --max-iterations 1 --provider ollama
python run_agent.py --agent runs\ship-spares-ollama\agent_definition.json --docs demos\ship_spares\docs --query "Quote 12 units of VLV-301 from Northstar Pump & Valve." --provider ollama
streamlit run app.py
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
