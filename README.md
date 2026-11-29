# ForgeAI

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://forgeai-jayanth.streamlit.app/)

**Live Demo:** [Open ForgeAI on Streamlit](https://forgeai-jayanth.streamlit.app/)

ForgeAI builds document-grounded agents, evaluates them against source-derived
cases, and applies bounded, regression-checked refinements.

## Architecture

1. **Intake** turns a brief and extracted document evidence into requirements;
   blocking groundability gaps stop generation unless partial generation is
   explicitly allowed.
2. **Agent generation** produces a declarative agent with minimal tools and
   retrieval/output settings.
3. **Evaluation generation** creates answerable, out-of-scope, ambiguous, and
   multi-document cases grounded in the supplied files.
4. **Baseline judging** runs each case and combines deterministic checks with a
   pointwise LLM judge.
5. **Critic optimization** proposes targeted patches for up to three rounds;
   regressions are reverted.
6. **Reporting** writes the final agent, evaluation set, iteration logs,
   scorecard, and candid Markdown report.

The client routes `generator`, `agent`, `judge`, and `critic` requests through
`MODEL_GENERATOR`, `MODEL_AGENT`, `MODEL_JUDGE`, and `MODEL_CRITIC`, respectively.
Requests use a finite timeout (`REQUEST_TIMEOUT_SECONDS`, default 90 seconds);
429 backoff is capped by `MAX_RETRY_SLEEP_SECONDS` (default 25 seconds). Daily
quota errors and longer `Retry-After` values trigger a fast local Ollama
fallback (`FALLBACK_MODEL`).

Provider selection is `--provider auto|gemini|groq|ollama` on both CLIs, or
`LLM_PROVIDER` in `.env`. `auto` prefers Gemini, then Groq, then local Ollama
based on available API keys. Gemini uses `GEMINI_BASE_URL` and role-specific
`GEMINI_MODEL_*` settings; it falls back to Groq when configured, otherwise to
Ollama. Ollama uses `FALLBACK_BASE_URL` and `FALLBACK_MODEL`, with optional
`OLLAMA_MODEL_GENERATOR`, `OLLAMA_MODEL_AGENT`, `OLLAMA_MODEL_JUDGE`, and
`OLLAMA_MODEL_CRITIC` overrides.

### Grounding and judge-bias safeguards

Intake checks extracted document excerpts, not just filenames or short
inventory snippets. It records unsupported capabilities as groundability gaps;
blocking gaps prevent normal agent generation, and partial agents are instructed
to refuse those topics.

The judge evaluates one answer at a time with an atomic factual checklist rather
than ranking answers. Evidence and expected-fact order are deterministically
shuffled to reduce position bias. The judge uses the separate `judge` model role
without agent identity, mitigating self-preference. Its rubric ignores style,
length, and polish, reducing verbosity bias; deterministic source, citation,
refusal, and numeric checks supplement the model verdict.

## Setup and quickstart

Use Python 3.11 or newer:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Configure provider/model settings in `.env` if needed. A Groq API key is
optional when running locally. The copy command leaves an existing `.env`
unchanged. Settings and defaults are listed in `.env.example`.

Run the factory interactively:

```powershell
python forge.py --brief "Answer staff questions from the policy files." --docs .\docs --out .\runs\staff-policy
```

For zero-API-key local execution, ensure the configured model is pulled in
Ollama. For slower CPU-only machines, increase the request timeout as needed:

```powershell
$env:FALLBACK_MODEL = "qwen3:4b-instruct"
$env:REQUEST_TIMEOUT_SECONDS = "300"
$env:MIN_DELAY_SECONDS = "0"
python forge.py --brief "Answer staff questions from the policy files." --docs .\docs --out .\runs\staff-policy --provider ollama
```

Add `--resume` to reuse existing `requirements.json`,
`agent_definition_v0.json`, and `eval_set.json` artifacts in the output folder.
Completed baseline and optimizer evaluations are checkpointed as they finish.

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

Both demo datasets are reproducible with
`python demos\build_demo_docs.py`. Their briefs, synthesis
specifications, source files, and factory artifacts are stored under `demos/`.

| Demo | Baseline → final pass rate | Selected tools | Report |
|---|---:|---|---|
| Shore Staff HR Policy | 85% → 85% (17/20) | none | [Run report](demos/hr_policy/artifacts/report.md) |
| Ship-Spares Procurement | 65.0% (13/20) → 85.0% (17/20) | `csv_lookup`, `calculator` | [Run report](demos/ship_spares/artifacts/report.md) |

Ship-Spares iteration 1 was reverted at 65.0% (`reverted_due_to_no_improvement`);
iteration 2 was accepted at 85.0%. The verified run used Gemini
`gemini-3.5-flash-lite` for generator/agent and `gemini-3.1-flash-lite` for
judge/critic.

Both committed demos (`demos/hr_policy` and `demos/ship_spares`) were run with
`--unattended` for reproducibility and to match the unseen-brief review mode;
their `clarifying_qa` arrays are empty by design. Tab 3 of the Streamlit UI
automatically assesses brief completeness when you select **Build Agent**: it
asks zero to five clarifying questions only when high-impact details are
genuinely missing, and builds immediately when the brief is already complete.
The CLI still uses interactive intake by default; pass `--unattended` to skip
clarifying questions.

## Provider quickstarts

The CLI commands accept the same provider choices. Configure Gemini or Groq
credentials in `.env` (or the Streamlit secrets configuration); Ollama needs no
API key. The Streamlit UI starts with `streamlit run app.py`; select the
provider in its sidebar.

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
