# ForgeAI Submission Notes

**Deployed app:** [https://forgeai-jayanth.streamlit.app/](https://forgeai-jayanth.streamlit.app/)

## Core requirements and verification

| Requirement | Implementation paths | Focused tests (count) |
|---|---|---|
| 1. Intake | `src/intake.py`; `prompts/intake_questions.txt`; `prompts/requirements_and_groundability.txt` | 6: `tests/test_phase3.py::test_intake_caps_questions_and_collects_interactive_answers`; `tests/test_phase3.py::test_intake_unattended_skips_questions_and_guards_blocking_gap`; `tests/test_phase3.py::test_intake_question_generator_limits_structured_response`; `tests/test_phase3.py::test_intake_question_generator_accepts_no_questions`; `tests/test_phase3.py::test_intake_accepts_empty_clarifying_questions_without_prompting`; `tests/test_phase6.py::test_intake_passes_extracted_document_content_to_groundability_check` |
| 2. Groundability Guard | `src/intake.py`; `src/agent_generator.py` | 3: `tests/test_phase3.py::test_intake_unattended_skips_questions_and_guards_blocking_gap`; `tests/test_phase3.py::test_agent_generator_rejects_ungroundable_requirements`; `tests/test_phase3.py::test_agent_generator_partial_removes_csv_deduplicates_and_loads_in_runtime` |
| 3. Agent Generator | `src/agent_generator.py`; `prompts/agent_generator.txt` | 3: `tests/test_phase3.py::test_agent_generator_partial_removes_csv_deduplicates_and_loads_in_runtime`; `tests/test_phase6.py::test_agent_generator_includes_policy_details_beyond_opening_snippet`; `tests/test_phase6.py::test_agent_generator_adds_tools_required_by_supported_capabilities` |
| 4. Eval Generator | `src/eval_generator.py`; `prompts/eval_generator.txt` | 2: `tests/test_phase4.py::test_eval_generator_deduplicates_filters_sources_and_tops_up`; `tests/test_phase6.py::test_eval_excerpts_are_bounded_and_keep_each_filename` |
| 5. Hardened Judge | `src/judge.py`; `prompts/judge_rubric.txt` | 4: `tests/test_phase4.py::test_judge_deterministic_helpers_detect_refusal_sources_and_numbers`; `tests/test_phase4.py::test_judge_uses_judge_role_and_shuffles_evidence_and_expected_facts`; `tests/test_phase4.py::test_judge_classifies_all_four_failure_categories`; `tests/test_phase4.py::test_judge_evaluate_suite_summarizes_pass_rates_and_failures` |
| 6. Critic-Optimizer Loop | `src/optimizer.py`; `prompts/critic_patcher.txt` | 5: `tests/test_phase5.py::test_optimizer_applies_clamped_targeted_patch_logs_diffs_and_caps_iterations` (baseline/per-iteration checkpoints); `tests/test_phase5.py::test_optimizer_reverts_regression_and_accepts_equal_score_with_fewer_hallucinations`; two parameter cases of `tests/test_phase5.py::test_optimizer_stops_for_perfect_score_or_token_budget`; `tests/test_phase5.py::test_optimizer_stops_cleanly_and_checkpoints_invalid_critic_patch` |
| 7. Honest Reporting | `src/reporter.py` | 2: `tests/test_phase5.py::test_reporter_builds_scorecard_and_lists_every_remaining_failure`; `tests/test_phase5.py::test_reporter_blocked_report_lists_each_blocking_gap_and_perfect_caveat` |
| 8. Generic CLI Runner | `src/agent_runner.py`; `run_agent.py`; `src/llm_client.py` | 7: `tests/test_phase2.py::test_cli_single_query_entrypoint`; `tests/test_phase2.py::test_agent_runtime_limits_tools_and_includes_output_contract`; `tests/test_phase2.py::test_agent_runtime_recovers_from_undeclared_tool_call`; `tests/test_phase2.py::test_chat_with_tools_omits_empty_tool_payload_and_returns_message`; `tests/test_phase6.py::test_run_agent_passes_explicit_provider_to_runtime`; `tests/test_phase6.py::test_agent_tool_argument_error_is_returned_for_model_correction`; `tests/test_phase6.py::test_agent_cli_replaces_unencodable_answer_characters_on_legacy_console` |
| 9. Two Contrasting Demos | `demos/hr_policy/`; `demos/ship_spares/`; `demos/build_demo_docs.py` | 3: `tests/test_phase1.py::test_document_loader_and_inventory`; `tests/test_phase5.py::test_forge_unattended_writes_artifacts_and_agent_loads_in_runtime`; `tests/test_phase6.py::test_forge_resume_reuses_intermediate_artifacts_and_writes_report` |

The table maps focused tests to requirements; some tests cover more than one
requirement. The full suite contains 80 passing tests.

## Verified demo results

| Demo | Baseline | Iteration 1 | Iteration 2 | Final | Tools |
|---|---:|---|---|---:|---|
| Ship-Spares | 65.0% (13/20) | Reverted at 65.0% (`reverted_due_to_no_improvement`) | Accepted at 85.0% (17/20) | 85.0% (17/20) | `csv_lookup`, `calculator` |

The verified Ship-Spares run used Gemini `gemini-3.5-flash-lite` for
generator/agent and `gemini-3.1-flash-lite` for judge/critic.

Both committed demos were run with `--unattended` to make the runs reproducible
and match the unseen-brief review mode. Their `clarifying_qa` arrays are empty
by design. The CLI asks clarifying questions by default unless `--unattended` is
set. Tab 3 checks brief completeness and asks zero to five questions when
high-impact details are missing; complete briefs proceed directly to the build.

## Reviewer commands

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

Gemini mode requires `GEMINI_API_KEY`; Groq mode requires `GROQ_API_KEY`.
Streamlit reads configured secrets before environment variables. Its sidebar
also accepts an optional password-masked key for the current session.

### Gemini

```powershell
.\.venv\Scripts\python.exe forge.py --brief demos\ship_spares\brief.txt --docs demos\ship_spares\docs --out demos\ship_spares\artifacts --unattended --resume --max-iterations 1 --eval-cases 20 --provider gemini
.\.venv\Scripts\python.exe run_agent.py --agent demos\ship_spares\artifacts\agent_definition.json --docs demos\ship_spares\docs --query "Quote 12 units of VLV-301 from Northstar Pump & Valve." --provider gemini
streamlit run app.py
```

### Groq

```powershell
.\.venv\Scripts\python.exe forge.py --brief demos\ship_spares\brief.txt --docs demos\ship_spares\docs --out demos\ship_spares\artifacts --unattended --resume --max-iterations 3 --eval-cases 20 --provider groq
.\.venv\Scripts\python.exe run_agent.py --agent demos\ship_spares\artifacts\agent_definition.json --docs demos\ship_spares\docs --query "Quote 12 units of VLV-301 from Northstar Pump & Valve." --provider groq
streamlit run app.py
```

Ollama mode needs no API key. Run Ollama locally and pull the configured model
(`ollama pull qwen3:4b-instruct`):

```powershell
$env:FALLBACK_MODEL = "qwen3:4b-instruct"
$env:REQUEST_TIMEOUT_SECONDS = "300"
$env:MIN_DELAY_SECONDS = "0"
.\.venv\Scripts\python.exe forge.py --brief demos\ship_spares\brief.txt --docs demos\ship_spares\docs --out demos\ship_spares\artifacts --unattended --resume --max-iterations 3 --eval-cases 20 --provider ollama
.\.venv\Scripts\python.exe run_agent.py --agent demos\ship_spares\artifacts\agent_definition.json --docs demos\ship_spares\docs --query "Quote 12 units of VLV-301 from Northstar Pump & Valve." --provider ollama
streamlit run app.py
```

Choose the provider in the Streamlit sidebar. The UI starts with Ship-Spares and
also lists demos that have complete artifacts.
