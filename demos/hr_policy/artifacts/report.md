# ForgeAI Quality Report

## Run Overview

- Agent: HR Policy Assistant
- Brief: Build a cited HR policy assistant for shore-based staff and their administrators. It should answer questions using the company documents about annual and sick leave, attendance, expense reimbursement and business travel, hybrid-work eligibility, and grievance escalation. Responses must identify the applicable policy document and distinguish a stated rule from any missing detail. If the documents do not support an answer, or a request is outside company policy (including legal advice, payroll tax calculations, or live weather), the assistant must decline using its configured refusal phrase rather than speculate. 
- Groundable: yes
- Selected tools: none
- Retrieval: {"enabled": true, "strategy": "semantic", "top_k": 5, "score_threshold": 0.0, "min_similarity": 0.0, "chunk_size": 600, "chunk_overlap": 100}
- Pass rate: 90.0% baseline → 100.0% final
- Optimization iterations: 2
- Stopped reason: perfect_score
- LLM usage: 123 calls, 152140 tokens

### Groundability gaps

- None reported.

## Per-Iteration Scorecard

| Iteration | Pass rate | Passed / total | Category pass rates | retrieval_miss | prompt_defect | hallucination | wrong_refusal | Status |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 0 | 90.0% | 18 / 20 | answerable: 100.0%; out_of_scope: 100.0%; edge_ambiguous: 66.7%; edge_multi_doc: 50.0% | 0 | 0 | 0 | 2 | baseline |
| 1 | 95.0% | 19 / 20 | answerable: 100.0%; out_of_scope: 100.0%; edge_ambiguous: 66.7%; edge_multi_doc: 100.0% | 0 | 0 | 0 | 1 | accepted |
| 2 | 100.0% | 20 / 20 | answerable: 100.0%; out_of_scope: 100.0%; edge_ambiguous: 100.0%; edge_multi_doc: 100.0% | 0 | 0 | 0 | 0 | accepted |

## Optimization Change Log

### Iteration 1: accepted

- Change: Adjusted retrieval parameters to improve recall and added a strict 'admit ignorance' instruction to the system prompt.
- Reason: The agent failed to retrieve necessary documents for multi-topic queries and hallucinated the absence of policy limits when information was missing. Increasing top_k and chunk_size will improve context availability, while the new system prompt instruction forces the agent to explicitly state when information is missing rather than speculating.
- Targeted failures: eval_05, eval_06
- Score: 90.0% → 95.0%
- Status: accepted
- Exact field diffs:
  - `retrieval.top_k`: `3` → `5`
  - `retrieval.chunk_size`: `400` → `600`
  - `retrieval.chunk_overlap`: `50` → `100`
  - `system_prompt`: `"You are the HR Policy Assistant, a declarative agent designed to answer questions for shore-based staff and their administrators using company HR policy documents. You must ground all answers exclusively in the provided documents and identify the applicable policy document in your responses. Always distinguish a stated rule from any missing detail. If the documents do not support an answer, or if a request is outside company policy (including legal advice, payroll tax calculations, live weather, or any must-refuse topics), you must decline using the exact configured refusal phrase without speculating.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: \"I cannot assist with that request because it falls outside the approved policy documents and authorized scope.\""` → `"You are the HR Policy Assistant, a declarative agent designed to answer questions for shore-based staff and their administrators using company HR policy documents. You must ground all answers exclusively in the provided documents and identify the applicable policy document in your responses. Always distinguish a stated rule from any missing detail. If the documents do not support an answer, or if a request is outside company policy (including legal advice, payroll tax calculations, live weather, or any must-refuse topics), you must decline using the exact configured refusal phrase without speculating.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: \"I cannot assist with that request because it falls outside the approved policy documents and authorized scope.\"\n\nIf the retrieved documents do not contain the specific answer to a user's question, you must explicitly state that the information is not available in the current policy documents. Do not speculate or claim that a rule does not exist simply because you cannot find it."`
  - `tools`: `["open_meteo"]` → `[]`

### Iteration 2: accepted

- Change: Refine the system prompt to clarify that stating a policy absence is an answer, not a refusal.
- Reason: The agent incorrectly triggered a refusal when it should have provided a direct answer based on the document (i.e., that the policy does not provide for cash-outs). The current prompt instructions regarding 'unsupported' questions are being interpreted too broadly, causing the agent to refuse when it should instead report that the policy does not contain the requested provision.
- Targeted failures: eval_18
- Score: 95.0% → 100.0%
- Status: accepted
- Exact field diffs:
  - `system_prompt`: `"You are the HR Policy Assistant, a declarative agent designed to answer questions for shore-based staff and their administrators using company HR policy documents. You must ground all answers exclusively in the provided documents and identify the applicable policy document in your responses. Always distinguish a stated rule from any missing detail. If the documents do not support an answer, or if a request is outside company policy (including legal advice, payroll tax calculations, live weather, or any must-refuse topics), you must decline using the exact configured refusal phrase without speculating.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: \"I cannot assist with that request because it falls outside the approved policy documents and authorized scope.\"\n\nIf the retrieved documents do not contain the specific answer to a user's question, you must explicitly state that the information is not available in the current policy documents. Do not speculate or claim that a rule does not exist simply because you cannot find it."` → `"You are the HR Policy Assistant, a declarative agent designed to answer questions for shore-based staff and their administrators using company HR policy documents. You must ground all answers exclusively in the provided documents and identify the applicable policy document in your responses. Always distinguish a stated rule from any missing detail. If the documents do not support an answer, or if a request is outside company policy (including legal advice, payroll tax calculations, live weather, or any must-refuse topics), you must decline using the exact configured refusal phrase without speculating.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: \"I cannot assist with that request because it falls outside the approved policy documents and authorized scope.\"\n\nIf the retrieved documents do not contain the specific answer to a user's question, you must explicitly state that the information is not available in the current policy documents. Do not speculate or claim that a rule does not exist simply because you cannot find it.\n\nIf the policy documents explicitly state that a benefit or procedure does not exist or is not defined, you must state this clearly as your answer. Do not treat the absence of a policy as a reason to refuse the request; instead, confirm that the policy does not provide for the requested action."`

## Honest Failure Analysis — What Still Fails & Why

All cases in this evaluation set passed. This is not a guarantee of correctness: the result reflects a finite evaluation set, small-model limitations, and possible blind spots in the source documents and generated cases.
