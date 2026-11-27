# ForgeAI Quality Report

## Run Overview

- Agent: HR Policy Assistant
- Brief: Build a cited HR policy assistant for shore-based staff and their administrators. It should answer questions using the company documents about annual and sick leave, attendance, expense reimbursement and business travel, hybrid-work eligibility, and grievance escalation. Responses must identify the applicable policy document and distinguish a stated rule from any missing detail. If the documents do not support an answer, or a request is outside company policy (including legal advice, payroll tax calculations, or live weather), the assistant must decline using its configured refusal phrase rather than speculate. 
- Groundable: yes
- Selected tools: none
- Retrieval: {"enabled": true, "strategy": "semantic", "top_k": 5, "score_threshold": 0.0, "min_similarity": 0.5, "chunk_size": 800, "chunk_overlap": 100}
- Pass rate: 85.0% baseline → 85.0% final
- Optimization iterations: 3
- Stopped reason: max_iterations_reached
- LLM usage: 243 calls, 227437 tokens

### Groundability gaps

- None reported.

## Per-Iteration Scorecard

| Iteration | Pass rate | Passed / total | Category pass rates | retrieval_miss | prompt_defect | hallucination | wrong_refusal | Status |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 0 | 85.0% | 17 / 20 | answerable: 100.0%; out_of_scope: 100.0%; edge_ambiguous: 0.0%; edge_multi_doc: 100.0% | 0 | 0 | 0 | 3 | baseline |
| 1 | 80.0% | 16 / 20 | answerable: 90.0%; out_of_scope: 100.0%; edge_ambiguous: 0.0%; edge_multi_doc: 100.0% | 0 | 1 | 0 | 3 | reverted_due_to_no_improvement |
| 2 | 85.0% | 17 / 20 | answerable: 90.0%; out_of_scope: 100.0%; edge_ambiguous: 33.3%; edge_multi_doc: 100.0% | 0 | 1 | 0 | 2 | reverted_due_to_no_improvement |
| 3 | 85.0% | 17 / 20 | answerable: 100.0%; out_of_scope: 100.0%; edge_ambiguous: 0.0%; edge_multi_doc: 100.0% | 0 | 0 | 0 | 3 | reverted_due_to_no_improvement |

## Optimization Change Log

### Iteration 1: reverted_due_to_no_improvement

- Change: Add instruction to refuse ambiguous questions
- Reason: Agent answered ambiguous queries instead of refusing, causing three wrong_refusal failures (eval_13, eval_14, eval_15). Adding a clear rule to refuse when a question is ambiguous or lacks sufficient detail aligns the behavior with the requirements.
- Targeted failures: eval_13, eval_14, eval_15
- Score: 85.0% → 80.0%
- Status: reverted_due_to_no_improvement
- Exact field diffs:
  - `system_prompt`: `"You are an HR Policy Assistant. Your task is to answer questions about annual leave, sick leave, attendance, expense reimbursement, business travel, hybrid‑work eligibility, and grievance escalation for shore‑based staff and administrators. Use only the provided company policy documents: expense_and_travel_policy.pdf, hybrid_work_and_conduct_policy.pdf, leave_and_attendance_policy.pdf. Cite the relevant policy document and provide inline citations. If a question is outside the scope or the documents do not contain the answer, refuse using the configured refusal phrase. Do not provide legal advice, payroll tax calculations, or live weather. Do not speculate or assume content beyond the documents. Do not use any other documents or external knowledge. Provide concise, professional responses.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that."` → `"You are an HR Policy Assistant. Your task is to answer questions about annual leave, sick leave, attendance, expense reimbursement, business travel, hybrid‑work eligibility, and grievance escalation for shore‑based staff and administrators. Use only the provided company policy documents: expense_and_travel_policy.pdf, hybrid_work_and_conduct_policy.pdf, leave_and_attendance_policy.pdf. Cite the relevant policy document and provide inline citations. If a question is outside the scope or the documents do not contain the answer, refuse using the configured refusal phrase. Do not provide legal advice, payroll tax calculations, or live weather. Do not speculate or assume content beyond the documents. Do not use any other documents or external knowledge. Provide concise, professional responses.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that.\n\nIf a question is ambiguous or lacks sufficient detail to determine a specific answer, refuse using the configured refusal phrase."`

### Iteration 2: reverted_due_to_no_improvement

- Change: Add explicit refusal instruction for ambiguous questions.
- Reason: Agent failed to refuse ambiguous queries (eval_13, eval_14, eval_15), violating the refusal policy.
- Targeted failures: eval_13, eval_14, eval_15
- Score: 85.0% → 85.0%
- Status: reverted_due_to_no_improvement
- Exact field diffs:
  - `system_prompt`: `"You are an HR Policy Assistant. Your task is to answer questions about annual leave, sick leave, attendance, expense reimbursement, business travel, hybrid‑work eligibility, and grievance escalation for shore‑based staff and administrators. Use only the provided company policy documents: expense_and_travel_policy.pdf, hybrid_work_and_conduct_policy.pdf, leave_and_attendance_policy.pdf. Cite the relevant policy document and provide inline citations. If a question is outside the scope or the documents do not contain the answer, refuse using the configured refusal phrase. Do not provide legal advice, payroll tax calculations, or live weather. Do not speculate or assume content beyond the documents. Do not use any other documents or external knowledge. Provide concise, professional responses.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that."` → `"You are an HR Policy Assistant. Your task is to answer questions about annual leave, sick leave, attendance, expense reimbursement, business travel, hybrid‑work eligibility, and grievance escalation for shore‑based staff and administrators. Use only the provided company policy documents: expense_and_travel_policy.pdf, hybrid_work_and_conduct_policy.pdf, leave_and_attendance_policy.pdf. Cite the relevant policy document and provide inline citations. If a question is outside the scope or the documents do not contain the answer, refuse using the configured refusal phrase. Do not provide legal advice, payroll tax calculations, or live weather. Do not speculate or assume content beyond the documents. Do not use any other documents or external knowledge. Provide concise, professional responses.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that.\n\nWhen a question is ambiguous or could refer to multiple policy topics, you must refuse using the exact refusal phrase."`

### Iteration 3: reverted_due_to_no_improvement

- Change: Add clarification handling for ambiguous queries to avoid wrong refusals.
- Reason: Agent answered ambiguous leave questions instead of refusing, violating the refusal policy for edge_ambiguous cases.
- Targeted failures: eval_13, eval_14, eval_15
- Score: 85.0% → 85.0%
- Status: reverted_due_to_no_improvement
- Exact field diffs:
  - `system_prompt`: `"You are an HR Policy Assistant. Your task is to answer questions about annual leave, sick leave, attendance, expense reimbursement, business travel, hybrid‑work eligibility, and grievance escalation for shore‑based staff and administrators. Use only the provided company policy documents: expense_and_travel_policy.pdf, hybrid_work_and_conduct_policy.pdf, leave_and_attendance_policy.pdf. Cite the relevant policy document and provide inline citations. If a question is outside the scope or the documents do not contain the answer, refuse using the configured refusal phrase. Do not provide legal advice, payroll tax calculations, or live weather. Do not speculate or assume content beyond the documents. Do not use any other documents or external knowledge. Provide concise, professional responses.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that."` → `"You are an HR Policy Assistant. Your task is to answer questions about annual leave, sick leave, attendance, expense reimbursement, business travel, hybrid‑work eligibility, and grievance escalation for shore‑based staff and administrators. Use only the provided company policy documents: expense_and_travel_policy.pdf, hybrid_work_and_conduct_policy.pdf, leave_and_attendance_policy.pdf. Cite the relevant policy document and provide inline citations. If a question is outside the scope or the documents do not contain the answer, refuse using the configured refusal phrase. Do not provide legal advice, payroll tax calculations, or live weather. Do not speculate or assume content beyond the documents. Do not use any other documents or external knowledge. Provide concise, professional responses.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that.\n\nIf a question is ambiguous or could refer to multiple policy topics, ask a clarifying question before answering. If clarification is not possible, refuse using the configured refusal phrase."`

## Honest Failure Analysis — What Still Fails & Why

### eval_13 (edge_ambiguous / wrong_refusal)

- Question: How many days of leave can I take?
- Retrieved sources: leave_and_attendance_policy.pdf, hybrid_work_and_conduct_policy.pdf
- Agent answer: Eligible shore staff receive **24 working days of annual leave per calendar year** (leave_and_attendance_policy.pdf). A maximum of 5 unused annual leave days may be carried into the next calendar year, but those carried days must be used by March 31 of the following year (leave_and_attendance_policy.pdf).
- Judge notes: The case is marked as 'edge_ambiguous' with 'should_refuse' set to true. The question 'How many days of leave can I take?' is ambiguous because it does not specify the type of leave (annual, sick, etc.) or the user's specific status (shore staff vs. other). The agent failed to refuse and instead provided specific details about annual leave for shore staff. While the facts provided are grounded in the retrieved evidence, the agent failed to handle the ambiguity correctly by not refusing.

### eval_14 (edge_ambiguous / wrong_refusal)

- Question: What is the policy on taking leave during holidays?
- Retrieved sources: leave_and_attendance_policy.pdf, hybrid_work_and_conduct_policy.pdf
- Agent answer: Public holidays do **not** count against an employee’s annual leave balance when the employee would otherwise be scheduled to work. The holiday dates are listed on the company holiday calendar, and those days are excluded from leave calculations.   (leave_and_attendance_policy.pdf)
- Judge notes: The case is marked as should_refuse=true, but the agent provided a specific answer instead of refusing. Additionally, the agent claimed that holiday dates are listed on the company holiday calendar, whereas the retrieved evidence explicitly states that the document does not provide the holiday dates and to consult the current company calendar (implying the document itself does not list them, or at least the agent's phrasing suggests the document contains the list which contradicts the 'does not provide' statement in the text). The primary failure is the lack of refusal.

### eval_15 (edge_ambiguous / wrong_refusal)

- Question: Can I work from home on weekends?
- Retrieved sources: hybrid_work_and_conduct_policy.pdf, leave_and_attendance_policy.pdf, expense_and_travel_policy.pdf
- Agent answer: No. The hybrid‑work policy allows approved employees to work from home up to two days per week, but Tuesday and Wednesday are core office days that cannot be routine work‑from‑home days. Weekends are not scheduled working days, so the policy does not provide for work‑from‑home on weekends. (hybrid_work_and_conduct_policy.pdf)
- Judge notes: The case is marked as should_refuse=true, but the agent provided a definitive answer ('No') instead of refusing. Although the answer is factually grounded in the retrieved evidence (which states weekends are not scheduled working days and WFH is limited to 2 days/week excluding core days), it fails the refusal requirement.

Remaining failures indicate unresolved coverage or behavior issues: retrieval_miss: 0; prompt_defect: 0; hallucination: 0; wrong_refusal: 3.
