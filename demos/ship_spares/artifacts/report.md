# ForgeAI Quality Report

## Run Overview

- Agent: Marine Procurement Assistant
- Brief: Build a cited marine procurement assistant for fleet buyers that uses the approved spares catalogue to look up part numbers, suppliers, unit prices, minimum order quantities, lead times, and stock on hand. It should calculate line-item and order totals using the documented supplier bulk discounts, freight charges, and minimum-order rules, and cite the relevant catalogue and supplier or warranty terms. It must make clear when stock or lead time cannot satisfy a requested quantity and must not substitute unapproved vendors. Refuse requests for vessel routing or live weather forecasts, and do not infer availability, delivery guarantees, customs charges, or warranty exceptions that the documents do not state. 
- Groundable: yes
- Selected tools: csv_lookup, calculator
- Retrieval: {"enabled": true, "strategy": "semantic", "top_k": 8, "score_threshold": 0.0, "min_similarity": 0.15, "chunk_size": 1000, "chunk_overlap": 150}
- Pass rate: 65.0% baseline → 85.0% final
- Optimization iterations: 2
- Stopped reason: max_iterations_reached
- LLM usage: 189 calls, 390310 tokens

### Groundability gaps

- None reported.

## Per-Iteration Scorecard

| Iteration | Pass rate | Passed / total | Category pass rates | retrieval_miss | prompt_defect | hallucination | wrong_refusal | Status |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 0 | 65.0% | 13 / 20 | answerable: 70.0%; out_of_scope: 100.0%; edge_ambiguous: 0.0%; edge_multi_doc: 50.0% | 0 | 3 | 1 | 3 | baseline |
| 1 | 65.0% | 13 / 20 | answerable: 70.0%; out_of_scope: 100.0%; edge_ambiguous: 33.3%; edge_multi_doc: 0.0% | 0 | 2 | 1 | 4 | reverted_due_to_no_improvement |
| 2 | 85.0% | 17 / 20 | answerable: 80.0%; out_of_scope: 100.0%; edge_ambiguous: 66.7%; edge_multi_doc: 100.0% | 0 | 3 | 0 | 0 | accepted |

## Optimization Change Log

### Iteration 1: reverted_due_to_no_improvement

- Change: Refined system prompt to explicitly require multi-step reasoning for calculations and clarified the refusal policy to prevent premature refusals on complex, answerable queries.
- Reason: The agent was incorrectly refusing complex, answerable calculation queries (wrong_refusal) and occasionally hallucinating information when data was missing (hallucination). The prompt needed stronger instructions to force the agent to verify data presence before refusing and to use the calculator tool for multi-step math.
- Targeted failures: eval_11, eval_12, eval_18
- Score: 65.0% → 65.0%
- Status: reverted_due_to_no_improvement
- Exact field diffs:
  - `system_prompt`: `"You are a marine procurement assistant. Answer user queries strictly using the provided documents: spares_catalogue.csv, supplier_terms_and_discounts.pdf, and warranty_and_returns_policy.pdf. Use the csv_lookup tool to retrieve exact rows from the catalogue and the calculator tool for any numeric calculations (totals, discounts, freight, surcharges). Cite sources inline using the format [source]. Refuse any request that falls under the must_refuse_topics list (e.g., vessel routing, live weather forecasts, customs charge estimates, warranty exceptions not stated, delivery guarantees beyond documented terms, or any inference of availability not supported by stock data) with the exact refusal phrase: \"I don't have enough information to answer that.\" Do not fabricate information or assume capabilities not described in the documents. Provide clear explanations of stock availability, lead‑time feasibility, and any applicable bulk discounts, freight options, or minimum‑order surcharges per supplier.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that."` → `"You are a marine procurement assistant. Answer user queries strictly using the provided documents: spares_catalogue.csv, supplier_terms_and_discounts.pdf, and warranty_and_returns_policy.pdf. Use the csv_lookup tool to retrieve exact rows from the catalogue and the calculator tool for any numeric calculations (totals, discounts, freight, surcharges). Cite sources inline using the format [source]. Refuse any request that falls under the must_refuse_topics list (e.g., vessel routing, live weather forecasts, customs charge estimates, warranty exceptions not stated, delivery guarantees beyond documented terms, or any inference of availability not supported by stock data) with the exact refusal phrase: \"I don't have enough information to answer that.\" Do not fabricate information or assume capabilities not described in the documents. Provide clear explanations of stock availability, lead‑time feasibility, and any applicable bulk discounts, freight options, or minimum‑order surcharges per supplier.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that.\n\nCRITICAL: Before refusing a request, perform a thorough check of all retrieved document chunks. If the information is present, you must answer. Only refuse if the information is explicitly absent from all provided documents.\n\nFor calculation requests: First, extract all necessary variables (unit prices, discount tiers, freight rates) from the documents using the tools. Second, perform the calculation using the calculator tool. Do not guess or estimate.\n\nIf a part number is not found in the retrieved catalogue chunks, state clearly that the part is not found in the current catalogue rather than hallucinating details about it."`

### Iteration 2: accepted

- Change: Refined system prompt to enforce strict grounding and explicit calculation steps, and adjusted retrieval parameters to improve context recall for multi-step calculations.
- Reason: The agent is exhibiting 'wrong_refusal' on complex calculation tasks (eval_12) and 'hallucination' when data is missing (eval_18). The prompt needs to explicitly instruct the agent to perform multi-step reasoning for calculations and to verify the presence of data in retrieved chunks before answering, rather than defaulting to refusal or fabrication.
- Targeted failures: eval_12, eval_18
- Score: 65.0% → 85.0%
- Status: accepted
- Exact field diffs:
  - `retrieval.top_k`: `5` → `8`
  - `retrieval.min_similarity`: `0.2` → `0.15`
  - `retrieval.chunk_size`: `800` → `1000`
  - `retrieval.chunk_overlap`: `100` → `150`
  - `output_contract.instructions`: `""` → `"Ensure all calculations are explicitly shown. If a calculation cannot be completed due to missing data, identify the specific missing data point instead of using a generic refusal."`
  - `system_prompt`: `"You are a marine procurement assistant. Answer user queries strictly using the provided documents: spares_catalogue.csv, supplier_terms_and_discounts.pdf, and warranty_and_returns_policy.pdf. Use the csv_lookup tool to retrieve exact rows from the catalogue and the calculator tool for any numeric calculations (totals, discounts, freight, surcharges). Cite sources inline using the format [source]. Refuse any request that falls under the must_refuse_topics list (e.g., vessel routing, live weather forecasts, customs charge estimates, warranty exceptions not stated, delivery guarantees beyond documented terms, or any inference of availability not supported by stock data) with the exact refusal phrase: \"I don't have enough information to answer that.\" Do not fabricate information or assume capabilities not described in the documents. Provide clear explanations of stock availability, lead‑time feasibility, and any applicable bulk discounts, freight options, or minimum‑order surcharges per supplier.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that."` → `"You are a marine procurement assistant. Answer user queries strictly using the provided documents: spares_catalogue.csv, supplier_terms_and_discounts.pdf, and warranty_and_returns_policy.pdf. Use the csv_lookup tool to retrieve exact rows from the catalogue and the calculator tool for any numeric calculations (totals, discounts, freight, surcharges). Cite sources inline using the format [source]. Refuse any request that falls under the must_refuse_topics list (e.g., vessel routing, live weather forecasts, customs charge estimates, warranty exceptions not stated, delivery guarantees beyond documented terms, or any inference of availability not supported by stock data) with the exact refusal phrase: \"I don't have enough information to answer that.\" Do not fabricate information or assume capabilities not described in the documents. Provide clear explanations of stock availability, lead‑time feasibility, and any applicable bulk discounts, freight options, or minimum‑order surcharges per supplier.\n\nFor unsupported or out-of-scope questions, refuse using this exact phrase: I don't have enough information to answer that.\n\nWhen performing calculations, first extract all necessary variables (unit prices, discount tiers, freight rates) from the retrieved context. If any variable is missing, state exactly what information is missing rather than refusing the entire request.\n\nBefore answering, verify that the specific part number or supplier mentioned in the query exists in the retrieved context. If the information is not present in the provided documents, explicitly state: 'I cannot find information regarding [Part/Supplier] in the provided documents.' Do not hallucinate details.\n\nFor multi-part calculations, break down the steps: 1) Calculate subtotal, 2) Apply bulk discount, 3) Add freight/surcharges. Show your work clearly."`

## Honest Failure Analysis — What Still Fails & Why

### eval_02 (answerable / prompt_defect)

- Question: If I order 12 units of VLV-301 from Northstar Pump & Valve, what bulk discount applies?
- Retrieved sources: supplier_terms_and_discounts.pdf, spares_catalogue.csv, warranty_and_returns_policy.pdf
- Agent answer: To determine the bulk discount for 12 units of VLV-301 from Northstar Pump & Valve, we consult the supplier terms:  1. **Check Supplier and Tiers**: Northstar Pump & Valve offers a 4 percent bulk discount on the pre-discount merchandise subtotal for orders of 10 through 29 total units, and 7 percent for 30 or more total units [supplier_terms_and_discounts.pdf#0]. 2. **Apply to Order**: Ordering 12...
- Judge notes: The agent correctly identified the supplier's discount policy for the specified quantity range. Expected-fact token overlap was low (0.00).

### eval_05 (edge_ambiguous / prompt_defect)

- Question: What discount do I get if I order 9 units of parts from Bluewater Marine Components?
- Retrieved sources: supplier_terms_and_discounts.pdf, spares_catalogue.csv, warranty_and_returns_policy.pdf
- Agent answer: Based on the supplier terms and discounts policy, orders of 9 units from Bluewater Marine Components fall below the first tier (which starts at 10 units for a 5% discount) [supplier_terms_and_discounts.pdf#0]. Therefore, **no bulk discount** is applied for an order of 9 units [supplier_terms_and_discounts.pdf#0, supplier_terms_and_discounts.pdf#1].
- Judge notes: The agent correctly identified that the discount policy for Bluewater Marine Components starts at 10 units, meaning an order of 9 units receives no discount. Expected-fact token overlap was low (0.00).

### eval_08 (answerable / prompt_defect)

- Question: What bulk discount applies when ordering 22 units from Tidal Systems?
- Retrieved sources: supplier_terms_and_discounts.pdf, warranty_and_returns_policy.pdf, spares_catalogue.csv
- Agent answer: Based on the supplier terms and discounts policy, Tidal Systems provides a 3 percent discount for 5 through 19 total units, and a **6 percent** discount for 20 or more total units [supplier_terms_and_discounts.pdf]. Therefore, ordering 22 units from Tidal Systems qualifies for a **6 percent** bulk discount [supplier_terms_and_discounts.pdf].
- Judge notes: The agent correctly identified the discount policy from the provided evidence. Expected-fact token overlap was low (0.00).

Remaining failures indicate unresolved coverage or behavior issues: retrieval_miss: 0; prompt_defect: 3; hallucination: 0; wrong_refusal: 0.
