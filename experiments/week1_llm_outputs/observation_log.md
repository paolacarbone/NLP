# Week 1 Observation Log — LLM comparison (v1, 13 Jul 2026)

**Setup:** identical prompt (extraction_prompt_v0.md), one fresh chat per run, full paper attached (PDF; McLauchlin as docx). 6 chatbots × 3 papers = 18 runs.
Papers: McLauchlin 2023 (pilot-scale PCR feedstocks), Khaki 2024 (root causes, "khakhi"), Gobetti 2020 (short-term ESCR).

## Headline results (automated checks)

| Run | Records | Schema valid | Quote verified* | Value in source** |
|---|---|---|---|---|
| chatgpt–mclauchlin | 258 | yes | 100% | 100% |
| claude–mclauchlin | 268 | yes | 97% | 100% |
| deepseek–mclauchlin | 227 | yes | 98% | 100% |
| mistral–mclauchlin | 252 | yes | 100% | 100% |
| perplexity–mclauchlin | 46 | yes | 100% | 100% |
| gemini–mclauchlin | 34 | yes | 100% | 100% |
| claude–khakhi | 49 | yes | 100% | 100% |
| perplexity–khakhi | 33 | yes | 100% | 100% |
| deepseek–khakhi | 17 | yes | 35% | 65% |
| mistral–khakhi | 15 | yes | 87% | 100% |
| chatgpt–khakhi | 14 | yes | 93% | 100% |
| gemini–khakhi | **0 (empty file)** | — | — | — |
| mistral–gobetti | 132 | yes | 33%† | 100% |
| deepseek–gobetti | 113 | yes | 3%† | 100% |
| perplexity–gobetti | 30 | yes | 0%† | 100% |
| chatgpt–gobetti | 17 | yes | 88% | 100% |
| gemini–gobetti | 8 | yes | 50% | 88% |
| claude–gobetti | **0 (empty file)** | — | — | — |

\* evidence_quote found in source text (4-gram shingle match ≥50%).
\** first numeric token of each value found in source (decimal-comma normalised).
† Low quote scores on Gobetti are a **table artifact**, not hallucination — see finding 3.

## Findings

1. **Instruction-following is a solved problem.** All 16 successful runs returned schema-valid JSON with an evidence quote on every record. The schema design works as-is.

2. **Recall (completeness) is the differentiator, and the spread is huge.** Same paper, same prompt: 8 vs 132 records (Gobetti), 34 vs 268 (McLauchlin). ChatGPT, Claude, Mistral and DeepSeek extract exhaustively from tables (row × property expansion); Gemini and Perplexity extract only prose highlights. For our goal (complete datasets), low-recall models are disqualifying regardless of precision.

3. **The evidence-quote rule breaks on tables.** Models quoting table rows produce mangled strings (cells glued together, "..." ellipses, decimal commas), which defeats automatic quote verification. The values themselves ARE in the source — verified independently at ~100%. **Action for prompt v1: for table-derived records, require `location_hint` = "Table N, row X, column Y" and make evidence_quote optional/cell-level for tables.**

4. **Hallucination of values is rare but not zero.** deepseek–khakhi (65% value verification) needs manual inspection — suspect derived/computed values rather than reported ones. gemini–gobetti (88%) similar. Prompt v1 should say explicitly: never compute or derive values.

5. **Reliability failures happen at the platform level.** Two runs produced empty files (claude–gobetti, gemini–khakhi) — re-run to determine whether refusal, crash, or copy-paste loss. Production pipeline must detect and retry empty/invalid outputs.

6. **Table-heavy papers dominate the record counts** (McLauchlin: 200+ records mostly from tables). Confirms the Week 4 plan decision: tables deserve their own extraction track.

## Preliminary model ranking (to confirm with gold standard in Week 2)

Tier 1 (high recall + high verification): **ChatGPT, Claude, Mistral** — Claude/ChatGPT best on prose fidelity; Mistral surprisingly complete on tables.
Tier 2 (high recall, quote noise): **DeepSeek** — extracts a lot, needs its khakhi run inspected.
Tier 3 (low recall): **Gemini, Perplexity** — clean but extract 5–10× fewer records; not fit for completeness-critical extraction as tested.

## Open items

- [ ] Re-run claude–gobetti and gemini–khakhi (empty files)
- [ ] Manually inspect deepseek–khakhi unverified values (derived values?)
- [ ] Cross-model agreement analysis: do Tier 1 models extract the SAME records? (next analysis step)
- [ ] Prompt v1: table citation format; "never derive values" rule
- [ ] Week 2: build gold standard on one of these 3 papers to convert these proxies into true precision/recall
