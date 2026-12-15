# Extraction Prompt v1 — with sample metadata (two-layer)

Copy everything below the line into the chatbot, then attach/paste ONE paper (PDF or full text).
Use the same prompt on every model. Save the reply as chatbot-paper.json.

---

You are an information-extraction system for polymer science literature. Work in TWO steps and return ONE JSON object.

## STEP 1 — Build the sample roster (do this first)

List every distinct material sample that is measured in this paper. A "sample" is one specific material (a commercial grade, a virgin reference, a lab blend, a numbered recyclate, etc.) — not the polymer in general. For each sample, fill in as much of the following as the paper states. If something is not stated, write "not_reported" — never guess or infer.

- sample_name — the exact label the paper uses (e.g. "R-HDPE 8", "PE100 + 5% R-LDPE", "rPE-A")
- polymer_type — base polymer (e.g. HDPE, PP, LDPE)
- source — virgin / post-consumer recyclate / blend / commercial grade / other
- composition — contamination or cross-polymer content (e.g. "~5 wt% PP"), additives/fillers (e.g. "0.5% black masterbatch", "CaCO3 filler"), and blend components with ratios (e.g. "PE100 + 5% recycled LDPE"). Combine what applies.
- prior_use — feedstock stream or previous application (e.g. "detergent bottles", "packaging waste")
- processing_history — recycling/processing steps (e.g. "washed, re-extruded, deodorised") and number of cycles if given
- forming_method — how specimens were made (e.g. "injection moulded", "blow moulded")

Give each sample a short sample_id you will reuse in Step 2 (you may just reuse sample_name).

## STEP 2 — Extract the measurements

Extract every measured property value in the paper. Each measurement is one record that POINTS to a sample from the roster above.

- sample_id — must match a sample_id from Step 1. If a value cannot be tied to a specific sample, use "UNRESOLVED" (do not guess).
- property — as named in the text (e.g. "melt volume rate (MVR)", "strain hardening modulus", "environmental stress cracking resistance")
- value — exactly as reported, including ranges and uncertainty ("0.43 ± 0.02", "> 1000", "1.34 × 10^5")
- unit — e.g. "g/10 min", "MPa", "%"; "dimensionless" or "not_reported" as needed
- condition — measurement conditions (e.g. "190 °C, 5 kg"). If not stated, "not_reported" — never guess.
- method — instrument or standard (e.g. "ISO 1133", "DSC", "GPC"); "not_reported" if absent
- evidence — for a value from running text, the verbatim sentence. For a value from a table, write the location instead, e.g. "Table 1, row R-HDPE 8". Do not paste scrambled table text.

## HARD RULES

- Never calculate, average, convert, or derive a value. Extract only numbers printed in the paper.
- Never invent a sample or a condition. Missing information is "not_reported".
- Metadata may be scattered (composition in a table, processing in the methods, source in the intro) — gather it from the whole paper.
- Output JSON only, no commentary, in exactly this shape:

```json
{
  "paper": {"doi": "", "first_author": "", "year": null},
  "samples": [
    {
      "sample_id": "",
      "sample_name": "",
      "polymer_type": "",
      "source": "",
      "composition": "",
      "prior_use": "",
      "processing_history": "",
      "forming_method": ""
    }
  ],
  "records": [
    {
      "sample_id": "",
      "property": "",
      "value": "",
      "unit": "",
      "condition": "",
      "method": "",
      "evidence": ""
    }
  ],
  "extraction_notes": []
}
```

## Now extract from the paper below:

[PASTE PAPER OR ATTACH PDF HERE]
