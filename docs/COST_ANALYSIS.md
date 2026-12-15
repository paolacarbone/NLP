# What this costs to run — measured, not estimated

Working notes. All figures come from real runs logged in `experiments/llm_usage.csv`,
not from vendor examples.

---

## 1. What one page of a paper costs in tokens

Measured on the Gobetti run (13 pages, 52,333 characters), covering the whole
pipeline — the text pass, the table pass, and verification of the doubtful records:

| Stage | Calls | Input tokens | Output tokens |
|---|---:|---:|---:|
| Text pass — material roster | 3 | 9,317 | 1,810 |
| Text pass — measurements | 3 | 15,229 | 7,070 |
| Table pass (3 tables) | 3 | 5,700 | 3,800 |
| Verification (102 doubtful records, 9 batches) | 9 | 19,800 | 7,200 |
| **Total for one paper** | **18** | **50,046** | **19,880** |

**Per page: 3,850 input + 1,529 output = 5,379 tokens.**

Output is roughly 28% of the total. That matters when comparing models, because
output is priced three to five times higher than input almost everywhere.

---

## 2. The corpus, measured

| | Pages | Characters |
|---|---:|---:|
| Shortest paper (ACS, anchoring ties) | 7 | 29,878 |
| Longest paper (Gall 2021) | 23 | 81,496 |
| **Average** | **13.2** | **58,722** |
| Whole corpus (~33 papers, projected) | ~436 | ~1.94M |

Characters per page vary from 3,300 to 6,300 depending on publisher layout, so
pages alone are a rough proxy — but close enough for budgeting.

---

## 3. Cost by model

Rates are the providers' published prices per million tokens, July 2026. Converted
at £0.79 to the dollar.

| Model | $/M in | $/M out | Per page | Per paper (13.2 pp) | Corpus ×1 | Corpus ×3 |
|---|---:|---:|---:|---:|---:|---:|
| Claude Sonnet 4.6 | 3.00 | 15.00 | £0.03 | £0.36 | £11.87 | £35.60 |
| **GPT-4o** | 2.50 | 10.00 | £0.02 | **£0.26** | **£8.57** | **£25.72** |
| Claude Haiku 4.5 | 1.00 | 5.00 | £0.009 | £0.12 | £3.96 | £11.87 |
| Mistral Large 3 | 0.50 | 1.50 | £0.003 | £0.04 | £1.45 | £4.36 |
| Groq llama-3.3-70b | 0.59 | 0.79 | £0.003 | £0.04 | £1.20 | £3.59 |
| GPT-4o-mini | 0.15 | 0.60 | £0.001 | £0.02 | £0.51 | £1.54 |
| DeepSeek V3.2 | 0.14 | 0.28 | £0.001 | £0.01 | £0.33 | £1.00 |
| Local llama3.1:8b | — | — | free | free | free | free |

"Corpus ×3" assumes the whole set is processed three times, which is realistic:
once to get it wrong, once after prompt corrections, once for the final dataset.

---

## 4. What this actually tells us

**The whole thing is cheap enough that model choice should be decided on quality
alone.** The gap between the most expensive credible option and the cheapest is
about £35 across the entire project. That is not a budget decision; it is a
rounding error against a summer placement.

**Output pricing dominates.** Because 28% of our tokens are output and output costs
4× input, models with a wide input/output spread (GPT-4o at 1:4, Claude at 1:5) are
penalised relative to their headline input price. Groq and DeepSeek price output
close to input, which is why they look disproportionately cheap here.

**Verification is 39% of the token spend** (27,000 of 69,926) for one paper. Limiting
it to doubtful records rather than all of them already cut that from what would
have been ~48,000. If cost ever became a real constraint, this is the dial.

**The real cost is not money.** On a free tier the constraint is the daily token
allowance — 100,000 tokens/day on Groq's free tier is barely one paper. On a local
model the constraint is time: 82 minutes for one paper versus about 3 minutes on a
hosted service. Both are worse constraints than a £26 bill.

---

## 5. Recommendation

**Ask for £60 with a £25/month cap.** Breakdown:

| Purpose | Cost |
|---|---:|
| Remaining development and prompt tuning (~15 paper-runs) | £8 |
| Two-model comparison on the reference paper | £3 |
| Corpus processed three times | £26 |
| Contingency | £23 |
| **Total** | **£60** |

The contingency is deliberate: it is cheaper to ask once for a generous figure than
to go back a second time, and unspent budget costs nothing.

**Fallback if that is refused:** DeepSeek or GPT-4o-mini would run the entire
project for under £2. Quality would be lower — how much lower is measurable with
`pipeline/report.py`, and that comparison is itself worth reporting.

---

## 5a. Running it after the placement ends

Everything above is the cost of *building the dataset*. It is a one-off. Keeping
the review app available afterwards is a separate question, and it was missing from
earlier versions of this document.

**The important point first: this cost is optional.** The dataset is the
deliverable. The review app is the tool used to produce and check it, and the data
itself lives in Google Sheets, which the University's Workspace licence already
covers. If nobody ever starts the app again, the dataset is unaffected.

| Option | Ongoing cost | What it means in practice |
|---|---:|---|
| **Nothing — use the spreadsheet** | **£0** | The data is already in Google Sheets. Anyone can read, sort and filter it there, or download it as Excel. No software to run. |
| **Run the app locally when needed** | **£0** | One command on a laptop with Python installed; the app opens in a browser. Best for occasional use — someone reviewing a batch of papers for an afternoon. |
| **University-hosted VM** | **likely £0** | Research Computing provision, if the group already has an allocation. Worth asking before paying anyone. |
| **Small cloud server, always on** | **≈£4–7/month** | A basic 2-core, 4 GB instance. Only worth it if several people need access without anyone starting anything. |

Cloud figures are for a Hetzner CX22-class instance at roughly €3.79–€5/month
before the 2026 price rises and VAT; comparable tiers at DigitalOcean, Render or
Fly.io sit in the same £4–8 range. Prices should be re-checked rather than trusted
from this document.

**What is genuinely not free is people, not machines.** Reviewing flagged records
takes a person perhaps twenty minutes per paper. That is the real ongoing cost of
keeping a dataset trustworthy, and no hosting decision changes it.

**Recommendation:** do not budget for hosting now. Finish the dataset, hand over the
Sheets link and the local run instructions, and only pay for a server if the group
finds it is starting the app often enough to be annoyed by having to.

---

## 6. How to keep this honest

Every model call appends to `experiments/llm_usage.csv`: timestamp, stage, model,
tokens in, tokens out, cost, seconds. Actual spend can be checked against these
projections at any point with:

```bash
python -c "
import csv; rows=list(csv.DictReader(open('experiments/llm_usage.csv')))
print(f'{len(rows)} calls, \${sum(float(r[\"cost_usd\"]) for r in rows):.2f}')"
```

If the real figure diverges from this document, the document is wrong.
