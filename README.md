# Polymer property extraction from recycled-HDPE papers

Reads the tables in a scientific paper and produces a row of data for every
measurement it prints — which material, which property, what value, and **which
cell of which table it came from**.

Every record it accepts without human review has been checked against that cell.
Not "the model was confident": the number in the record is the number printed in
the paper.

Built for Professor Paola Carbone's group, University of Manchester — an annotated
corpus of property data for post-consumer recycled HDPE.

---

## What it produces

Across the seven corpus papers that contain tables:

| | |
|---|---:|
| Measurements extracted | **482** |
| Materials identified | **80** |
| Distinct properties | **56** |
| Accepted without review — each confirmed against its printed cell | **176** |
| Flagged for a person, each with a stated reason | **306** |

Measured against an independent transcript of what each paper's tables print, it
recovers **84% of the printed values across six papers**. Of the records it
reports, **207 of the 211 whose cited cell could be located match that cell (98%)**
— the remaining 271 are prose records and unlocatable cells, every one flagged.
Three further papers from outside this corpus have also been run, bringing the
published dataset to **742 records across 10 papers**; it is in
[`dataset/`](dataset/) as CSV and JSON, rebuilt with
`python pipeline/export_dataset.py`.

Note what the accept/flag split means: **every one of the 306 flagged records is
readable and probably right.** They are flagged because this system will not call
a value confirmed unless it has matched it against the printed cell, and a value
quoted from running prose has no cell to match. That is the trade the project
chose — a short list you can trust without checking, and a longer list you check.

The rule is deliberately one-sided: **a missing measurement is acceptable, a wrong
one is not.** Anything that cannot be confirmed against the printed table is
flagged rather than trusted, even when it is probably right — which is why the
flagged pile is large.

---

## Requirements

| | |
|---|---|
| **Python** | 3.11 or newer |
| **Ollama** | for the local language model — [ollama.com/download](https://ollama.com/download) |
| **Disk** | about 6 GB for the model |
| **Papers** | your own PDFs (see [The papers](#the-papers)) |

No API key, no account, no cost. Everything runs on your own machine.

---

## Install

### macOS / Linux

```bash
git clone https://github.com/<your-username>/NLP_Based_Information_extraction.git
cd NLP_Based_Information_extraction

python3 -m venv app/.venv
source app/.venv/bin/activate
pip install -r app/requirements.txt
```

### Windows (PowerShell)

```powershell
git clone https://github.com/<your-username>/NLP_Based_Information_extraction.git
cd NLP_Based_Information_extraction

python -m venv app\.venv
app\.venv\Scripts\Activate.ps1
pip install -r app\requirements.txt
```

If PowerShell refuses to run the activate script:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

---

## Set up the model

**Do not skip the second step.** Ollama's default context window is 4,096 tokens,
and it does not raise an error when a request exceeds it — it silently discards the
start of the prompt, which is where the instructions are, and keeps generating. The
answers come back well-formed and wrong. One run lost 69 of 73 records that way,
and the only symptom was a low record count that looked like a difficult paper.

```bash
ollama pull llama3.1:8b
```

**macOS / Linux**

```bash
printf 'FROM llama3.1:8b\nPARAMETER num_ctx 16384\n' > /tmp/Modelfile
ollama create llama3.1:8b-ctx -f /tmp/Modelfile
```

**Windows (PowerShell)**

```powershell
"FROM llama3.1:8b`nPARAMETER num_ctx 16384" | Out-File -Encoding ascii $env:TEMP\Modelfile
ollama create llama3.1:8b-ctx -f $env:TEMP\Modelfile
```

Check it took:

```bash
ollama run llama3.1:8b-ctx "hi"
ollama ps          # CONTEXT must read 16384, not 4096
```

Setting `OLLAMA_CONTEXT_LENGTH` instead **does not work** — Ollama sizes the window
from available VRAM and overrides it. A window baked in with a Modelfile cannot be
overridden. The pipeline checks this before every run and refuses to start if the
window is too small.

---

## Configure

Create `app/.env`:

```ini
DB_PATH=data/dataset.db
PDF_DIR=../corpus/test_pdfs
PIPELINE_OUTPUT_DIR=../experiments

LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=local
MODEL_TEXT=llama3.1:8b-ctx
MODEL_VERIFY=llama3.1:8b-ctx
MODEL_TABLES=

CORS_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
EDITOR_NAME=your name
```

`EDITOR_NAME` is recorded against any correction you make in the review app.
Nothing else needs setting up — the database and its tables are created on first
use.

---

## The papers

**The corpus PDFs are not in this repository.** Most are from Elsevier, Springer
and ACS and are not open access, so they cannot be redistributed. The extracted
records are here; the papers are not.

To run it on your own papers:

1. Put the PDFs in `corpus/test_pdfs/`
2. Add each one to `corpus/dois.json`, keyed by filename without `.pdf`:

```json
{
  "Root causes of post-consumer high-density polyethylene failing in new bottles":
    "10.1016/j.resconrec.2024.107776"
}
```

A paper with no DOI still runs — it is filed under its filename, and the title,
authors and journal cannot be filled in from Crossref.

---

## Check it first

```bash
python pipeline/doctor.py
```

A few seconds, no model calls. It checks that every module imports, the model is
running with a large enough context window, the PDFs are readable, the database
is writable — and it pushes a made-up record through the merge, the trust rules,
both verification routes and validation.

That last one matters: those stages run only at the *end* of a long job, so a
fault there costs an hour before it appears. This finds it in seconds. It exists
because a missing import once crashed a real run at that exact point, on someone
else's machine, after twenty minutes of model work.

Every failure it reports says what to do about it.

---

## Run it

```bash
python pipeline/run_tables.py                  # show the plan, change nothing
python pipeline/run_tables.py --go --load      # extract and load into the database
python pipeline/report.py                      # what came out
```

**About 45 minutes for ten papers** on a laptop. Options:

| | |
|---|---|
| `--only "Root causes" "Pipe"` | just these papers — matches part of the filename |
| `--skip "..."` | everything except these |
| `--force` | redo papers already extracted |
| `--load` on its own | re-validate and re-load what is already extracted, without calling the model |

Everything is saved as it finishes, in `experiments/<doi>/`. Changing a rule and
re-running `--load` costs seconds rather than another extraction.

---

## Look at the results

```bash
cd app
uvicorn backend.main:app --reload
```

Open <http://localhost:8000>.

- **Review queue** — only the records that need a decision, each with the reason,
  the value, and the part of the paper it came from
- **Any cell can be corrected** by typing in it; the original is kept alongside and
  every change is logged
- **Export** as CSV or JSON from the buttons, or at `/api/export.csv`

---

## Check the results

```bash
python pipeline/report.py           # every paper, and the corpus figure
python pipeline/check_tables.py     # every value against the cell it claims to come from
python pipeline/check_dois.py       # is each DOI really that paper?
```

`report.py` is the only place results should be quoted from. It lists every paper
and **refuses to print a corpus-wide figure until enough of the corpus has been
measured** — a number from two papers describes those two papers.

`check_tables.py` needs no answer key: every record cites a cell, so the value can
be compared with what is in that cell. It works on any paper, including ones nobody
has transcribed.

---

## How it works

```
PDF
 │
 ├─ 1. Find each table by its caption, and rebuild its real rows and
 │     columns from where the words sit on the page
 │
 ├─ 2. Decide what kind of table it is, from the caption:
 │        results  ·  recipe  ·  materials key  ·  reference / supplier data
 │     Only one of those holds this paper's own measurements
 │
 ├─ 3. Take the list of materials from the table that prints it —
 │     a recipe or a materials key — rather than from the prose
 │
 ├─ 4. Ask the model to read the grid, told which kind of table it is
 │
 ├─ 5. Check every record:
 │        is the material named anywhere in the paper?
 │        does the value match the cell the record cites?
 │        is this a measurement, or a composition, or somebody else's data?
 │
 └─ dataset.db  →  review app  →  CSV / JSON
```

**Step 1 matters more than it looks.** Given a flat list of text the model has to
guess which column a number sits in, and on one paper it read the natural draw
ratio column and reported it as the strain hardening modulus for eleven of twelve
samples — the sample, the property and the number were all real, only the pairing
was wrong, so every check passed.

**Step 5 is what makes the guarantee possible.** A record says "Table 3, row
HDPE 1, column ⟨Gp⟩ 80 °C" — and the reconstructed grid *is* that table, so the
claim is looked up rather than assumed.

---

## What it does not do

- **Prose is not read.** Measurements stated only in the running text are not
  collected. That code exists, and on a model small enough to run on a laptop it
  invents material names and repeats itself — a limit of the model, not of the
  approach.
- **Figures are not read.** Several papers publish results only as charts.
- **Supplementary files are not fetched.** Three of the ten corpus papers keep
  their data there; one is a spreadsheet of mean mechanical properties for 23
  materials. Retrieving those needs no AI at all and is the largest single
  improvement available.

These are reported honestly: a paper with no tables shows `—` in the report, not a
score of zero. "We found nothing" and "there is nothing here to find" are different
results.

---

## Tests

```bash
python -m pytest tests app/tests -q
```

**565 tests.** Most name the real failure they guard against — they were written
after a bug, not before. The extraction tests run against the actual corpus PDFs
and skip cleanly when those are absent, so they pass on a fresh clone.

---

## Documentation

| | |
|---|---|
| [`docs/HOW_TO_RUN_IT.md`](docs/HOW_TO_RUN_IT.md) | fuller operating guide, troubleshooting, what each folder holds |
| [`docs/Results_Summary.md`](docs/Results_Summary.md) | the results in plain language, for a non-technical reader |
| [`docs/Paper_Observations.md`](docs/Paper_Observations.md) | paper-by-paper survey of all ten, and the design that came out of it |
| [`docs/COST_ANALYSIS.md`](docs/COST_ANALYSIS.md) | what running this costs, locally and hosted |
| [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md) | what is tested and why |

---

## A note on the accuracy figures

An earlier version of this system reported **100% precision**. That figure came
from one paper, and the rule behind it required a measurement to appear both in a
table and in the surrounding prose. Exactly one of the ten papers writes that way.
On the next paper the same rule kept 4 records out of 294, and on the one after,
none out of 419.

Every figure in this README is measured across six papers, with answer keys
generated independently of the extractor, and the reporting tool refuses to produce
a corpus number until enough of the corpus has been measured.

The system has also been run on a paper held out of the design entirely. It found
all seven of that paper's tables and identified its three materials correctly — and
exposed two bugs, which is what a held-out test is for.
