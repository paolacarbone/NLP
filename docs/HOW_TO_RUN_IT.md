# How to run the system

Everything you need to process a paper, review the results, and get the data out.
Written so that someone who did not build it can run it.

---

## What the system is

Two separate things that talk to each other through a database file:

```
   PDFs on your computer
          │
          │   the pipeline  (a command you run when you want to)
          ▼
   app/data/dataset.db  ─────►  the review website  ─────►  Excel / JSON export
```

The **pipeline** reads papers and writes results into the database. It runs only
when you ask it to. The **website** shows what is in the database and lets people
correct it. They are independent: the website works whether or not the pipeline is
running.

The database is a single SQLite file. It replaced a Google Sheet, which needed
credentials, went down, rate-limited long runs and refused to delete the last row
of a tab. Nothing about the system is online now, and the whole dataset can be
copied by copying one file.

**It reads tables, not prose.** A measurement stated only in the running text is
not collected — see *Known limitations* at the end for why.

---

## One-time setup

1. **Install Python 3.11 or newer**, then from the `app` folder:

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install openai
   ```

2. **Create `app/.env`** with these settings:

   ```
   DB_PATH=data/dataset.db
   PDF_DIR=../corpus/test_pdfs
   PIPELINE_OUTPUT_DIR=../experiments

   LLM_BASE_URL=http://localhost:11434/v1
   LLM_API_KEY=local
   MODEL_TEXT=llama3.1:8b-ctx
   MODEL_VERIFY=llama3.1:8b-ctx
   MODEL_TABLES=

   CORS_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
   EDITOR_NAME=<your name, recorded against any correction you make>
   ```

3. **Build the model with a big enough context window.** Do not skip this, and do
   not use plain `llama3.1:8b`:

   ```bash
   printf 'FROM llama3.1:8b\nPARAMETER num_ctx 16384\n' > /tmp/Modelfile
   ollama create llama3.1:8b-ctx -f /tmp/Modelfile
   ollama run llama3.1:8b-ctx "hi" && ollama ps     # CONTEXT must read 16384
   ```

   **Why this matters more than it looks.** Ollama's default window is 4,096
   tokens, covering the prompt *and* the reply. When a request exceeds it Ollama
   does not error: it discards tokens from the *front* of the prompt — where the
   instructions and the list of materials are — and carries on generating. The
   answers come back well-formed and wrong. One run lost 69 of 73 records this way,
   and the only symptom was a low count that looked like a difficult paper.

   Setting `OLLAMA_CONTEXT_LENGTH` is not enough: Ollama sizes the window from
   available VRAM and overrides it. A window baked in with a Modelfile cannot be
   overridden. The pipeline checks this before every run and refuses to start if
   the window is too small.

   The database file and its tables are created the first time anything touches
   them, so there is nothing else to set up.

   The project used Google Sheets until August 2026. It needed a Google Cloud
   project, a service account and a downloaded credential file, and it still hit
   write quotas and refused to re-load a paper. That code has been removed; the
   database is the only datastore.

### Backing it up

The dataset is one file. Copy it, and you have a complete backup — which is worth
doing, because a previous version of this project's data was lost:

```bash
cp app/data/dataset.db ~/Desktop/dataset-$(date +%F).db
```

---

## Processing papers

Put the PDFs in `corpus/test_pdfs/`, add their DOIs to `corpus/dois.json`, then
from the project folder:

```bash
python pipeline/run_tables.py            # show what would happen, change nothing
python pipeline/run_tables.py --go --load   # do it
python pipeline/report.py                # what came out
```

That reads every table in every paper, works out which are results and which are
recipes or supplier data, checks each material against the paper's own words, and
puts the results in the database. **The whole corpus takes about 45 minutes** on a
laptop, at no cost.

| Option | What it does |
|---|---|
| `--only "Pipe" "Root causes"` | just these papers — matches part of the filename |
| `--skip "..."` | everything except these |
| `--force` | redo papers already done |
| `--load` | validate and load; on its own it uses what is already extracted |

**Everything is saved as it finishes**, in `experiments/<doi>/`. `--load` without
`--force` re-validates and re-loads from those files without calling the model
again, so changing a rule costs seconds rather than another run.

### Reading the prose as well

```bash
python pipeline/run.py "corpus/test_pdfs/your-paper.pdf" --doi 10.1234/example --load
```

This adds the running text to the tables. **It is roughly 85 minutes per paper**
on a local model, and the results are not yet trustworthy — see *Known
limitations*. The table route above is the supported one.

---

## Reviewing the results

```bash
cd app
uvicorn backend.main:app --reload
```

Then open **http://localhost:8000** in a browser.

- The front page lists every paper processed.
- Click a paper to see its materials, its measurements, and every table from the
  paper reproduced as a picture.
- **Put your name in the box at the top right before making changes** — it is
  recorded against every edit.
- Use the filter buttons to see only the records the checks were unsure about.
  Those are the ones worth a person's time.
- Any cell can be corrected by typing in it. The AI's original answer is always
  kept alongside your correction, and every change is logged in the `edits` table of
  the database.

---

## Getting the data out

From the website, the two buttons at the top right, or directly:

- `http://localhost:8000/api/export.csv` — opens in Excel
- `http://localhost:8000/api/export.csv?verified_only=true` — only rows a person confirmed
- `http://localhost:8000/api/export.json` — for programs

Every exported row carries the paper's DOI and the quote or table position it came
from, so any value can be traced back to its source without this system.

---

## Checking how accurate it is

```bash
python pipeline/report.py           # every paper, and the corpus figure
python pipeline/check_tables.py     # every value against the cell it claims to come from
python pipeline/check_dois.py       # is each DOI really that paper?
```

`report.py` is the only place results should be quoted from. It lists all ten
papers and **refuses to print a corpus-wide figure until enough of the corpus has
been measured** — a number from two papers describes those two papers, and treating
it as the system's accuracy is the mistake that produced the earlier "100%
precision" claim (see below).

**Answer keys.** Each paper with a results table has one, in
`experiments/gold_standard/key_<doi>.json`: a transcription of what that paper's
tables actually print, built from the page layout rather than from the extractor,
so it cannot flatter it.

```bash
python pipeline/make_answer_key.py --verify   # check the method against the hand-made key
python pipeline/make_answer_key.py --write    # rebuild them
```

`--verify` runs the generator over the one paper that was also transcribed by hand
and reports how much it reproduces. If that number falls, the generator has drifted
and its keys should not be trusted until it is fixed.

**Why two kinds of check.** `check_tables.py` needs no answer key at all: every
record cites a cell, so the value can be compared with what is in that cell. It
works on any paper, including ones nobody has transcribed.

### The earlier "100% precision"

An earlier version reported 100% precision on one paper. The rule behind it kept a
measurement only when it appeared *both* in a table and in the surrounding prose.
Exactly one of the ten papers writes that way. On the next paper the rule kept 4
records out of 294, and on the one after that none out of 419.

If you find yourself quoting a figure from a single paper, that is the same
mistake. Use `report.py`.

---

## Changing which AI it uses

Three lines in `app/.env`. Nothing else changes.

| Service | `LLM_BASE_URL` | Example `MODEL_TEXT` |
|---|---|---|
| OpenAI | `https://api.openai.com/v1` | `gpt-4o` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| On your own computer | `http://localhost:11434/v1` | `llama3.1:8b` (needs Ollama) |

The system notices when it is pointed at your own computer and adjusts — smaller
pieces of text at a time, longer waits, no cost tracking.

**Costs** are written to `experiments/llm_usage.csv`, one line per AI call, so the
real cost per paper is measured rather than guessed.

---

## When something goes wrong

| What you see | What it means |
|---|---|
| `no local model server responding` | Ollama is not running. Start it with `ollama serve`. |
| `LLM_API_KEY is empty` | The key is missing from `app/.env`. |
| `the API key was rejected` | The key is wrong, or the account has no credit. |
| `the request is larger than the model allows` | Add `--chunk-chars 6000` to read the paper in smaller pieces. |
| `reply cut off at N tokens` | The answer was truncated, so **records are missing**. Raise the allowance if the model's context window has room, or lower `--chunk-chars`. Check `ollama ps` shows a CONTEXT bigger than prompt + reply. |
| `reply cut off` on a table | The output allowance was too small for that table. `pipeline/extract_tables.py` sizes it from the number of cells; check the table was read as a grid. |
| `APITimeoutError` on a local model | A big table can take 20 minutes to generate. `LLM_LOCAL_TIMEOUT_SECONDS` in `app/.env` is the backstop. |
| Records load but the review queue shows everything | `trust` did not reach the database. Re-run `run_tables.py --go --load`. |
| The website shows an error | Open `http://localhost:8000/api/health` — it reports the database path and how many rows are in it. |

---

## What is in each folder

| Folder | Contents |
|---|---|
| `corpus/test_pdfs/` | the source papers |
| `corpus/doi_list.csv` | the full list of papers with their priorities |
| `pipeline/` | the code that reads papers |
| `app/` | the website, and the code that reads and writes the database |
| `experiments/<doi>/` | everything produced for one paper, stage by stage |
| `experiments/gold_standard/` | answer keys — one per paper with a results table |
| `docs/` | reports and this guide |

---

## Known limitations

Worth knowing before trusting the output.

- **Prose is not read.** Only tables. The text pass exists and runs, but on a local
  model it invents material names, repeats itself, and takes about 85 minutes a
  paper. Making it work needs a stronger model than a laptop can run — a question
  of API access, not of code. Tables give 84% of what the tables print, verified.
- **Three of the ten papers have no tables at all.** Their data is in supplementary
  files that were never downloaded; one is a spreadsheet holding the mean mechanical
  properties of all 23 materials it studies. `report.py` shows these as `—` rather
  than 0, because "found nothing" and "there is nothing here" are different results.
  Fetching those files is the largest improvement available and needs no AI at all.
- **Figures are not read.** Several papers present results only as charts, and one
  normalises its ESCR results so even reading the chart gives relative values.
- **Not every table is results.** Some are recipes, some are supplier data sheets,
  some are values quoted from other papers. The system tells them apart from the
  caption and marks them, but a value from a reference table is somebody else's
  measurement and should never be reported as this paper's.
- **The "what did it miss" check under-reports.** It looks for numbers in the paper
  that no record covers, but a number that appears somewhere else in the paper will
  not be flagged. Measured against the reference set it found 1 possible miss where
  there were actually 33. Treat it as a hint, not an answer.
- **Materials named two ways are not merged automatically.** If a paper calls the
  same material "R-HDPE 8" in one table and "HDPE 8" in another, both appear, and a
  person has to say they are the same. Merging automatically was judged too risky:
  "HDPE 8" and "R-HDPE 8" could genuinely be a virgin and a recycled material.
- **Quality depends entirely on the AI used.** The same paper, same code, produces
  substantially different results on a small local model than on a large hosted one.
  Always record which model produced a dataset.
- **Values are kept exactly as printed**, including commas as decimal points. They
  are not converted to a standard format. Anything doing sums on this data must
  handle that.

---

## Before a meeting: having something to show

A live run is a bad demo: a local model generates about seven tokens a second, so
the screen sits silent for minutes. Run it beforehand and show the result.

**1. Make sure everything is loaded** (seconds — no model calls):

```bash
python pipeline/run_tables.py --go --load
```

**2. The one-page answer to "how good is it":**

```bash
python pipeline/report.py
```

Every paper, what came out, how much of each paper's tables was recovered, and —
importantly — the three papers it honestly cannot help with. Showing a system that
knows what it cannot do is more convincing than showing a high score.

**3. The review page** — what using it actually feels like:

```bash
cd app && uvicorn backend.main:app --reload
```

Open the review queue. It holds only the records needing a decision, each with the
reason, the value, and where in the paper it came from.

**What to show, in order:** `report.py` first (it answers "how good is it"), then
the review page (it answers "what would using this be like"). The review page is
the more persuasive of the two if there is time for only one.

**Have `docs/Results_Summary.md` to hand** for anyone who wants the numbers without
the terminal.

**One thing to be ready for.** If someone asks about the earlier 100% precision
figure, the honest answer is short: it came from one paper, the rule behind it
needed a paper's prose to repeat its tables, only one paper in ten does that, and
the current figures are measured across six papers instead of one.
