---
header-includes:
  - \usepackage{tikz}
  - \usetikzlibrary{shapes.geometric, arrows.meta, positioning, fit, backgrounds}
  - \usepackage{booktabs}
  - \usepackage{longtable}
title: "Automated Extraction of Polymer Property Data from Scientific Literature"
subtitle: "A verifiable extraction pipeline for post-consumer recycled HDPE"
author: "Manish Patil"
date: "September 2026"
abstract: |
  Property data for recycled polymers is published almost entirely as prose and
  tables inside scientific papers, where it cannot be searched, compared or
  modelled. This report describes a system that reads such papers and produces a
  structured dataset of measurements, and — more importantly — one that can show
  where each measurement came from.

  The central design commitment is verifiability. Every value the system reports
  cites the table, row and column it was read from, and every value accepted
  without human review has been checked against that cell automatically. Values
  that cannot be confirmed are flagged with a stated reason rather than being
  dropped or presented as certain. The governing rule throughout is that a missing
  measurement is acceptable and a wrong one is not.

  The system was run across thirteen papers, of which ten were processed,
  producing 742 measurements. Measured against six independently transcribed
  answer keys, it recovers 84% of the values printed in those papers' tables, and
  98% of the values whose cited cell can be located match that cell exactly. Four
  records in 482 are known to be incorrect. The system runs entirely on a standard
  laptop at no cost, and the papers never leave the machine.
---

\newpage

# 1. Introduction

## 1.1 The problem

Almost everything known about the mechanical and thermal behaviour of recycled
polyethylene is recorded in the literature rather than in any database. A
researcher wanting to compare, for example, the strain hardening modulus of
twenty different recyclates must open twenty papers, find the relevant table in
each, and transcribe by hand. The work is slow, it is repetitive, and
transcription error is invisible once the number leaves the page.

The obvious response — automate the reading — has a failure mode that makes it
worse than doing nothing. A language model asked to read a paper will produce
plausible, well-formatted, confident output whether or not it read the table
correctly. A dataset that is 80% right and cannot say which 80% is not a research
tool; it is a liability, because every downstream conclusion inherits an unknown
error and no mechanism exists to find it.

## 1.2 Objective

The objective was therefore not simply to extract data, but to extract data whose
correctness can be established by someone who did not build the system, in a few
seconds, without specialist knowledge.

This reframes the engineering problem. The question is not "how much can be
extracted?" but "how much can be extracted *and demonstrated to be right?*" —
and, for everything else, "can the system say clearly that it does not know?"

## 1.3 Scope

The corpus is thirteen peer-reviewed papers on post-consumer recycled
high-density polyethylene, drawn from four publishers. The target properties were
specified at the outset by the research group: strain hardening modulus, natural
draw ratio, density, crystallinity, melt volume rate, melting peaks, and
composition.

\newpage

# 2. System overview

## 2.1 What it produces

The system takes a paper as a PDF and produces one row of structured data per
measurement. Each row records the material, the property, the value, the unit,
the conditions, the source paper's DOI, and the precise location the value was
read from.

**Table 2.1 — A representative output row**

| Field | Value |
|:--|:--|
| Material | R-HDPE 1 |
| Property | density |
| Value | 0,96 ± 0,01 |
| Unit | g/cm³ |
| Source | Table 1, row *Sample*, column *Density [g/cm3]* |
| Status | confirmed |
| Reason | read from a results table, for a sample named in the paper |

The `Source` field is what distinguishes this output from a conventional
extraction. It is not a page number or a citation; it is a coordinate into a
specific cell of a specific table, which means the claim can be checked by
looking rather than by trusting.

## 2.2 The verification guarantee

The system reconstructs each table from the PDF as a grid of rows and columns.
Because the reconstructed grid *is* the paper's table, any record citing a cell
can be tested against the contents of that cell automatically. This is performed
for every record produced.

Records are then assigned one of two statuses:

- **Confirmed** — the extracted value matches the printed cell it cites. These
  are offered as data.
- **Needs checking** — the value could not be matched. The record carries the
  reason, and is offered as a lead for a person to confirm.

No record is discarded for being unverifiable, and no unverifiable record is
presented as certain.

## 2.3 Operating constraints

Two constraints shaped the architecture.

**Licensing.** The majority of the corpus is not open access. Transmitting the
papers to a third-party service would breach publisher terms, so all processing
had to occur locally.

**Cost.** No budget was available for commercial model access. The system
therefore runs a language model locally through open-source tooling, at no
monetary cost, with no account, API key, or usage limit. The trade is
computational time rather than capability: a paper takes tens of minutes rather
than seconds.

Both constraints proved beneficial. Local execution removed the licensing
question entirely and made the throughput of the system independent of any
external service.

\newpage

# 3. System architecture

## 3.1 Structure

The system is built in three layers, deliberately separated so that the
unpredictable part is small, isolated, and bracketed on both sides by code that
behaves identically every time it runs.

\vspace{0.4cm}

\begin{center}
\begin{tikzpicture}[
  node distance = 0.55cm,
  box/.style = {rectangle, rounded corners=2pt, draw=black!55, thick,
                minimum width=3.05cm, minimum height=0.86cm, align=center,
                font=\small},
  det/.style = {box, fill=black!4},
  mdl/.style = {box, fill=black!14, very thick},
  sto/.style = {box, fill=black!7},
  lbl/.style = {font=\scriptsize\itshape, text=black!60},
  ar/.style  = {-{Stealth[length=2mm]}, draw=black!60, thick}
]

\node[det] (pdf)    {PDF of a paper};
\node[det, below=of pdf]   (grid)  {Grid reconstruction\\[-1pt]\scriptsize tables rebuilt from word positions};
\node[det, below=of grid]  (rost)  {Material roster\\[-1pt]\scriptsize read from the paper's own tables};
\node[mdl, below=of rost]  (llm)   {\textbf{Language model}\\[-1pt]\scriptsize one table at a time};
\node[det, below=of llm]   (ver)   {Cell verification\\[-1pt]\scriptsize value compared to the cited cell};
\node[det, below=of ver]   (tru)   {Trust rules\\[-1pt]\scriptsize confirmed, or flagged with a reason};
\node[sto, below=of tru]   (db)    {Database};

\node[sto, right=2.1cm of db]      (out)  {CSV and JSON};
\node[sto, above=0.55cm of out]    (web)  {Review interface};

\foreach \a/\b in {pdf/grid, grid/rost, rost/llm, llm/ver, ver/tru, tru/db}
  \draw[ar] (\a) -- (\b);
\draw[ar] (db) -- (out);
\draw[ar] (out.north) -- (web.south);

\node[lbl, right=0.35cm of grid, text width=3.9cm] {deterministic\\no model involved};
\node[lbl, right=0.35cm of llm,  text width=3.9cm] {the only stage whose\\output is not predictable};
\node[lbl, right=0.35cm of ver,  text width=3.9cm] {checks the stage above it\\against the page};

\end{tikzpicture}
\end{center}

\vspace{0.2cm}

**Figure 3.1 — Processing path for a single paper.** Shaded box: the language
model. Everything above and below it is ordinary deterministic code.

## 3.2 Why the model sits where it does

The architecture places the language model in the narrowest position the problem
allows.

It is given a *reconstructed table* rather than raw page text, so it does not
have to infer structure. It is given the *roster of materials* rather than
inferring identity, because inferred identity was measurably unreliable. It is
asked about *one table at a time* rather than a whole document, so an error is
confined to a single table. And its output is *checked against the source* before
being accepted.

Each of these narrows what the model is trusted to do. What remains is reading
values out of a structure that has already been established — the task it is
genuinely good at.

## 3.3 Components

**Table 3.1 — Principal components**

| Component | Responsibility |
|:--|:--|
| `pdf_tables` | Locates tables and reconstructs each as a grid of cells |
| `roster` | Derives the material list from the paper's tables |
| `llm` | The only module that communicates with a language model |
| `extract_tables` | Presents one table at a time and parses the response |
| `extract_text` | Extracts measurements stated in running prose |
| `check_tables` | Resolves a cited cell and compares its value |
| `verify_prose` | Proximity check for values with no cell to cite |
| `measurement` | Parses printed values into numbers, units and uncertainties |
| `property_aliases` | Maps the many names for one quantity onto a single term |
| `trust` | Decides confirmed or flagged, and records the reason |
| `combine`, `validate` | Merge both passes, de-duplicate, run final checks |
| `store` | Persistence, schema and edit history |
| `doctor` | Pre-flight check before any model computation |
| `safely` | Single point at which a failure becomes actionable advice |

Roughly 6,300 lines of pipeline code and 1,900 lines of application code, with
565 automated tests.

## 3.4 Storage

Results are held in a single embedded database file requiring no server, so the
system can be copied to another machine intact.

**Table 3.2 — Database schema**

| Table | Rows | Contents |
|:--|--:|:--|
| `papers` | 10 | One row per processed paper, with bibliographic metadata |
| `samples` | 216 | Materials, their descriptions and aliases |
| `records` | 742 | Measurements, with provenance and trust decision |
| `edits` | 18 | Full history of manual corrections |

Every manual correction is recorded in `edits` with the original value retained,
so the dataset can always be reduced back to what the system produced unaided.

\newpage

# 4. The data schema

## 4.1 Design principle

Every exported row is self-contained. It can be read, understood and traced to its
source without access to this software, without the database, and without the
other rows. This was a deliberate requirement: a dataset that only makes sense
inside the tool that produced it has a short life.

## 4.2 Fields

**Table 4.1 — Exported fields**

| Field | Filled | Description |
|:--|--:|:--|
| `sample_id` | 742 | Internal identifier for the material |
| `sample_name` | 742 | Material as the paper names it |
| `status` | 742 | `confirmed` or `needs checking` |
| `status_reason` | 742 | Why, in plain language |
| `aliases` | 340 | Other names the paper uses for the same material |
| `property` | 742 | Normalised property name |
| `property_as_written` | 742 | The paper's own wording, preserved |
| `value` | 742 | The value as printed, including uncertainty |
| `value_original` | 742 | Frozen copy of the extracted value |
| `was_corrected` | 742 | Whether a person has since altered it |
| `unit` | 600 | Unit of measurement |
| `condition` | 603 | Temperature, rate or other stated condition |
| `method` | 223 | Test method, where the paper states one |
| `doi` | 742 | Source paper |
| `paper_title` | 742 | Source paper title |
| `paper_year` | 742 | Publication year |
| `location` | 519 | Table, row and column the value was read from |
| `evidence` | 742 | The cell reference, or the sentence quoted |
| `found_by` | 742 | Which pass produced it: tables, text, or both |
| `n_models` | 742 | How many passes independently found it |
| `verdict` | 0 | Human reviewer's verdict; empty until reviewed |

**Table 4.2 — Material description fields**

These carry what the paper says the material *is*, which is what makes two rows
from two different papers comparable.

| Field | Filled | Description |
|:--|--:|:--|
| `sample_polymer_type` | 340 | Base polymer |
| `sample_composition` | 301 | What it is made of |
| `sample_copolymer_composition` | 302 | Repeat units in the chain |
| `sample_contamination` | 299 | Contaminants reported, kept separate from composition |
| `sample_prior_use` | 300 | What the recyclate was before |
| `sample_processing_history` | 300 | Reprocessing the material has undergone |
| `sample_forming_method` | 300 | How the specimen was formed |
| `sample_state` | 338 | Physical state or condition |
| `sample_commercial_name` | 296 | Trade name, where given |
| `sample_source` | 687 | Where the material description came from |
| `sample_checks` | 711 | Which validation checks the record passed |

*Counts are of 742 rows. A field is left empty rather than guessed when the paper
does not state it.*

## 4.3 Three fields worth explaining

**`status_reason`** carries the justification into the file itself, so a reviewer
never has to consult the software to learn why something was flagged. Typical
values are *"the paper prints '7,55 ± 0,73' in that cell"* and *"found in the
prose only — check the value against the sentence quoted"*.

**`value_original` and `was_corrected`** preserve what the system produced
independently of what a person later decided. The dataset can therefore always be
reduced back to unaided machine output, which matters if the system's accuracy is
ever to be re-measured.

**Composition versus contamination** are separate fields because they sound alike,
are both expressed as percentages, and mean physically different things. Conflating
them was identified as a risk early and the separation was maintained throughout.

\newpage

# 5. How the system works

Processing proceeds in five stages. Four of the five are deterministic — ordinary
code producing identical output for identical input. Only the third consults a
language model, and the fourth exists to check what the third produced.

## 5.1 Stage 1 — Locate and reconstruct the tables

Scientific tables are typically typeset without printed gridlines. Standard PDF
table-extraction tools, which detect ruled borders, therefore find nothing at all
in most of the corpus.

The system instead reconstructs each table from the horizontal positions of the
words on the page. Word positions cluster into columns; clusters are resolved
into a grid, with tolerances that accommodate wrapped headers, transposed
layouts, and multi-level column headings.

**Why this stage carries the whole design.** Once a grid exists, a record's claim
about its origin becomes a testable proposition. Before this capability was
implemented, the model reported an adjacent column's figures as the strain
hardening modulus for eleven of twelve samples in one paper, and nothing in the
system detected it. Cell reconstruction converts that class of error from
undetectable to automatically caught.

## 5.2 Stage 2 — Establish which materials the paper studies

Material identity is a harder problem than value extraction, and errors in it are
more damaging: a correct value attributed to the wrong material is worse than no
value at all.

The list of materials is taken from the paper's own tables rather than from its
prose. This decision followed direct evidence. Asked to read materials from the
running text of one paper describing eleven materials, the model returned
forty-two, including names constructed from percentage expressions in sentences
and labels read off figure axes.

Table-derived rosters are authoritative, complete, and cost nothing to obtain.
Where a material is discussed only in prose and never tabulated, it is still
retained, but marked as originating outside the tables.

## 5.3 Stage 3 — Read the values

Each table is presented to the language model individually, together with its
caption for context and the roster of materials from Stage 2. Presenting one
table at a time, rather than the whole document, keeps each request small and
focused, and localises any error to a single table.

This is the only stage in which model output is generated.

## 5.4 Stage 4 — Verify every value against its cited cell

Each record's cited location is resolved against the reconstructed grid and the
value compared. Three outcomes are possible:

**Table 5.1 — Verification outcomes across the seven core papers**

| Outcome | Records | Interpretation |
|:--|--:|:--|
| Agrees | 207 | Value equals the cell it cites |
| Disagrees | 4 | Value differs from that cell |
| Cannot be located | 271 | No cell to compare against |

The third category is dominated by measurements stated only in running prose,
which by their nature cite no cell. It also includes tables whose reconstruction
differs from the publisher's layout closely enough to prevent an exact match.

## 5.5 Stage 5 — Decide, and record the reason

A record is accepted without human review only if it passes the cell check and
its material appears in the paper. Everything else is flagged, and the reason is
written into the record itself in plain language — for example, *"the paper
prints '7,55 ± 0,73' in that cell"*, or *"found in the prose only — check the
value against the sentence quoted"*.

Because the reason travels with the record into the exported file, a reviewer
never has to consult the software to understand why something was flagged.

\newpage

# 6. Results

## 6.1 Method

Accuracy is assessed against **answer keys**: independent transcriptions of every
value printed in a paper's results tables, produced by reading the PDF directly
and without reference to the system's output. Six of the thirteen papers have
such a key, covering 233 printed values.

The transcription method itself was validated by using it to reproduce a key that
had been prepared entirely by hand; it recovered 91% of that key, and the
difference was fully explained by one material being named two different ways in
different tables of that paper.

Two distinct quantities are reported, because they answer different questions.

- **Recall** — of the values a paper prints, how many did the system find?
- **Cell agreement** — of the values the system reports, how many match the cell
  they cite?

Recall measures completeness. Cell agreement measures correctness. A system can
score well on one and badly on the other, so neither is reported alone.

## 6.2 Recall

**Table 6.1 — Recall against independently transcribed answer keys**

| Paper (by subject) | Values printed | Recovered |
|:--|--:|--:|
| ESCR of recycled HDPE, short-term methods | 129 | 86% |
| Commercially available PE recyclates | 33 | **100%** |
| Pipe compounds containing PE recyclates | 10 | **100%** |
| PP contamination in recycled PE-HD | 4 | **100%** |
| Composition and structure–property relationships | 51 | 67% |
| Recycling post-consumer PE-HD into bottles | 6 | 67% |
| **Total** | **233** | **84%** |

$$\text{Recall} = \frac{196 \text{ values recovered}}{233 \text{ values printed}} = 84\%$$

## 6.3 Cell agreement

**Table 6.2 — Agreement between reported values and their cited cells**

| Set | Records | Cell locatable | Agree | Rate |
|:--|--:|--:|--:|--:|
| Seven core HDPE papers | 482 | 211 | 207 | **98%** |
| All ten processed papers | 742 | 374 | 340 | 91% |

$$\text{Cell agreement} = \frac{207 \text{ agree}}{211 \text{ checked}} = 98\%$$

Six of the seven core papers verify at 100%.

**An important qualification.** The 98% figure describes the 211 records whose
cited cell could be located, not all 482. The remaining 271 are *unverified*,
which is not the same as *verified incorrect*. Stated the other way: of 482
records, 207 are positively confirmed, 4 are known to be wrong, and 271 are
explicitly marked as unconfirmed. This is a deliberately conservative accounting.

## 6.4 Dataset composition

**Table 6.3 — The delivered dataset**

| Measure | Seven core papers | All ten processed |
|:--|--:|--:|
| Measurements | 482 | 742 |
| Distinct materials | 80 | 99 |
| Distinct properties | 56 | 133 |
| Confirmed without review | 176 | 309 |
| Flagged for review | 306 | 433 |
| **Known to be incorrect** | **4** | **34** |

## 6.5 Interpreting the confirmed-to-flagged ratio

That 306 of 482 records are flagged appears, at first reading, to indicate a high
error rate. It does not. Only four records are known to be wrong.

The flagged category is large because the system refuses to certify anything it
has not matched against a printed cell, and 214 of those records were extracted
from running prose, where no cell exists to match against. They are flagged
because they are *unconfirmable by this method*, not because they are suspect.

This is the deliberate consequence of the governing rule. A system optimised to
maximise its confirmed count would simply lower the standard of confirmation. The
value of the confirmed set derives precisely from the strictness of the rule that
admits records to it.

## 6.6 Generalisation to unseen papers

Every rule in the system was developed by examining the corpus, which creates a
risk that the system describes those particular papers rather than scientific
tables in general.

To test this, three papers from outside the corpus — on different polymer systems
and selected by someone other than the developer — were processed without any
modification to the system.

**Table 6.4 — Results on three externally supplied papers**

| Paper subject | Records | Confirmed | Comment |
|:--|--:|--:|:--|
| Styrene–butadiene rubber characterisation | 114 | 69 | Best result of any paper processed |
| Polymer entanglement (simulation) | 137 | 64 | Tables read well; identity harder |
| Glass transition (simulation) | 9 | 0 | Paper contains no tables |

The exercise was informative in a way the corpus could not be. It exposed two
defects that were also affecting the core papers: the extraction prompt was
offering example values that the model occasionally reproduced as data, and any
value printed with its unit attached (for example "200 K") was being silently
discarded during parsing. Both were corrected.

This is the proper function of a test set held outside the design process.

\newpage

# 7. Limitations

These are stated plainly because a system whose limits are known is more useful
than one whose limits are discovered later.

**Papers without tables.** Four of the thirteen papers contain no tables at all.
The system reads tables; for these papers it produces very little. One externally
supplied paper yielded nine records because its principal result is a single
temperature stated repeatedly in prose. The system reports such papers as *having
no tables* rather than scoring them zero, because "nothing was found" and "there
is nothing here to find" are different results and should not be presented
identically.

**Prose is collected but never certified.** 214 measurements originate in running
text. A value quoted from a sentence has no cell against which to check it, so
the guarantee that underpins the confirmed set cannot be extended to it. These
records are offered as leads for human confirmation. A secondary heuristic check
is applied — the value must appear within 200 characters of the material mention,
with the property named — which distinguishes genuine statements from fabricated
ones at 91% against 5% on shuffled-digit controls, but this is a heuristic, not a
proof.

**Material identity in simulation papers.** Where "samples" are simulation runs
described by chain length and stiffness rather than by material name, the row
labels are not really material names, and identification is unreliable.

**Figures are not read.** Several papers present results exclusively as charts.
Nothing is extracted from these.

**Supplementary files are not retrieved.** The four tableless papers hold their
data in separate supplementary files that were never downloaded — one is a
spreadsheet containing the mean mechanical properties of all twenty-three
materials that paper studies. Obtaining these represents the single largest
available improvement to the dataset, and requires no machine learning at all.

\newpage

# 8. Reliability

The system is intended to be operated by researchers rather than developers, with
no technical support available at the point of use. This requirement shaped
several design decisions.

## 8.1 Failing usefully

Every command-line entry point routes failures through a single translation
layer, which converts an exception into a statement of what happened, what was
preserved, and what to do next.

**Table 8.1 — Failure handling**

| Condition | Behaviour |
|:--|:--|
| A PDF cannot be opened | Named and skipped; remaining papers still process |
| The local model is not running | Refuses to start; states the command to start it |
| Processing is interrupted | Completed work is saved; re-running resumes |
| One paper fails mid-batch | Reported at the end; the batch continues |
| A saved file is unreadable | Names the file and the stage to re-run |
| An unanticipated fault | States plainly that the fault is in the software |

## 8.2 Pre-flight checking

A diagnostic command verifies, in seconds and before any model computation
begins, that every module loads, the model is available with an adequate context
window, all PDFs are readable, the database is writable, and that a synthetic
record can traverse every stage of the pipeline.

This exists in response to a specific incident: a missing import caused a run to
fail at the final stage, on another person's machine, after twenty minutes of
model computation had been performed and discarded. The pre-flight check detects
that entire class of fault before any time is invested.

## 8.3 Automated testing

The system carries **565 automated tests**, all passing. The majority are
regression tests written in response to specific observed failures, and each is
documented with the failure it prevents. Tests that depend on the corpus PDFs —
which cannot be redistributed — skip cleanly when those files are absent, so the
suite passes on a fresh installation.

\newpage

# 9. Operation

## 9.1 Requirements

Python 3.11 or later; a local model runtime (approximately 6 GB of disk); the
PDFs to be processed. No account, API key, or expenditure of any kind is
required.

## 9.2 Running the system

The complete workflow is three commands.

```
python pipeline/doctor.py            # pre-flight check      (seconds)
python pipeline/finish_corpus.py --go   # process every paper   (overnight)
python pipeline/export_dataset.py       # write the dataset     (seconds)
```

The middle command is unattended and resumable. Failures are collected and
reported together at the end rather than halting the batch.

## 9.3 Measured performance

**Table 9.1 — Processing time, from the complete call log**

| Measure | Value |
|:--|--:|
| Model calls logged | 424 |
| Median duration per call | 103 s |
| Total model computation | 20.3 h |
| Table stage | 397 min across 89 calls |
| Prose stage | 821 min across 335 calls |
| Approximate time per paper | 2 h |
| **Monetary cost** | **£0.00** |

In practical terms, thirteen papers constitute a single overnight run.

## 9.4 Reviewing the output

A web interface presents the review queue: only those records requiring a
decision, each with its stated reason and the relevant portion of the source
paper. Records may be corrected in place; the original value is retained and
every modification is logged.

The dataset is exported as CSV and JSON. Each row is self-contained — it can be
interpreted, and its provenance followed, without access to this software.

\newpage

# 10. Deliverables

**Table 10.1 — What has been delivered**

| Item | Description |
|:--|:--|
| Extraction pipeline | Complete source, published with installation instructions for macOS, Linux and Windows |
| Dataset | 742 measurements across 10 papers, as CSV and JSON, reproducible by one command |
| Per-paper outputs | The same records split by paper, for examining a single paper's results |
| Review interface | Web application for working through flagged records |
| Answer keys | Six independently transcribed reference sets, 233 values |
| Documentation | Operating instructions, cost analysis, results summary, and this report |
| Test suite | 565 automated tests |

\newpage

# 11. Recommended next steps

These are ordered by benefit relative to effort.

**1. Verify a sample of the output.** Selecting ten rows at random and checking
each against the cited cell in the source paper would take approximately twenty
minutes and would establish something no automated check can: whether the
extracted values are the ones a domain specialist would have wanted recorded.

**2. Work through the flagged records.** 306 records await a decision, each
presented with its reason and source context. This cannot be automated — it is
precisely the judgement the system was designed to defer to a person — but it
would convert the majority into confirmed data.

**3. Retrieve the supplementary files.** The four tableless papers hold their
results in supplementary spreadsheets. This is the largest single improvement
available to the dataset and requires no further software development.

**4. Extend the answer keys.** Only six of thirteen papers currently have one.
Additional keys would narrow the confidence interval on the recall figure and
would likely expose further extraction weaknesses.

**5. Consider a stronger model for prose.** Prose extraction is limited by the
capability of a model that runs on a laptop. If the licensing position permits
processing on external infrastructure for open-access papers, prose recall would
likely improve substantially. The verification guarantee would still not extend
to prose, so these records would remain flagged.

\newpage

# 12. Conclusion

The system meets the objective it was set. It reads polymer property data out of
scientific papers, and — the harder and more consequential half of the problem —
it establishes which of the extracted values can be trusted and states clearly
which cannot.

The measured position: 742 measurements from ten papers; 84% of the values
printed in tables recovered; 98% of the values whose provenance can be resolved
matching their source cell exactly; four records in 482 known to be incorrect.
Every one of these figures is reproducible from the delivered code by a single
command, and every individual record can be traced by hand to the cell of the
table it came from.

The most defensible property of the system is not any of these numbers. It is
that a reader who trusts none of them can select any confirmed row, read the
table, row and column it cites, and look at that cell in the paper — and reach
their own conclusion in about ten seconds. A system whose correctness rests on
the reader's ability to check it, rather than on the developer's assurance, is
the appropriate form for scientific software to take.

\newpage

# Appendix A — Complete per-paper results

**Table A.1 — All thirteen papers**

| Paper (by subject) | Tables | Records | Confirmed | Recall |
|:--|--:|--:|--:|--:|
| ESCR of recycled HDPE, short-term methods | 3 | 166 | 110 | 86% |
| Styrene–butadiene rubber characterisation | 8 | 114 | 69 | — |
| Polymer entanglement (simulation) | 3 | 137 | 64 | — |
| Commercially available PE recyclates | 2 | 106 | 14 | 100% |
| Composition and structure–property relationships | 3 | 80 | 41 | 67% |
| Recycling post-consumer PE-HD into bottles | 2 | 70 | 2 | 67% |
| Root causes of PE-HD failure in new bottles | 1 | 44 | 7 | — |
| Pipe compounds containing PE recyclates | 1 | 12 | 0 | 100% |
| Glass transition (simulation) | 0 | 9 | 0 | — |
| PP contamination in recycled PE-HD | 1 | 4 | 2 | 100% |
| Data-driven analysis of HDPE recyclate | 0 | — | — | not processed |
| Quantifying degradation in mechanical recycling | 0 | — | — | not processed |
| Anchoring ties and stress-crack resistance | 0 | — | — | not processed |

*Recall is shown only for papers with an independently transcribed answer key.
Papers with no tables and no records are reported as such rather than as zero.*

\newpage

# Appendix B — Glossary

**Answer key.** An independent transcription of every value printed in a paper's
results tables, prepared without reference to the system's output, used as the
reference against which recall is measured.

**Cell agreement.** The proportion of reported values that match the specific
table cell they cite. The system's primary correctness measure.

**Cell verification.** The automated check that resolves a record's cited
location against the reconstructed table and compares the values.

**Confirmed.** A record whose value matches its cited cell and whose material
appears in the paper. Accepted without human review.

**Context window.** The maximum quantity of text a language model can consider at
once. Exceeding it silently discards the earliest portion of the input, which is
where instructions reside — a failure mode that produces well-formed, wrong
output with no error raised.

**Grid reconstruction.** Rebuilding a table from the positions of words on the
PDF page, used because scientific tables are typically typeset without ruled
borders and are therefore invisible to conventional table extraction.

**Needs checking.** A record that could not be confirmed against a printed cell.
Carries a stated reason. Offered as a lead rather than as data.

**Recall.** The proportion of the values a paper prints that the system found.
The system's primary completeness measure.

**Roster.** The list of materials a paper studies, derived from the paper's own
tables rather than from its prose.
