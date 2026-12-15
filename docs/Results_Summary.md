# Extracting polymer property data from recycled-HDPE papers

**Status at 2 September 2026.** Written for readers who will not be running the code.

---

## What the system does

It reads a scientific paper as a PDF and produces a row of data for every
measurement printed in the paper's tables — which material, which property, what
value, and which cell of which table it came from.

It then decides, for each row, whether a person needs to look at it, and says why.

Everything is stored in one database file that can be opened in a spreadsheet or
through a small web page built for checking the results.

---

## What it has produced

Across the seven reference papers that contain tables:

| | |
|---|---:|
| Papers processed | **7** |
| Materials identified | **80** |
| Measurements extracted | **482** |
| Distinct properties | **56** |

Of those 482 measurements:

* **176 are accepted without a human**, and **every one of them has been checked
  against the exact cell of the exact table it came from.** Not "looks plausible" —
  the number in the record is the number printed in that cell.
* **306 are flagged**, each with a reason a reviewer can act on.
* **0** belong to a material that does not appear in the paper.

The rule is deliberately one-sided: **a missing measurement is acceptable, a wrong
one is not.** Anything that cannot be confirmed against the printed table is
flagged rather than trusted, even when it is probably right. That is why the
flagged pile is larger than the accepted one.

Of the 306 flagged:

* **4** disagree with the cell they cite — the extraction got that one wrong, and
  the system says so rather than letting it through.
* **214** come from the paper's running text, where there is no cell to check
  against. They are not suspect; they are unconfirmable by this method.
* the rest could not be located in a table well enough to confirm, or are values
  from recipe and supplier-data tables — correct numbers that are not this paper's
  own measurements.

**The flagged pile is not a pile of errors.** Only 4 of 482 records are known to be
wrong. The other 302 are flagged because the system refuses to certify what it has
not checked.

The properties are the ones the group asked for: strain hardening modulus,
natural draw ratio, density, crystallinity, melt volume rate, melting peaks, and
composition.

---

## How accurate is it

Accuracy is measured against an **answer key** for each paper — a transcription of
what that paper's tables actually print, produced independently of the extraction
so it cannot flatter it. The method was checked by having it reproduce a key that
had been transcribed by hand: it recovered 91% of it, and the difference was
explained (the same material is named two different ways in different tables of
that paper).

**Across the six papers with an answer key, the system recovers 196 of the 233
values printed in their tables — 84%.** Per paper:

| Paper | Values in tables | Recovered |
|---|---:|---:|
| Application of short-term methods (ESCR of recycled HDPE) | 129 | 84% |
| Assessment of Commercially Available PE Recyclates | 33 | **100%** |
| Short- and Long-Term Performance of Pipe Compounds | 10 | **100%** |
| The effect of PP contamination in recycled HDPE | 4 | **100%** |
| Characterization of Composition and Structure–Property | 51 | 67% |
| One step closer to circularity (shampoo bottles) | 6 | 67% |

Every figure on this page comes from `python pipeline/report.py` and
`python pipeline/export_dataset.py`, which read the stored results rather than
being written down. Anything not reproducible from those two commands does not
belong here.

**Does the value match the cell it says it came from?** This is the strongest
check, and it needs no answer key at all: the record cites a table, a row and a
column, the table is on the page, so the claim is looked up rather than trusted.

| | Records | Cell locatable | Agree |
|---|---:|---:|---:|
| The seven HDPE papers | 482 | 211 | **98%** |
| All ten extracted papers | 742 | 374 | 91% |

Six of the seven HDPE papers verify at 100%. The lower all-papers figure is the
three simulation papers supplied as an outside test — the honest number for
unfamiliar input, and the more informative of the two.

A record is "not checked" when the value appears in the paper but the specific
cell could not be located — most often a table this system reconstructs
differently from how the publisher laid it out. Those records are reported as
unverified rather than dropped or presented as confirmed.

### What the recall figure does and does not cover

Recall is measured against answer keys transcribed from **tables**, so it says how
well the system reads tables and nothing about how well it reads running text.
There is no equivalent key for prose, which is why the prose records are all
flagged rather than scored: the system cannot check them, so it does not claim
them.

Four of the thirteen papers have no tables at all. For those the table pass is not
the relevant measure, and the prose pass is all there is.

Three of the thirteen have not been run at all.

### One thing found late, worth recording

The prose pass had been run on five papers and its output was sitting unused.
`--load` only ever opened `table_records.json`, so 1,456 extracted prose records
had been paid for, never merged, never trust-checked, and never reported — and
every summary of this project, including earlier versions of this page, said the
prose pass "has not been run". It had. Loading both files raised the corpus from
520 records to 742 and recall from 83% to 84%, without a single model call.

The lesson is the project's own recurring one in a new place: a number that comes
from a pipeline stage is only as honest as the stage's assumption about what it
was given.

**Tested on a paper held out of the design.** Every rule in the system was worked
out by studying the ten papers above, which risks a system that describes those ten
rather than scientific tables in general. A paper never used during development was
run through it: all seven of its tables were found and read, and the three
materials it studies were identified correctly. Two faults surfaced and were fixed
— scientific notation (`1.34 × 10⁵`) was not being recognised as a number, and a
misaligned heading produced two nonsense material names.

---

## What it cannot do, and why

**Four of the thirteen papers have no tables at all.** Their data is in separate
"supplementary information" files that were never downloaded — one of them is a
spreadsheet with the mean mechanical properties of all 23 materials it studies.
The system reports these papers as *no tables* rather than scoring them zero,
because "we found nothing" and "there is nothing here to find" are different
results and should not look the same.

Retrieving those files is the single largest available improvement, and it needs
no artificial intelligence at all — the data is already in spreadsheet form.

**Prose is collected but never certified.** 214 measurements stated only in the
running text are in the dataset, and every one of them is flagged. The reason is
structural rather than fixable: a value quoted from a sentence has no cell to be
checked against, so the strongest guarantee this system offers does not apply to
it. The local model is also weaker here — it invents material names and repeats
itself — which is why prose records are offered as leads for a person to confirm
rather than as results.

**It does not read figures.** Several papers present their results only as charts.

---

## What a reviewer sees

The review page shows only the records that need a decision — currently 306 of
482 — each with the reason it was flagged, the value, and the part of the paper it
came from, so a judgement takes seconds rather than minutes. The most common
reasons, in the order they are presented:

1. **A value from a table of literature or supplier data** (38). The number is
   correct but belongs to somebody else's work, and recording it silently would
   credit another paper's measurements to these authors.
2. **A composition rather than a measurement** (41) — how a blend was made, not
   something measured about it.
3. **A measured value worth spot-checking** (42).

Rejected records are kept and marked rather than deleted, so the judgement is
recorded alongside the data.

---

## How long it takes

About **45 minutes for the whole corpus** on a laptop, with no cost, running a
language model locally. Re-checking already-extracted papers takes seconds.

---

## An honest note on the earlier result

An earlier version of this work reported **100% precision**. That figure came from
one paper, and the rule behind it required a measurement to appear both in a
table and in the surrounding prose.

Exactly one of the ten papers writes that way. On the next paper the same rule
kept 4 records out of 294, and on the one after that it kept none out of 419 —
not because the extraction had failed, but because the rule was asking for
something most papers do not provide.

The system was rebuilt around what a value *is* and where it came from, rather
than whether two passes happened to agree. Every figure quoted above is measured
across multiple papers, and the reporting tool refuses to produce a corpus-wide
number until enough of the corpus has actually been measured.

---

## Suggested next steps

1. **Download the supplementary files** for the three papers that have none of
   their data in the PDF. Likely the largest single gain, and no model needed.
2. **Review the 306 flagged records** — a morning's work, and it turns the
   dataset into something citable.
3. **Confirm the six DOIs** that were looked up by title rather than supplied. A
   wrong DOI attributes data to the wrong paper and nothing downstream detects it.
4. **Revisit prose extraction only with a stronger model.** The reasons it fails
   are documented; it is not a code problem.
