# Paper-by-paper observations

Why this document exists: the extraction system scores 100% precision on one
paper and produces almost nothing on the next two. That is not a bug in the
extraction — it is a rule about *what to keep* that was designed by looking at a
single paper. Before changing the rule, the papers themselves need to be looked
at, one at a time, and their differences written down.

The question each entry answers: **what would a rule have to cope with, to work
on this paper?**

Filled in as we go. An empty section means not yet examined, not "nothing to
say".

---

## How the current rule works, and where it fails

The system reads each paper twice:

* **text pass** — reads the prose in chunks, pulls out measurements
* **table pass** — finds the printed tables and reads the values out of them

`--strict` keeps a record only when **both** passes found the same measurement
independently. Anything found by only one pass is set aside.

Measured so far:

| Paper | text pass | table pass | kept by `--strict` |
|---|---:|---:|---:|
| Application of short-term methods (Gobetti) | 346 | 143 | **62** |
| One step closer | 263 | 31 | **4** |
| Root causes | 355 | 64 | **0** |

The 62 from Gobetti were checked by hand and none were wrong. That is the whole
basis for the current design — and Gobetti turns out to be the paper where its
tables and its prose happen to report the same properties for the same named
materials. Where that coincidence does not hold, the rule keeps nothing.

---

## The corpus

Ten papers. Page counts are from the PDFs; DOIs from `corpus/dois.json`
(six were looked up by title and still need checking against Tom's list).

| # | Paper | Pages | DOI | Run yet? |
|---|---|---:|---|---|
| 1 | A data-driven analysis of HDPE post-consumer recyclate for sustainable bottle packaging | 11 | 10.1016/j.resconrec.2024.107538 | no |
| 2 | Application of short-term methods to estimate the ESCR of recycled HDPE *(Gobetti — reference set)* | 13 | 10.1007/s10965-020-02332-w | **yes** |
| 3 | Assessment of Commercially Available Polyethylene Recyclates for Blow Molding Applications | 17 | 10.3390/polym15010046 | no |
| 4 | Characterization of Composition and Structure–Property Relationships of Commercial Post-Consumer PE and PP Recyclates | 23 | 10.3390/polym13101574 | no |
| 5 | Defining quality by quantifying degradation in the mechanical recycling of polyethylene | 8 | 10.1038/s41467-024-52856-8 | no |
| 6 | One step closer to circularity: recycling post-consumer PE-HD into shampoo bottles | 17 | 10.1007/s10163-025-02464-5 | **yes** |
| 7 | Root causes of post-consumer HDPE failing in new bottles | 11 | 10.1016/j.resconrec.2024.107776 | no* |
| 8 | Short- and Long-Term Performance of Pipe Compounds Containing PE Post-Consumer Recyclates | 15 | 10.3390/polym14081581 | no |
| 9 | The effect of PP contamination in recycled HDPE (rPE-HD) from post-consumer bottle waste | 10 | 10.1016/j.wasman.2020.10.011 | no |
| 10 | Anchoring ties: improving ESCR in HDPE with styrenic triblock copolymer | 7 | 10.1021/acsapm.4c02936 | no |

\* Root causes completed a run but produced zero records, so there is nothing to
score against.

There is also `McLauchlin (2023), Improving the performance of post-consumer
resin feedstocks for rigid packaging applications` as a `.docx` rather than a
PDF. Not in the ten; noted because a Word input is a different problem again.

---

## What to record for each paper

The same six things every time, so the papers can be compared rather than just
described:

1. **Tables** — how many, and what each one reports
2. **Prose measurements** — what the text states that no table repeats
3. **Overlap** — is any measurement in both places? This is what `--strict` needs
4. **Material naming** — what the samples are called in tables vs in the text
5. **Where the data really lives** — tables, prose, figures, or supplementary
6. **What this paper would break** — the rule change it forces

---

## 1. A data-driven analysis of HDPE post-consumer recyclate for sustainable bottle packaging

11 pages · `10.1016/j.resconrec.2024.107538` · not run

**Tables — none. Not one.** No table regions detected, and no `Table 1` caption
anywhere in the text. Seven figures, ten embedded images.

**There is almost nothing numerical in the paper at all.** Across 66,000
characters, only **16 numbers carry a unit** — nine of them bare percentages.
For comparison, Root causes has 28 uncovered numbers in its prose alone.

**Why: this is a statistics paper, not a measurement paper.** It studies 23 PCR
resins using six techniques (FTIR, DSC, TGA, rheology, mechanical, colour), but
the paper reports *correlations and principal components*, not values. The
individual measurements are the input to the analysis, not its output.

**And the values that do exist are in a file we don't have.** The paper points
repeatedly to supplementary information:

> "A breakdown of these features can be seen in **Table S2** in the supplementary
> information."
>
> "The mean values of the mechanical testing data can be seen in **Table S11** in
> the SI."

`Table S11` is precisely the dataset the project wants — mean mechanical
properties for all 23 resins — and it is not in the PDF. Also cited: `Table S5`
(PP contamination), `Table S8` (strain hardening linearity), `Figs. S4, S6, S7`.

**Material naming:** the paper does not name individual samples in the prose at
all. It refers to `PCR` (60 mentions) as a class, with only three numbered
instances (`PCR 8`, `PCR 11`, `PCR 15`) appearing once each. There are 23 resins
and no roster to extract.

**What this paper breaks:**

1. **`--strict` produces zero, and here that is genuinely correct** — unlike Root
   causes, there is almost nothing to find. Any rule will yield near-nothing.
2. **A paper can be highly relevant and still contain no extractable data.** This
   is exactly the kind of paper the group wants covered, and the answer is not a
   better prompt — it is the supplementary file.
3. **The corpus is not homogeneous in a way that matters for reporting.** Judging
   the system by "records per paper" will make this paper look like a failure
   when the honest description is "the data is in a file nobody downloaded".

**Carry forward:**

* The system needs to **distinguish "found nothing" from "there is nothing"**,
  and say which. A paper with no tables and 16 numbers should be reported as
  *out of scope*, not as a low score.
* **Supplementary information should be checked for the other nine papers.** If
  `Table S11` matters here, SI tables may hold data elsewhere too — and they are
  usually separate PDFs or spreadsheets, which the pipeline does not currently
  look for.

## 2. Application of short-term methods to estimate the ESCR of recycled HDPE (Gobetti)

13 pages · `10.1007/s10965-020-02332-w` · **the reference set** · run, scored by hand

**Tables — 3, and they carry the paper.**

| Table | Page | Reports |
|---|---|---|
| 1 | 3 | Recipe, density, melt volume rate, melt flow rate |
| 2 | 4 | Thermal behaviour — melting peaks, crystallinity, SIS ratio |
| 3 | 5 | Mechanical — natural draw ratio, strain hardening modulus |

Between them these three tables cover every property the paper measures, for
every sample, in a regular grid.

**Material naming — consistent, and that is the important bit.** The tables name
30 samples: `R-HDPE 1` … `R-HDPE 14`, `HDPE 1` … `HDPE 11`, `HDPE IM`,
`R-HDPE IM`, `PE 100`, `PE100 + R-LDPE`. The prose uses those same names. A
reader moving between the table and the discussion never has to translate.

**Overlap — 71 of 110.** Comparing (sample, property) pairs:

| | pairs |
|---|---:|
| in the text pass | 135 |
| in the table pass | 110 |
| **in both** | **71** |

Nearly two thirds of what the tables print is also stated in the prose. This
paper *narrates its own tables* — the results section walks through the values
sample by sample. That is the behaviour the whole `--strict` design was built on.

**What the run produced:** 213 merged records — 62 found by both passes, 95 by
text only, 56 by tables only. The 62 confirmed were checked by hand: all correct.

Confirmed records spread evenly across all 8 properties (9 density, 9 melt
volume rate, 9 low-temperature melting peak, 8 each for most of the rest), which
is what you would expect when the mechanism is a table being echoed in prose.

**Where the text pass went wrong.** 63 of its 346 records name a sample that
appears in no table. Some are legitimate — `PE100` (16) and `R-LDPE` (11) are
real reference materials discussed but not tabulated. Others are not:
`R-HDPE 15`, `R-HDPE 20`, `R-HDPE 25`, `R-HDPE 30`, `R-HDPE 35`, `R-HDPE 100`.
The paper has 14 R-HDPE samples. These are the model reading numbers out of
phrases like "R-HDPE 1-7" or "25% R-HDPE" and turning them into sample names.
Cross-checking against the tables removes all of them, which is exactly why the
62 came out clean.

**What this paper would break: nothing — and that is the problem.** It satisfies
every assumption the current rule makes. Tables cover all properties, prose
repeats the tables, names match across both. It cannot show us where the rule
fails, which is why its 100% precision was never evidence that the rule
generalises.

**Carry forward:** the useful signal here was not "two passes agree". It was
*"the sample name appears in a table"* — that alone eliminated every fabricated
material. Worth testing as a rule in its own right.

## 3. Assessment of Commercially Available Polyethylene Recyclates for Blow Molding Applications

17 pages · `10.3390/polym15010046` · not run

**Tables — 2, both clean results tables. Detected correctly.**

| Table | Page | Reports |
|---|---|---|
| 1 | 8 | Melting temperature and enthalpy, untreated vs tempered |
| 2 | 10 | Tensile modulus, yield stress, strain at yield/break, Charpy impact |

12 figures carry the ESC results.

**Material naming is the cleanest in the corpus.** Four samples, unambiguous, no
variants: `vPE-1`, `vPE-2` (virgin), `rPE-A`, `rPE-B` (recycled). Used
identically in tables and prose.

*Note:* `rPE-A` and `rPE-B` also appear in **Root causes** (paper 7), where they
are likewise genuine. Same naming convention, different studies — a reminder that
a name being real in one paper says nothing about another.

**A new structural problem: these tables are transposed.** Samples are
**columns**, properties are **rows**:

```
                              vPE-1    vPE-2    rPE-A    rPE-B
Tensile modulus [MPa]          977     1020      939      914
Yield stress [MPa]            25.2     28.7     24.8     25.3
```

Gobetti's tables run the other way — one row per sample. The extractor records
locations as *"Table 3, row R-HDPE 8, column Density"*, which assumes samples are
rows. On this paper that description is inverted, and the review queue's evidence
pointer would send a human to the wrong cell.

**And the decisive finding: the prose does not repeat the table values.**

| | Table 1 | Table 2 |
|---|---:|---:|
| distinct values printed | 25 | 34 |
| of those, also stated in the prose | 7 | 11 |

But every one of those apparent matches is a coincidence — they are uncertainty
figures like `0.2`, `0.8`, `3.0` that occur by chance elsewhere in the text. Not
one substantive value (`977`, `1020`, `132.0`, `212.9`) appears outside its
table. The results section discusses trends and refers the reader to the table
rather than reciting numbers.

**So `--strict` would score approximately zero here too** — on a paper with two
well-formed results tables, four cleanly named samples, and no ambiguity
whatsoever. This is the strongest evidence yet that the rule is measuring the
wrong thing: this paper is *easier* than Gobetti in every respect except the one
the rule happens to test.

**No supplementary information** referenced — everything is in the PDF.

**What this paper breaks:**

1. **Cross-pass agreement fails on a clean, well-structured paper.** It is not
   about messy data or hallucination; the prose simply does not duplicate tables.
   Gobetti's habit of narrating its own tables is the exception.
2. **Table orientation is not fixed.** Any rule that reasons about "the row for
   this sample" is wrong half the time.

**Carry forward:** a value read out of a well-formed table, for a sample named in
that table's header, is trustworthy *on its own*. Requiring the prose to confirm
it adds nothing here and costs everything. The table pass needs to detect
orientation rather than assume it.

## 4. Characterization of Composition and Structure–Property Relationships of Commercial Post-Consumer PE and PP Recyclates

23 pages · `10.3390/polym13101574` · not run · longest paper in the corpus

**Tables — 3 detected. Only one of them contains this paper's measurements.**

| Table | Page | What it actually is | Safe to extract? |
|---|---|---|---|
| 1 | 2 | Typical property ranges for virgin PE/PP, **taken from references [16,19,20]** | **No — other papers' data** |
| 2 | 3 | Supplier **technical data sheet** values for the sample materials | **No — manufacturer claims** |
| 3 | 11 | Mean DSC results measured in this study | **Yes** |

**This is a provenance problem, and it is new.** Every check the system currently
runs asks *"is this value really printed in the paper?"* — and for Tables 1 and 2
the answer is yes. They would sail through. But recording them attributes other
people's numbers, and a supplier's marketing spec, to this paper's authors.

Table 1's caption says it outright: *"Data are taken from [16,19,20]."* Its row
labels are `PE-HD`, `PE-LLD`, `PE-LD` — polymer **classes**, not samples. Storing
"PE-HD has density 0.94–0.97" as a measurement is simply wrong.

**A second new problem: most values are not values.**

| | Ranges (`0.94–0.97`) | Comparators (`≤3`, `≥0.945`) |
|---|---:|---:|
| Table 1 | 23 | 1 |
| Table 2 | 6 | 12 |
| Table 3 | 0 | 0 |

Tables 1 and 2 are almost entirely ranges and bounds. The schema has
`value_comparator`, `value_low` and `value_high` fields, so it can represent
these — but a range is not a measurement, and averaging or comparing them
alongside real values would be misleading.

Table 3, the genuine results table, contains no ranges at all. **That is a usable
signal:** measured data is stated as single values with uncertainties; reference
and datasheet data is stated as ranges and bounds.

**Material naming — clean and consistent.** Ten samples: `rPE-A`, `rPE-C`,
`rPE-D`, `rPE-E1`, `rPE-E2`, `rPE-F`, `rPP-A`, `rPP-C`, `rPP-D`, `rPP-F`.
Identical in Tables 2 and 3. `rPE-A` recurs from papers 3 and 7 again.

**Table 3 is also transposed** — properties (Tm1, ∆Hm1, Tc1 …) across the top,
samples down the side, with a separate units row beneath the header. Two header
rows, which the "row X, column Y" location format handles poorly.

**What this paper breaks:**

1. **"Printed in the paper" is not the same as "measured by this paper."** The
   system has no concept of provenance and would happily record literature ranges
   and supplier specs as results.
2. **11 of 24 numeric table entries in Tables 1–2 are ranges or bounds.** A rule
   that keeps everything a table prints will fill the dataset with things that
   are not measurements.

**Carry forward:**

* A table needs a **type** before its contents are trusted: *results*,
  *reference data*, *specification*, or *recipe* (as in Root causes). Caption
  wording gives it away — "Data are taken from", "technical data sheets",
  "Mean values of … derived from DSC".
* **Ranges and comparators should be kept but marked**, never mixed with measured
  values. The fields already exist.

## 5. Defining quality by quantifying degradation in the mechanical recycling of polyethylene

8 pages · `10.1038/s41467-024-52856-8` · not run · *Nature Communications*

**Tables — none.** No table regions, no `Table` caption anywhere. Five figures.

**The second paper in the corpus with nothing to extract from tables**, after
paper 1. Both are the "analysis" style — the argument is carried by figures, and
the numbers behind them live elsewhere.

**All the data is in a source-data file that we do not have.** The data
availability statement:

> "All data generated and analysed during this study are included in this
> published article and its **supplementary information**. All data generated in
> this study are provided in the **source data file** provided with this paper."

A Nature source-data file is typically an Excel workbook with one sheet per
figure — that is, exactly the tabular data the project wants, in the most
machine-readable form the corpus offers. It is a separate download and the
pipeline never looks for it.

The paper also defers analysis to *"section 10 of the supplementary
information"*.

**Only 46 numbers carry units** in 46,000 characters, and 45 of those are bare
percentages and temperatures. One melt flow rate.

**No sample roster.** The paper discusses `HDPE` and `PCR` as categories (26 and
17 mentions), with `PCR 1`, `PCR 4` and `HDPE47` appearing once each. There is no
enumerable list of samples to build a roster from, so the two-pass design's first
stage has nothing to find.

**A practical problem for the review queue: the figures are vector graphics.**
Eight pages contain only 2 embedded raster images despite 5 figures. The evidence
panel in the review app renders a cropped image of the source region; on a
vector-drawn chart there is no image to crop. This affects any paper where the
evidence is a figure rather than a table.

**What this paper breaks:**

1. **Confirms paper 1's finding on a second, unrelated paper** — a genuinely
   relevant study can contain almost no extractable values. Two of ten is a
   pattern, not an outlier.
2. **The most valuable data in the corpus may be the data we are not reading.**
   A source-data workbook needs no LLM at all; it needs downloading and parsing.
3. **Figure-based evidence has no image to show a reviewer.**

**Carry forward:**

* Papers with no tables and no roster should be **classified as such up front**
  and reported separately — not scored as if extraction failed.
* **Check every paper for supplementary and source-data files.** Papers 1 and 5
  both point at them explicitly. This may be a larger win than any prompt change.

## 6. One step closer to circularity: recycling post-consumer PE-HD into shampoo bottles

17 pages · `10.1007/s10163-025-02464-5` · run — **4 records kept of 294 found**

**Tables — 2, both real results, both small.**

| Table | Page | Reports | Values printed |
|---|---|---|---:|
| 1 | 7 | Strain hardening modulus, longitudinal vs transverse | 4 |
| 2 | 13 | Mechanical — Et, εB, σγ by cutting orientation | 15 |

19 values in total across the whole paper's tables. Nine figures carry the rest.
Compare Gobetti's three tables, which between them hold the entire dataset.

**A new failure, and the most important one so far: the paper has essentially one
material, described a dozen ways.**

This study follows a single recycled feedstock through a process — flakes, then
regranulate, then bottles. The prose refers to the same stuff as `rPE-HD`,
`rPE-HD flakes`, `rPE-HD regranulate`, `rPE-HD bottles`, `EBM rPE-HD bottles`.
Those are process stages, not different samples, and nothing in the paper
declares which are meant to be distinct.

The model then generates its own variants on top:

| Text sample name | records | In the paper? |
|---|---:|---|
| rPE-HD flakes | 48 | yes |
| rPE-HD | 39 | yes |
| rPE-HD regranulate | 38 | yes |
| **rPE-HD regranulate pellets** | 33 | **no — invented** |
| rPE-HD bottles | 25 | yes |
| **EBM rPE-HD bottle walls** | 24 | **no — invented** |
| EBM rPE-HD bottles | 11 | yes |
| **EBM rPE-HD bottle walls (pinch seam)** | 9 | **no — invented** |
| **rPE-HD produced bottles** | 5 | **no — invented** |

The invented ones are not fabrications in the Gobetti sense — there is no
imaginary `R-HDPE 15` here. They are *paraphrases*: real descriptions of the real
material, worded slightly differently from the paper. A name check against the
paper's text catches them, but arguably shouldn't, because the underlying
measurement is fine.

**Meanwhile the tables use a completely different naming axis.** Table row
labels are `New`, `Recycled`, `New Bottle`, `Recycled Bottle`, `Parallel cut`,
`Orthogonal cut` — bottle type and cutting orientation, not material identity.

So the two passes cannot match: the text says "rPE-HD regranulate", the table
says "Recycled". Same material, no shared string. **4 shared (sample, property)
pairs out of 54 text and 18 table** — and those 4 are exactly the 4 records that
survived.

**The table pass also misread its own output.** Its most common "property" is
`Mean ± Std. Dev` (12 records) — a column header treated as a measurement — and
`< Gp> in MPa` carries the unit inside the property name. Table 2 reported 180%
coverage (27 values extracted from 15 printed), which means duplicates.

**What this paper breaks:**

1. **Cross-pass matching on sample name is fragile even when both passes are
   right.** Nothing was hallucinated in the mechanical data; the two passes
   simply used the paper's two different vocabularies.
2. **A strict name check would reject correct data.** `EBM rPE-HD bottle walls`
   is a true description of the sample. Rejecting it loses 24 good records.
3. **Sample identity is not always well-defined.** Gobetti and Root causes both
   have numbered, enumerable samples. This paper has one material in several
   states, and no canonical list to match against.

**Carry forward:** matching needs to tolerate paraphrase — `rPE-HD regranulate`
and `rPE-HD regranulate pellets` should be the same sample. Exact string equality
is doing real damage here. Also: the table pass needs a guard against treating
column headers (`Mean ± Std. Dev`) as properties.

## 7. Root causes of post-consumer HDPE failing in new bottles

11 pages · `10.1016/j.resconrec.2024.107776` · run — **produced 0 records**

**Tables — 1, and it contains no measurements.**

| Table | Page | Reports |
|---|---|---|
| 1 | 3 | BPE content, UPE content, PP content, twin-screw extrusion passes |

That is a *formulation recipe* — how each blend was made. It is the experimental
design, not a result. The table pass read it correctly and thoroughly: 64 of the
66 printed values, 97% coverage.

**All the measured results are in the six figures and the prose.** The paper has
`Fig. 1` … `Fig. 6` and no results table at all.

**This is why `--strict` returned nothing, and it is not a failure of
extraction.** The rule asks for a measurement to appear in both the table pass
and the text pass. The only table holds composition; the text holds strain
hardening modulus, melt flow rate, molecular weight, yield stress, ESCR. There
is no measurement that could possibly be in both. The intersection is empty by
construction.

The text pass did its job — 355 records across the properties the group actually
wants:

| Property | records |
|---|---:|
| strain hardening modulus | 129 |
| melt flow rate | 48 |
| weight average molecular weight | 27 |
| yield stress | 26 |
| environmental stress cracking resistance | 25 |
| molecular weight distribution | 17 |
| elongation at break | 16 |

All 419 were discarded.

**Material naming — the two passes are describing different worlds.** The table
names 6 blends: `R1, R2, R3, U25, U40, U70`. Only 28 of the 355 text records use
one of those names. Checking every name the text pass produced against the actual
words of the PDF:

| Name | records | Appears in the paper? |
|---|---:|---|
| UNRESOLVED | 56 | placeholder — the model could not attribute the value |
| rPE-A | 40 | yes |
| **R-HDPE 8** | **32** | **no — this is a Gobetti sample name** |
| rPE-B | 27 | yes |
| U0X1, U0, U0X0, U100 | 61 | yes |
| R1, R2, R3 | 28 | yes |
| **rHDPE 15, B15, PCR1** | 21 | **no — invented** |

`R-HDPE 8` appearing 32 times is worth dwelling on. It is the most-cited sample
in Gobetti and does not occur anywhere in this paper. The model is not copying
from a cache — each paper has its own — it is producing a name that *looks* like
a recycled-HDPE sample because that is what such names look like. Check 0 caught
25 such names here.

**What this paper breaks:**

1. **"Both passes agree" cannot be the rule.** A paper whose only table is a
   recipe will always score zero, no matter how good the extraction is.
2. **"Sample name appears in a table" also fails here** — the carry-forward from
   Gobetti. Only 28 of 355 records name a table sample, and the paper's real
   materials (`rPE-A`, `rPE-B`, `U0X1`) are named only in prose and figures.
3. The check that *does* work on this paper is the plainest one: **does the
   sample name appear anywhere in the paper's text?** That flags every invented
   name here — `R-HDPE 8`, `rHDPE 15`, `B15`, `PCR1` — and keeps every real one.

**Carry forward:** the trustworthy signal may be "name verified against the
paper's own words" (check 0, which already exists) rather than any form of
cross-pass agreement. Needs testing on Gobetti: would it have caught
`R-HDPE 15/20/25/30/35/100` there? Those *are* absent from the paper, so it
should.

## 8. Short- and Long-Term Performance of Pipe Compounds Containing PE Post-Consumer Recyclates

15 pages · `10.3390/polym14081581` · not run (was 3rd in the stopped batch)

**Tables — 1, and it is a recipe. Exactly the Root causes situation.**

| Table | Page | Reports |
|---|---|---|
| 1 | 3 | *"List of compounds and their respective amounts of blending partners"* |

```
          PE100-RC   rPE-A   rPE-B
             m%       m%      m%
A25          75       25       -
A50          50       50       -
B75          25        -      75
```

Blend formulations, not measurements. Nine figures carry every result.

**This is the second paper whose only table is a recipe** (with Root causes), so
`--strict` would return **zero** here as well — for the same structural reason.
Two of ten is no longer an accident.

**But unlike paper 1 and paper 5, there is real data in the prose.** 95 numbers
carry units, and they are the right ones:

| Unit | count |
|---|---:|
| MPa | 27 |
| g/10 min | 29 |
| % | 16 |
| °C | 11 |
| kJ/m² | 10 |

Topic mentions confirm it: crack growth (22), CRB (11), yield stress (9), melt
flow (5). **This paper has extractable measurements — they are simply not in a
table.** Discarding it produces nothing while the data sits in the text.

That distinction matters, and the current system cannot make it:

| Paper | Only table is a recipe | Numbers in prose | Correct outcome |
|---|---|---:|---|
| 5 Defining quality | no tables at all | 46, mostly bare % | little to extract |
| 7 Root causes | yes | 28 uncovered | **extract from prose** |
| 8 Pipe Compounds | yes | 95 | **extract from prose** |

**Material naming is excellent, and comes from the recipe table.** Six compounds
`A25, A50, A75, B25, B50, B75`, plus the three ingredients `PE100-RC` (50
mentions), `rPE-A` (30), `rPE-B` (27). All used consistently in the prose.

**This is the key insight the recipe tables offer.** A recipe table is useless as
a source of *measurements* but is the single best source of the **sample
roster** — it is the authoritative, complete list of what was made, printed in
structured form. Root causes' Table 1 gives `R1, R2, R3, U25, U40, U70` the same
way.

Pass A currently builds the roster by asking the model to read the prose, which is
where `R-HDPE 8`, `B15` and `PCR1` were invented. The recipe table would have
given it the exact list for free.

**`rPE-A` / `rPE-B` appear again** — now in papers 3, 4, 7 and 8. Four different
studies, same convention, different materials each time. Any cross-paper name
matching would be actively harmful.

**What this paper breaks:**

1. **"No results table" must not mean "no records".** Papers 7 and 8 both have
   plenty of prose data and would both score zero.
2. **Table type determines its use, not whether to use it.** A recipe table
   should feed the roster, not the measurements.

**Carry forward:** build the sample roster from recipe/formulation tables where
one exists, and fall back to the prose only when it does not. This directly
attacks the fabricated-material problem, which was the original reason for
`--strict`.

## 9. The effect of PP contamination in recycled HDPE (rPE-HD) from post-consumer bottle waste

10 pages · `10.1016/j.wasman.2020.10.011` · not run

**Tables — 1, and it is a fourth kind again: a materials key.**

> *Table 1. Used materials, sample specifications and abbreviation.*

```
Recycled extrusion blow molded PE-HD from detergent bottle bodies   rPE-HD   0.34a
Recycled injection molded PP from detergent bottle cups             rPP      >20b
Olefin Block Copolymer (OBC) as a Compatibilizer                    C        0.53b
Virgin PE-HD (Blow Molding Grade)                                   vPE-HD   0.4a
```

Not a recipe, not results, not reference data — it maps full descriptions to
abbreviations, and carries one property (MFI) as a bonus. **It is the perfect
roster source**, better than a recipe table, because it gives both the canonical
short name and the long description the prose might use instead.

We now have four distinct table types across the corpus: **results** (Gobetti,
papers 3 & 4), **recipe** (papers 7 & 8), **reference/specification** (paper 4),
and **materials key** (this one).

**A table-detection bug, clearly visible here.** The region the detector returned
starts eight lines *before* the caption, capturing the tail of the methods
section:

> "10 mm/min test speed … 2 J hammer and 15 g … 2.4. Scanning electron microscopy
> (SEM) | **Table 1** | Used materials, sample specifications …"

Those stray lines contain numbers with units — `10 mm/min`, `2 J`, `15 g` — that
sit inside the text handed to the model as "the table". Any of them could be
returned as a measured value with a table location attached, which would then
look like high-confidence data. This is very likely the source of the junk
properties seen in paper 6 (`Mean ± Std. Dev`) and the 180% over-coverage there.

**Values carry footnote letters glued to them.** `0.34a`, `>20b`, `0.53b`,
`0.4a` — and throughout the paper: `2000b`, `1a`, `2c`, `3b`, `4c`. `0.34a` is
not a number, and naive parsing either fails or silently drops the letter.

Worse, **the letter is the provenance marker** — it distinguishes values the
authors measured from values taken from a supplier data sheet (the text confirms
*"data sheet, the OBC has a melting point 118 °C"*). So the very character that
breaks parsing is the one carrying the information paper 4 showed we need.

**Sample naming is compositional and hard.** Base materials are clean (`rPE-HD`,
`rPP`, `C`, `vPE-HD`), but the blends are written as `2C`, `4C`, `6C`, `8C` —
percentage of compatibiliser — alongside `rPE-HD/rPP` and prose forms like
`50% PP`. A short token like `8C` is easy to miss and easy to invent.

**Only 42 numbers carry units in the prose, 40 of them bare percentages** — and
most of those percentages are compositions, i.e. part of the sample identity
rather than measurements. Seven figures hold the results. Supplementary material
is referenced for the storage-modulus plots.

**What this paper breaks:**

1. **Table regions bleed into surrounding prose**, so "found in a table" is not
   currently a reliable claim — which matters a great deal if the redesign is
   going to trust tables more.
2. **Numbers are not always plain numbers.** Footnote letters must be stripped
   *and* retained as provenance.
3. **Sample identity can be compositional** (`8C`, `50% PP`), where the name and
   the measurement are the same string.

**Carry forward:** fix the table-boundary detection before leaning on tables. A
rule that trusts table values is only as good as the region boundaries.

## 10. Anchoring ties: improving ESCR in HDPE with styrenic triblock copolymer

7 pages · `10.1021/acsapm.4c02936` · not run · *ACS Applied Polymer Materials*

**Tables — none.** No table regions, no `Table` caption. Five figures. Shortest
paper in the corpus at 29,878 characters — under half of most others.

**Third paper with no tables at all** (with papers 1 and 5). That is 3 of 10 —
`--strict` cannot return anything for nearly a third of the corpus, and no
adjustment to the rule changes that.

**Only 20 numbers carry units** in the entire paper: 12 temperatures, 4
percentages, 4 melt flow rates. This is an ACS letter-format paper — dense,
short, and it defers everything to Supporting Information (8 references to it):

> "compounding, sample preparation, and characterization is summarized in the
> **Supporting Information**"
>
> "based on Differential Scanning Calorimetry (DSC) results (**Supporting
> Information**)"

**A third paper pointing its data at a file we do not have**, after papers 1 and
5. The pattern is now unmissable: the three papers with no tables are precisely
the three that put their data in supplementary files. The tables did not vanish —
they moved.

**ESCR is the paper's central measurement** (29 mentions of ESCR / F50 / failure
time), which is exactly what the group wants. And it is almost entirely
unextractable from the PDF, because Figure 1b presents it **normalised**:

> "Figure 1b shows the ESCR results **normalized as U0 = 100**"

So even reading the figure yields relative values against an arbitrary baseline,
not measurements in hours.

**No sample roster of any kind.** `HDPE` appears 51 times as a bare word; the
five grades studied are never given short names in the text. There is nothing for
pass A to enumerate, and any sample name the model produces here will be
invented — as it was in Root causes.

**Compositions are ranges inside prose**: *"25−35 wt % of A, 30−40 wt % of B"* —
the same range problem as paper 4, but in running text rather than a table.

**What this paper breaks:**

1. **Confirms the no-tables / data-in-SI pattern on a third paper.** 3 of 10.
2. **A paper can be squarely on-topic and still yield almost nothing**, even with
   a perfect extractor, because its numbers are normalised into figures.
3. **No roster means fabricated names are guaranteed**, not merely likely. The
   roster check needs a "this paper has no enumerable samples" state.

**Carry forward:** the corpus splits into two populations that should never be
scored on the same axis — papers with results tables, and papers whose data lives
in supplementary files. Reporting a single "records per paper" number across both
is misleading.

---

## Patterns across the corpus

All ten papers examined. Table counts, captions, value counts and naming were
measured from the PDFs directly, not estimated.

### The corpus at a glance

| # | Paper | Tables | What the tables are | Numbers w/ units in prose | Data in SI? |
|---|---|---:|---|---:|---|
| 1 | A data-driven analysis | **0** | — | 16 | **yes** (Tables S2, S5, S8, S11) |
| 2 | Gobetti *(reference)* | 3 | results ×3 | many | no |
| 3 | Assessment / Blow Molding | 2 | results ×2 | 72 | no |
| 4 | Characterization of Composition | 3 | **reference, specification**, results | many | minor |
| 5 | Defining quality | **0** | — | 46 | **yes** (source data file) |
| 6 | One step closer | 2 | results ×2 (19 values total) | many | no |
| 7 | Root causes | 1 | **recipe** | 28+ | no |
| 8 | Pipe Compounds | 1 | **recipe** | 95 | no |
| 9 | PP contamination | 1 | **materials key** | 42 | some |
| 10 | Anchoring ties | **0** | — | 20 | **yes** (Supporting Info) |

### 1. Only 4 of 10 papers have a results table at all

Papers 2, 3, 4 and 6. The other six have no table of measurements:

* **3 have no tables whatsoever** (1, 5, 10)
* **2 have only a recipe** (7, 8)
* **1 has only a materials key** (9)

`--strict` requires a measurement to appear in both a table and the prose.
**Six papers can never satisfy it, whatever the extractor does.** This is not a
tuning problem.

### 2. Gobetti is the only paper whose prose repeats its tables

This is the single most important finding, because the entire design rests on it.

| Paper | Table values | Also stated in prose |
|---|---:|---:|
| 2 Gobetti | 110 pairs | **71** |
| 3 Assessment | 59 values | **0** (7 apparent matches, all coincidental `0.2`, `0.8`…) |
| 6 One step closer | 18 pairs | 4 |

Paper 3 is *cleaner* than Gobetti in every respect — two well-formed results
tables, four unambiguous sample names, no supplementary files — and would still
score near zero. Most papers discuss trends and refer the reader to the table
rather than reciting numbers. Gobetti's narration habit is the exception, and the
rule was built on it.

### 3. Tables come in four kinds, and only one holds measurements

| Kind | Papers | Contains | Correct use |
|---|---|---|---|
| **Results** | 2, 3, 4 (T3), 6 | measured values | extract as measurements |
| **Recipe / formulation** | 7 (T1), 8 (T1) | blend compositions | **build the sample roster** |
| **Materials key** | 9 (T1) | description → abbreviation | **build the sample roster** |
| **Reference / specification** | 4 (T1, T2) | literature ranges, supplier data sheets | **do not attribute to this paper** |

The system has no notion of table type. It would extract paper 4's Table 1
(*"Data are taken from [16,19,20]"*) as this paper's results, and would waste
papers 7, 8 and 9's tables entirely — when those are the best roster sources in
the corpus.

Captions announce the type in plain language: *"Data are taken from"*,
*"technical data sheets"*, *"List of compounds and their respective amounts"*,
*"Used materials, sample specifications and abbreviation"*, *"Mean values of …
derived from DSC"*.

### 4. Fabricated sample names come from papers with no roster

Where the paper prints an enumerable list, the model gets names right. Where it
does not, the model invents them.

| Paper | Roster available in a table? | Invented names observed |
|---|---|---|
| 2 Gobetti | yes (30 samples) | `R-HDPE 15/20/25/30/35/100` — from prose like "R-HDPE 1-7", "25% R-HDPE" |
| 7 Root causes | yes, unused (`R1…U70`) | `R-HDPE 8` ×32, `rHDPE 15`, `B15`, `PCR1` |
| 6 One step closer | no — one material, many states | paraphrases: `rPE-HD regranulate pellets`, `EBM rPE-HD bottle walls` |
| 10 Anchoring ties | **no roster of any kind** | guaranteed |

`R-HDPE 8` is Gobetti's most-cited sample appearing 32 times in a paper that
never mentions it. Chunk caches are per-paper, so this is the model generating a
plausible-looking recycled-HDPE name, not contamination.

**The roster was available in a table in papers 7 and 8 and was not used.** Pass
A reads the prose instead — which is exactly where the invention happens.

### 5. Two distinct kinds of "wrong name", needing opposite treatment

* **Fabrication** — `R-HDPE 8`, `B15`, `PCR1`. The name is absent from the paper.
  Reject.
* **Paraphrase** — `EBM rPE-HD bottle walls`, `rPE-HD regranulate pellets`. A
  true description of a real sample, worded differently. **Keep** — rejecting
  these cost paper 6 twenty-four correct records.

A literal string check treats both the same way. It must not.

### 6. Three papers put their data in files we never downloaded

Papers 1, 5 and 10 — the same three that have no tables.

* Paper 1: *"mean values of the mechanical testing data can be seen in Table S11"*
* Paper 5: *"All data … provided in the source data file provided with this paper"*
* Paper 10: characterisation *"summarized in the Supporting Information"*

A Nature source-data file is typically an Excel workbook, one sheet per figure —
the most machine-readable data in the entire corpus, requiring **no LLM at all**.
This is plausibly a larger gain than any change to prompting or models.

### 7. Extraction faults found without running the model

* **Table regions bleed into surrounding prose.** Paper 9's Table 1 region begins
  eight lines before the caption, swallowing *"10 mm/min test speed"*, *"2 J
  hammer"*, *"15 g"*. Those become candidate measurements carrying a table
  location — the highest-trust label the system has. Very likely the source of
  paper 6's `Mean ± Std. Dev` property and its 180% over-coverage.
* **Tables are not consistently oriented.** Papers 3 and 4 put samples in
  *columns*; Gobetti puts them in rows. Locations are recorded as
  *"row <sample>, column <property>"*, which is inverted for those papers, so the
  review queue would point a reviewer at the wrong cell.
* **Numbers carry footnote letters** — `0.34a`, `>20b`, `0.53b` (paper 9). The
  letter is the provenance marker separating measured values from data-sheet
  values, so it must be stripped *and* kept.
* **Many values are ranges or bounds** — paper 4's Tables 1–2 are almost entirely
  `0.94–0.97`, `≤3`, `≥0.945`; paper 10 has *"25−35 wt % of A"* in prose. Table 3,
  the genuine results table, has **zero** ranges. Range-vs-single-value is a
  usable signal for provenance.
* **Figures are often vector graphics** (paper 5: 2 embedded images for 5
  figures), so figure-sourced records have no image to show a reviewer.

### 8. The corpus is two populations, and one score cannot describe both

| | Papers | Realistic expectation |
|---|---|---|
| Has results tables | 2, 3, 4, 6 | good yield from tables; prose adds recall |
| No results table | 1, 5, 7, 8, 9, 10 | prose-only, or the data is in SI |

Within the second group, papers 7 and 8 have real prose data (28 and 95 numbers
with units) and should yield records. Papers 1, 5 and 10 genuinely have very
little in the PDF, and reporting them as low scores misrepresents them — the
honest description is *"data is in supplementary files"*.

**The system must distinguish "found nothing" from "there is nothing".** It
currently cannot, and every corpus-wide number is misleading until it can.

---

## What was built

Written after the fact. The plan this replaced predicted a good deal correctly and
one thing badly, and the difference is the useful part of the record.

### The mistake this was written to avoid

The old rule was designed by studying one paper, validated on that same paper, and
scored 100% on it. It then returned 4 records on the next paper and 0 on the one
after.

The failure was not the rule. It was **anchoring**: treating the paper studied most
closely as representative of the papers not studied at all. Gobetti is the only
paper in the corpus whose prose restates its tables, and that coincidence was the
one thing the rule depended on.

That mistake recurred twice more during the rebuild, at levels nobody was watching:

* **In reporting.** Every accuracy figure quoted came from Gobetti, because it was
  the only paper with an answer key. Fixed by generating a key for every paper with
  a results table, and by `pipeline/report.py`, which refuses to print a
  corpus-wide figure until enough of the corpus has been measured.
* **In the prompt.** Guidance written from Root causes ("some tables have two label
  columns") was put in the general preamble, where it misfired on the Pipe
  Compounds recipe — a table with one label column — and made the model report the
  ingredient as the sample. Fixed by scoping guidance to the kind of table it was
  learned from.

Anchoring is not a thing you fix once.

### The core change

Trust is decided by **provenance** — where a value came from and whether its sample
is real — rather than by **agreement between two passes**.

The decisive addition was not in the plan: **every table record is checked against
the exact cell it cites.** A record carries "Table 3, row HDPE 1, column <Gp> 80 °C",
the grid *is* that table, so the claim is looked up rather than assumed. Nothing is
accepted without a human unless its value matches its own cell.

That check needs no answer key, so it runs on any paper, including ones nobody has
transcribed. It is what makes the guarantee statable: **a missing record is
acceptable, a wrong one is not, and anything uncertain is flagged rather than
trusted.**

### What each change turned out to be worth

| Change | Planned? | Outcome |
|---|---|---|
| Roster from tables, not prose | yes | 53 proposed materials → 25 on Gobetti; 30 fabrications dropped |
| Classify tables before using them | yes | reference and data-sheet values no longer recorded as a paper's own |
| Provenance instead of pass-agreement | yes | Root causes 0 records → 20; Pipe Compounds 0 → 12 |
| Report "nothing here" separately | yes | 3 of 10 papers reported as `—`, not as failures |
| Fetch supplementary files | yes | **not done** — out of scope, still the largest available gain |
| **Verify each value against its cell** | **no** | **the guarantee the whole thing now rests on** |

### The bugs that mattered more than the design

Most of the accuracy came from mechanical faults, not from the rule:

* **Table regions bled into neighbouring prose.** The region is a rectangle, and
  clipping text to it reinstated everything the growth loop had skipped.
* **The model was given flattened text, not a grid.** It read the natural draw
  ratio column and reported it as strain hardening modulus for eleven of twelve
  samples — sample, property and number all real, only the pairing wrong, so every
  check passed.
* **Ollama's context window defaulted to 4,096 tokens** and did not error when
  exceeded: it discarded the front of the prompt — the instructions and the roster
  — and kept generating. One run lost 69 of 73 records; the only symptom was a low
  count that looked like a difficult paper.
* **Values were not always numbers.** `0.34a` (footnote marking provenance), `≤3`,
  `0.94–0.97`, `1.34 × 10⁵`. Each silently dropped whole tables.
* **Greek property names normalised to the empty string**, so `σγ` could never be
  matched — not an edge case in a polymer corpus.

### What was measured

Across the corpus, not one paper:

* **83%** of the values printed in results tables recovered
* **98%** of checkable records confirmed against their own cell; six of seven
  papers at 100%
* **0** records rejected that turned out to be correct
* Answer-key generator reproduces **91%** of the hand-transcribed Gobetti key
* Runs on a paper **held out of the design entirely** — 7 tables, 83 values, its
  three materials identified. It exposed two bugs, which is what a held-out paper
  is for.

### What was not done, and why

* **Prose extraction.** Built, and not reliable on a model that fits on a laptop:
  it invents material names and repeats itself, at ~85 minutes per paper. A
  question of API access rather than of code.
* **Supplementary files.** Papers 1, 5 and 10 keep their data there — one is a
  spreadsheet of mean mechanical properties for 23 materials. Needs no AI at all.
* **Figures.** Several papers publish results only as charts, and one normalises
  its ESCR values so even reading the chart gives relative numbers.
