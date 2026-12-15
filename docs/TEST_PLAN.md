# Test plan

What to run, in what order, and what each thing actually proves.

---

## After any change — no model needed, seconds

```bash
python -m pytest tests app/tests -q     # 480 tests
python pipeline/check_tables.py         # every value against its own cell
python pipeline/report.py               # per-paper results, and the corpus figure
```

These three cost nothing and catch most damage. `check_tables.py` and `report.py`
read what is already on disk, so they need neither the model nor a re-extraction.

**The tests are written backwards from failures.** Most name the bug they guard
against rather than the function they call — `test_the_wrong_column_is_caught`,
`test_a_group_label_is_replaced_by_the_row_that_prints_the_value`. Each one exists
because that thing went wrong on a real paper.

The extraction tests run against the actual corpus PDFs and skip cleanly when
those are absent, so they still pass on a fresh clone without the papers.

---

## The three checks that matter, and what each cannot see

| Check | Answers | Blind to |
|---|---|---|
| `check_tables.py` | Does this value match the cell it cites? | A value correctly copied from a table the model misread as something else |
| `report.py` | How much of what the tables print did we get? | Anything not in a results table |
| `make_answer_key.py --verify` | Is the answer-key generator still sound? | Faults shared by the generator and the extractor — both use the same grid |

No single one is sufficient. The first needs no answer key, so it works on any
paper including ones nobody has transcribed; the second measures coverage; the
third guards the thing the second depends on.

---

## After a change to table reading

Grid changes are the highest-risk edits in the system — every record's identity
depends on them.

```bash
python pipeline/make_answer_key.py --verify
```

This runs the generator over the one paper that was also transcribed **by hand**
and reports how much of it is reproduced. **It should stay at 91%.** If it falls,
the generator has drifted and every answer key it produces is suspect — fix that
before trusting any accuracy figure.

Then confirm no table lost its structure:

```bash
python -c "
import sys, glob; sys.path.insert(0,'app'); sys.path.insert(0,'pipeline')
import extract_tables as E
from backend import pdf_tables as P
for f in sorted(glob.glob('corpus/test_pdfs/*.pdf')):
    for r in P.find_tables(f):
        g = P.grid(f, r)
        print(f'{f.split(chr(47))[-1][:26]:<28} T{r.number}  {len(g[0]):>2} cols  {E.count_from_grid(g)[0]:>3} values')
"
```

A column count that suddenly drops means two columns merged; a value count that
drops means cells stopped being recognised as values.

---

## Against a paper the system has never seen

The whole design was derived from ten papers, which risks a system that describes
those ten rather than scientific tables in general.

`corpus/pdfs/` holds a paper deliberately kept out of the design. It should yield
**7 tables, 83 values, and the materials `BL3`, `BL4`, `EX3`**.

```bash
python -c "
import sys, glob; sys.path.insert(0,'app'); sys.path.insert(0,'pipeline')
import roster
from backend import pdf_tables as P
p = sorted(glob.glob('corpus/pdfs/*.pdf'))[0]
print('tables:', len(P.find_tables(p)), ' roster:', roster.from_tables(p)['names'])
"
```

It has earned its place: it exposed two real bugs — scientific notation
(`1.34 × 10⁵`) not being recognised as a number, and a misaligned header inventing
material names.

---

## After changing a prompt

Prompt edits need a model run, so they are the expensive ones. They also carry a
specific risk worth naming: **guidance written from one paper misfires on another.**

Guidance derived from the Root causes table was put in the general preamble and
broke the Pipe Compounds recipe, making the model report the ingredient as the
sample. Guidance now lives in the branch for the kind of table it was learned from.

```bash
python pipeline/run_tables.py --go --force --only "<paper>"
python pipeline/check_tables.py
python pipeline/report.py
```

Compare **both** numbers before and after. A prompt change that raises coverage
while lowering cell agreement has made things worse, not better.

---

## Before quoting any figure

`report.py` is the only place results should come from. It lists every paper and
**refuses to print a corpus-wide number until enough of the corpus has been
measured**.

That refusal is deliberate. An earlier version of this project reported 100%
precision from a single paper; the rule behind it kept 4 records out of 294 on the
next paper and none out of 419 on the one after. If you find yourself quoting a
figure measured on one example, that is the same mistake.

---

## Where the numbers stand

| | |
|---|---|
| Tests | **480** |
| Cell verification | **96%** — 205 of 213 checkable records |
| Coverage against answer keys | **83%** of printed table values, across six papers |
| Answer-key generator vs the hand-made key | **91%** |
| Records accepted without review | **175**, each confirmed against its printed cell |

Six of the seven extracted papers sit at 100% cell verification.
