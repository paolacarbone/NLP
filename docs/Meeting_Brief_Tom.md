# Meeting with Tom — brief

Thursday 3 September. Miltiades is hosting; the aim he stated is to show what the
pipeline does and collect Tom's feedback. Tom has already read the extraction
draft, so he arrives with context and probably with specific objections.

---

## The one-sentence version

It reads the property tables out of recycled-HDPE papers and, for every value it
reports, it names the table, row and column the value came from — so a chemist can
check any record in about ten seconds without reading the paper.

## The three things worth saying out loud

**It cites its sources.** Every record carries "Table 3, row HDPE 1, column ⟨Gp⟩
80 °C". The table is reconstructed from the PDF, so that claim is looked up rather
than asserted. This is the part that makes the output usable rather than
suggestive.

**It says when it is unsure.** A record that could not be checked against a table
is marked as such with the reason, rather than being dropped or quietly reported.
Missing records are acceptable; wrong records presented as right are not, and the
design follows from that.

**It is not tuned to one paper.** The original approach was designed on a single
paper, scored 100% on it, and then returned four records on the next paper and
zero on the one after. Everything since has been built and measured across the
whole set to stop that recurring.

## The numbers

- 13 papers surveyed; 10 extracted; 742 records in the dataset
- 84% recall against hand-checked answer keys on the 6 papers that have one
- 98% of values whose cell could be located match that cell (HDPE corpus); 91%
  including the three outside papers
- Six of the seven HDPE papers verify at 100%
- Only **4 records in 482** are known to be wrong
- 565 automated tests

These come out of `python pipeline/report.py` and
`python pipeline/export_dataset.py`, so any of them can be reproduced in front of
him.

**Say this before he finds it.** Of 482 records on the HDPE papers, 176 are
certified and 306 are flagged. That looks bad and is not: only 4 are known wrong.
The rest are flagged because 214 come from running prose, where there is no cell
to check against, and the others cite a cell the reconstruction could not locate.
The system will not certify what it has not checked, so the flagged pile is the
honest cost of the guarantee, not a defect rate.

**Also worth saying:** recall is measured against tables only, because the answer
keys are transcribed from tables. There is no equivalent measure for prose, so the
prose half of the output is unscored as well as uncertified.

## What it does badly, said first

- **Papers with no tables produce almost nothing.** Four of thirteen have no
  tables. One recent test paper yielded two records because its whole result is
  one temperature stated in prose. The system reads tables; that is the trade.
- **Identity is harder than values.** Where "samples" are simulation runs
  described by chain length rather than named materials, the row labels are not
  really material names and it struggles.
- **Prose extraction is the weak half.** Table extraction is verifiable; prose
  extraction is checked by proximity — value within 200 characters of the
  material, with the property named — which is a heuristic, not a proof.

## Likely questions

**"How do I know these numbers are right?"**
Open the CSV, take any row, read the cell reference, look at that cell in the PDF.
That is the whole answer, and it is worth offering as a challenge rather than a
defence.

**"What happens on a paper you have never seen?"**
Three were tried last week, supplied by Miltiades and outside the HDPE set. Two
produced usable output, one produced almost nothing, and they exposed the two bugs
above. That is the honest generalisation evidence.

**"Can it do polymers other than HDPE?"**
Nothing in the extraction is HDPE-specific — it finds tables and reads cells. The
answer keys and the property vocabulary are HDPE-shaped, so it is untested rather
than unable.

**"Why a local model rather than GPT-4?"**
Papers are under publisher licence and cannot be posted to a third-party API. It
runs entirely on the machine. Cost is a secondary benefit, licensing is the reason.

**"What would you do with more time?"**
Re-run the corpus on the fixed code and remeasure; more answer keys, since only 6
of 13 papers have one; better handling of tableless papers.

## If it is demoed live

- Use a paper with a well-behaved results table, not the tableless one.
- Show the CSV and trace one record back to the PDF cell. That lands better than
  watching the model think.
- `python pipeline/doctor.py` first — it checks the model server, the context
  window and the PDFs before any model work starts, and it is quick.
- The full run takes tens of minutes per paper, so do not run one cold on the call.

## Do not

- Do not offer to make numbers better in response to criticism during the call.
  Write the criticism down and answer it afterwards.
- Do not give Tom actions. Take his feedback; Miltiades and Paola own next steps.
- Do not quote a single paper's result as the system's result. That is the exact
  mistake the project already made once.
