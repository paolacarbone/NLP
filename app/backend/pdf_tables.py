"""Pull the tables out of a paper's PDF, exactly as published.

Why images rather than parsed grids: these journals typeset tables without ruling
lines, so automatic grid detection either finds nothing (line-based detection) or
treats whole pages as tables (text-alignment detection). Neither is trustworthy.

So instead of guessing structure, this module finds each "Table N" caption and
crops that region of the page. The reviewer sees the real table, whatever its
layout — which is all that is needed to check a value against its source. The raw
text of the region is returned too, so values can be searched and copied.

The same crops are what the table-extraction track will hand to a vision model
later, so this is not throwaway work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

CAPTION = re.compile(r"^\s*Table\s+(\d+)\s*[.:]?\s*(.*)", re.IGNORECASE | re.DOTALL)
NEXT_CAPTION = re.compile(r"^\s*(Table|Fig\.?|Figure)\s+\d+", re.IGNORECASE)

# A block further than this below the previous one is a new element, not part
# of the table. Roughly two blank lines at typical journal font sizes.
MAX_GAP_PT = 30
# Ignore blocks that barely overlap the caption's column.
MIN_COLUMN_OVERLAP = 0.25
PAD_PT = 6


@dataclass
class TableRegion:
    number: str            # as printed, e.g. "3"
    page: int              # 1-based
    caption: str
    rect: tuple[float, float, float, float]
    text_lines: list[str] = field(default_factory=list)
    # The blocks actually accepted into this table. The rectangle around them is
    # not the same thing: once it has grown past the column gutter its box also
    # contains the neighbouring column, which the growth loop deliberately skipped.
    # Anything reading the table back must use these, not the rectangle.
    blocks: list[tuple[float, float, float, float]] = field(default_factory=list)

    def to_dict(self, index: int) -> dict:
        return {
            "index": index,
            "number": self.number,
            "page": self.page,
            "caption": self.caption,
            "text_lines": self.text_lines,
        }


def is_caption(text: str) -> re.Match | None:
    """True for "Table 3  Mechanical properties", false for "Table 3 shows that…".

    Papers refer to their tables in the body far more often than they caption them,
    and an in-text reference matched as a caption produces a crop of ordinary prose
    labelled as a table. The discriminator is simple and holds across publishers:
    a caption's title begins with a capital, a sentence continues in lower case.
    """
    match = CAPTION.match(text)
    if not match:
        return None
    remainder = match.group(2).lstrip(" .:—–-\t\n")
    first_letter = next((c for c in remainder if c.isalpha()), "")
    if first_letter and first_letter.islower():
        return None
    return match


# A table body is made of many short blocks — individual cells like "124,5", "±",
# "R-HDPE 8". Body prose is made of long ones. That difference turns out to be the
# most reliable way to find where a table stops, more so than vertical gaps (which
# wrongly ended Table 1 before its data) or the horizontal rules journals draw
# (which these PDFs do not emit as vector graphics on every page).
CELL_MAX_CHARS = 45
PROSE_MIN_CHARS = 80


def _mean_line_length(text: str) -> float:
    lines = [l.strip() for l in str(text).splitlines() if l.strip()]
    return sum(len(l) for l in lines) / len(lines) if lines else 0.0


def looks_like_prose(text: str) -> bool:
    """True for a paragraph of the paper, false for a row of a table.

    Judged on the average length of the lines inside the block, not on the block's
    total size. A table row arrives as its cells on separate lines — "R-HDPE 1",
    "0", "51", "0.5% black masterbatch" — so its lines are short even when the row
    as a whole is long and wordy. Judging by total length classified exactly such
    rows as prose and cut Table 1 off before any of its data.
    """
    cleaned = " ".join(str(text).split())
    if len(cleaned) < PROSE_MIN_CHARS:
        return False
    return _mean_line_length(text) > 45


# A numbered section heading — "4. Results and discussion", "2.4. Scanning
# electron microscopy (SEM)". These are short enough to pass as table cells, and
# in a two-column layout one can sit level with a table and be swept in. Harmless
# to the eye, but the model is told this text is the table, so a heading becomes a
# candidate row.
SECTION_HEADING = re.compile(r"^\s*\d+(\.\d+)*\.?\s+[A-Z][^.]{2,60}\s*$")


def is_section_heading(text: str) -> bool:
    return bool(SECTION_HEADING.match(" ".join(str(text).split())))


def looks_like_a_cell(text: str) -> bool:
    cleaned = " ".join(str(text).split())
    if not cleaned:
        return False
    return len(cleaned) <= CELL_MAX_CHARS or not looks_like_prose(text)


def _blocks(page):
    """Text blocks, top-to-bottom then left-to-right. Images/drawings excluded."""
    blocks = [b for b in page.get_text("blocks") if b[6] == 0]
    blocks.sort(key=lambda b: (round(b[1]), b[0]))
    return blocks


def find_tables(pdf_path: Path) -> list[TableRegion]:
    """Every "Table N" caption in the PDF, with the region it labels."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return []

    regions: list[TableRegion] = []
    with fitz.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            blocks = _blocks(page)
            for i, block in enumerate(blocks):
                match = is_caption(block[4])
                if not match:
                    continue

                x0, y0, x1, y1, caption_text = block[0], block[1], block[2], block[3], block[4]
                rect = fitz.Rect(x0, y0, x1, y1)
                caption_width = x1 - x0
                bottom = y1
                # The blocks genuinely accepted into this table, as opposed to the
                # ones that merely fall inside its bounding rectangle. See the note
                # by `text_lines` below for why the difference matters.
                kept = [block]

                # Grow downwards through the cells of the table. Stop at the next
                # caption, or at the first block of ordinary prose — that is the
                # page's body text resuming, and including it feeds the model a
                # mixture of table and narrative.
                for nxt in blocks[i + 1:]:
                    nx0, ny0, nx1, ny1, ntext = nxt[0], nxt[1], nxt[2], nxt[3], nxt[4]
                    if NEXT_CAPTION.match(ntext):
                        break

                    # Work out whether this block is even part of the table's column
                    # BEFORE asking whether it is prose. In a two-column paper there
                    # is a paragraph running alongside the table, and treating it as
                    # the end of the table stops the region at the caption — which
                    # is exactly what happened on the Karaagac paper.
                    #
                    # Compare against the region as it has grown, not the caption: a
                    # caption is often narrower than its table, and testing against
                    # it discarded the right-hand columns.
                    horizontal = min(rect.x1, nx1) - max(rect.x0, nx0)
                    same_row = ny0 < bottom - 1
                    in_this_column = (same_row or not caption_width
                                      or horizontal >= MIN_COLUMN_OVERLAP * (rect.x1 - rect.x0))
                    if not in_this_column:
                        continue          # a neighbouring column; skip, do not stop

                    if looks_like_prose(ntext):
                        # Prose level with what we already have is running alongside
                        # the table, not after it — a caption in the left column has
                        # a paragraph beside it in the right. Only prose genuinely
                        # BELOW the region means the body text has resumed.
                        if same_row:
                            continue
                        break
                    # A gap only ends the table if what follows is not a cell. Table
                    # bodies are often set well below their caption.
                    if ny0 - bottom > MAX_GAP_PT and not looks_like_a_cell(ntext):
                        break
                    rect |= fitz.Rect(nx0, ny0, nx1, ny1)
                    bottom = ny1
                    kept.append(nxt)

                # Read the text back from the blocks that were ACCEPTED, not from
                # the bounding rectangle.
                #
                # The loop above carefully skips blocks belonging to a neighbouring
                # column ("continue, do not stop"). But rect is a rectangle, and once
                # it has grown past the column gutter its box contains that skipped
                # text too — so clipping to it silently reinstated everything the
                # loop had rejected. On the Karaagac paper the region began eight
                # lines before its own caption, carrying in "10 mm/min test speed",
                # "2 J hammer" and "15 g" from the methods section. Numbers with
                # units, handed to the model as table contents, and returned with a
                # table location on them — the highest-trust label the system has.
                kept.sort(key=lambda b: (round(b[1]), b[0]))
                lines = [
                    line.strip()
                    for b in kept
                    for line in b[4].splitlines()
                    if line.strip() and not is_section_heading(line)
                ]
                regions.append(TableRegion(
                    number=match.group(1),
                    page=page_number,
                    caption=" ".join(caption_text.split())[:200],
                    rect=(rect.x0, rect.y0, rect.x1, rect.y1),
                    text_lines=lines,
                    blocks=[(b[0], b[1], b[2], b[3]) for b in kept],
                ))
    return regions


# Typesetters use thin and non-breaking spaces inside symbols — "< Gp >" is
# how Gobetti prints <Gp>. They are invisible on the page and in a terminal, but a
# property name carrying one will not match the same name typed anywhere else, so
# the record quietly fails to line up with its own paper.
UNICODE_SPACES = dict.fromkeys(map(ord, "      "), " ")


def _plain_spaces(text: str) -> str:
    return str(text).translate(UNICODE_SPACES)


ROW_TOLERANCE_PT = 3.0      # words within this vertical distance are one row
HEADER_GAP_PT = 14.0        # horizontal gap that separates two header cells
# How far left of its column a word may start. Headings and numbers are rarely
# aligned the same way: the Pipe Compounds recipe left-aligns "PE100-RC" at x=294
# over figures centred at x=309, so at 8pt of slack the heading fell into the
# previous column and the three blending partners came out as three columns all
# headed "m%" — indistinguishable, and the checker rightly refused to verify any
# of them. Measured across the corpus, 16pt aligns those headers without merging
# any genuinely separate column.
COLUMN_SLACK_PT = 16.0


def grid(pdf_path: Path, region: TableRegion) -> list[list[str]]:
    """The table as rows and columns, rebuilt from where the words sit on the page.

    Why this exists. The model was previously handed the table as a flat list of
    text lines, which is what `get_text` returns, and a flat list cannot say which
    column a number is in. On Gobetti's Table 3 — four columns, NDR and <Gp> each
    measured at 80 °C and 23 °C — it read the natural draw ratio column and
    reported it as strain hardening modulus for eleven of the twelve samples:

        HDPE 1   strain hardening modulus   6,9      (that is NDR 80 °C)
                 the real <Gp> 80 °C is    12,4

    Every one of those records passed every check the system had. The sample was
    real, the property was real, the number was genuinely printed in the paper —
    just in the wrong column. That accounted for most of the errors that survived
    the trust rules, and no amount of prompting fixes it, because the information
    needed to get it right was never in the prompt.

    PyMuPDF's own `find_tables` does not help here: these tables have no ruled
    lines, so the "lines" strategy finds nothing, and the "text" strategy returns
    the entire page as one table.

    Column positions come from the header row rather than from clustering every
    word, because a value and its uncertainty ("12,4", "±", "0,8") are three words
    at three x-positions inside a single column. Anchoring on the header keeps them
    together.
    """
    try:
        import fitz
    except ImportError:
        return []

    with fitz.open(pdf_path) as doc:
        page = doc[region.page - 1]
        # Words from the accepted blocks, not from the bounding rectangle. Using
        # the rectangle put the neighbouring column back into the grid — on the
        # Karaagac paper the materials key came out holding "Scanning electron
        # microscopy (SEM)" and "Impact tensile test specimens with" as rows, and
        # the roster built from it was unusable.
        boxes = [fitz.Rect(*b) for b in region.blocks] or [fitz.Rect(*region.rect)]
        words = [w for w in page.get_text("words")
                 if any(fitz.Rect(w[:4]).intersects(b) for b in boxes)]

    if not words:
        return []

    rows = _rows(words)
    anchors = _column_anchors(rows)
    if len(anchors) < 2:
        return [[" ".join(w[4] for w in row)] for row in rows]

    out: list[list[str]] = []
    for row in rows:
        cells = [""] * len(anchors)
        for word in row:
            index = _column_of(word[0], anchors)
            cells[index] = (cells[index] + " " + _plain_spaces(word[4])).strip()
        if any(cells):
            out.append(cells)
    return _merge_uncertainty_columns(out)


# Only unambiguous uncertainty markers. A bare "−" was tempting to include and is
# wrong: a column of negative numbers would be folded into its neighbour.
UNCERTAINTY = ("±", "+/-", "+/−")
UNCERTAINTY_SHARE = 0.7


def _merge_uncertainty_columns(rows: list[list[str]]) -> list[list[str]]:
    """Fold a "± 0,8" column back into the value it qualifies.

    Uncertainties are printed as their own visual column, so the grid comes out as

        Sample | NDR | 80 °C [-] | < Gp > 80 | °C [MPa] | NDR | 23 °C [-] | ...
        HDPE 1 | 6,9 | ± 0,1     | 12,4      | ± 0,8    | 4,4 | ± 0,1     | ...

    — eight columns for four measurements. The headings then sit one pair out of
    step with the numbers beneath them, and on Gobetti's Table 3 the model duly
    reported 4,4 (the natural draw ratio at 23 °C) as <Gp> at 23 °C. Correct
    column, wrong heading: the same class of error as before, one level down.

    Folding them together halves the width and puts each value under its own
    heading:

        Sample | NDR 80 °C [-] | < Gp > 80 °C [MPa] | NDR 23 °C [-] | ...
        HDPE 1 | 6,9 ± 0,1     | 12,4 ± 0,8         | 4,4 ± 0,1     | ...
    """
    if not rows:
        return rows
    width = len(rows[0])

    # Judged on the share of a column that looks like an uncertainty, not on all
    # of it. Gobetti's Table 3 heads that column "80 °C [-]", which begins with a
    # digit and so cannot be told from a data row — demanding unanimity let one
    # heading veto a column of twelve "± 0,1"s.
    merge_into_previous = []
    for column in range(1, width):
        # Only cells carrying a digit get a vote. A caption is one wide run of text
        # laid across the table, so its words land in the value columns too —
        # "melting temperatures" and "for CRB" sat in Assessment's uncertainty
        # column and dragged it under the threshold, leaving "132.0" and "±0.8" in
        # separate columns with the sample names one place out of step.
        values = [r[column].lstrip() for r in rows
                  if r[column].strip() and any(c.isdigit() for c in r[column])]
        if not values:
            continue
        marked = sum(1 for v in values if v.startswith(UNCERTAINTY))
        if marked >= UNCERTAINTY_SHARE * len(values):
            merge_into_previous.append(column)
    if not merge_into_previous:
        return rows

    folded = []
    for row in rows:
        new_row, skip = [], set(merge_into_previous)
        for column, cell in enumerate(row):
            if column in skip and new_row:
                new_row[-1] = (new_row[-1] + " " + cell).strip()
            else:
                new_row.append(cell)
        folded.append(new_row)
    return folded


def _rows(words) -> list[list]:
    words = sorted(words, key=lambda w: (round(w[1], 1), w[0]))
    rows, current, last_top = [], [], None
    for word in words:
        if last_top is not None and abs(word[1] - last_top) > ROW_TOLERANCE_PT:
            rows.append(sorted(current, key=lambda w: w[0]))
            current = []
        current.append(word)
        last_top = word[1]
    if current:
        rows.append(sorted(current, key=lambda w: w[0]))
    return rows


# x-positions this close belong to the same column. At 10pt "rPE-B" at x=498 and
# the figures beneath it at x=509 were split into two columns, inventing a phantom
# fifth column in a four-column table.
COLUMN_CLUSTER_PT = 16.0
COLUMN_SUPPORT = 0.25


def _starts(row: list) -> list[float]:
    """Where each visually separate group of words in this row begins."""
    starts, previous_end = [], None
    for word in row:
        if previous_end is None or word[0] - previous_end > HEADER_GAP_PT:
            starts.append(word[0])
        previous_end = max(previous_end or 0, word[2])
    return starts


def _column_anchors(rows: list[list]) -> list[float]:
    """Left edges of the columns, gathered from every row rather than the header.

    Taking them from the header alone was not enough. Gobetti's Table 1 heads two
    columns "Density [g/cm3]" and "MVR [cm3/10 min]", wrapped over five lines and
    set close together, so the header yields one anchor where the body has two —
    and every row came out holding "0,96 ± 0,01 0,84 ± 0,03" in a single cell,
    with no way to tell which number was the density.

    So: collect the group boundaries from all rows, cluster the ones that line up,
    and keep those a reasonable share of rows agree on. A column exists because
    the page keeps putting text at that x, which is what a column is.
    """
    per_row = [_starts(row) for row in rows]
    positions = sorted(x for starts in per_row for x in starts)
    if not positions:
        return []

    clusters: list[list[float]] = [[positions[0]]]
    for x in positions[1:]:
        if x - clusters[-1][-1] <= COLUMN_CLUSTER_PT:
            clusters[-1].append(x)
        else:
            clusters.append([x])

    # Start from whichever single row spans the most columns, because which row
    # that is differs by table and neither choice works alone:
    #
    #   Gobetti Table 2 — the body sets "124,5 ± 1,1 139,2 ± 1,3" with gaps too
    #     small to split, so only the heading row knows where the columns are;
    #   Gobetti Table 1 — the heading is wrapped over five lines, so only a body
    #     row shows that Density and MVR are two columns rather than one.
    widest = max(per_row, key=len, default=[])
    anchors = list(widest)

    # Then add any column enough other rows agree on, in case the widest row was
    # itself missing one.
    needed = max(2, COLUMN_SUPPORT * len(rows))
    for cluster in clusters:
        left = min(cluster)
        if len(cluster) >= needed and all(abs(left - a) > COLUMN_CLUSTER_PT for a in anchors):
            anchors.append(left)
    return sorted(anchors)


def _column_of(x: float, anchors: list[float]) -> int:
    index = 0
    for i, anchor in enumerate(anchors):
        if x >= anchor - COLUMN_SLACK_PT:
            index = i
    return index


def as_text(rows: list[list[str]]) -> str:
    """The grid as pipe-separated rows — how it is shown to the model."""
    return "\n".join(" | ".join(cell for cell in row) for row in rows)


def render_region(pdf_path: Path, rect: tuple[float, float, float, float], dpi: int = 170) -> bytes:
    """PNG of one region, padded slightly so nothing is clipped at the edge."""
    import fitz

    with fitz.open(pdf_path) as doc:
        x0, y0, x1, y1 = rect
        clip = fitz.Rect(x0 - PAD_PT, y0 - PAD_PT, x1 + PAD_PT, y1 + PAD_PT)
        # Find which page this rect belongs to by testing containment.
        for page in doc:
            if page.rect.intersects(clip):
                return page.get_pixmap(dpi=dpi, clip=clip & page.rect).tobytes("png")
    return b""


def render_table(pdf_path: Path, region: TableRegion, dpi: int = 170) -> bytes:
    import fitz

    with fitz.open(pdf_path) as doc:
        page = doc[region.page - 1]
        x0, y0, x1, y1 = region.rect
        clip = fitz.Rect(x0 - PAD_PT, y0 - PAD_PT, x1 + PAD_PT, y1 + PAD_PT) & page.rect
        return page.get_pixmap(dpi=dpi, clip=clip).tobytes("png")
