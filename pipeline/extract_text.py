"""Stage 3 — extract materials and measurements from a paper's running text.

Two passes, not one, and that is the point:

  Pass A  list every material in the paper, with its description (metadata)
  Pass B  extract each measured value, tagged with a material from Pass A's list

Doing it in that order is what prevents the failure mode that matters most: a
correct number attached to the wrong material. By the time values are extracted,
the set of materials is already fixed, so every value must point at a known one
(or be marked UNRESOLVED, which is a flag rather than a silent error).

Usage:
    python pipeline/extract_text.py <paper.txt> --doi 10.1007/x
    python pipeline/extract_text.py <paper.txt> --doi 10.1007/x --out out.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import llm  # noqa: E402
import property_aliases  # noqa: E402
from llm import Usage  # noqa: E402

# Fields requested per material. Kept here as data so adding one is a one-line
# change (docs/BUILD_PLAN.md: "metadata fields are data, not code").
METADATA_FIELDS = [
    ("polymer_type", "base polymer, e.g. HDPE, PP, LDPE"),
    ("commercial_name", "manufacturer's grade or trade name, e.g. 6060R, Hostalen QCP 5603"),
    ("source", "virgin / post-consumer recyclate / blend / commercial grade"),
    # Requested by the domain advisor: the monomers built into the chain during
    # polymerisation have a large effect on properties, so where a paper reports
    # them they must be captured. Separate from `composition` because the two are
    # easy to confuse and mean physically different things — see the prompt note.
    ("copolymer_composition",
     "the repeat units that form the polymer chain, and their proportions, e.g. "
     "'ethylene with 2 mol% 1-hexene', '100% propylene', '90% PP / 10% PE'. This is "
     "the chemistry of the chain itself — NOT a blend of separate polymers, and NOT "
     "a solution the polymer was dissolved in"),
    # Kept apart on purpose: unintended content behaves differently from a
    # deliberate formulation, and the group wants both until a domain expert rules.
    ("composition", "components the authors deliberately added, with ratios, "
                    "e.g. 'PE100 + 5 wt% recycled LDPE'; also additives and fillers. "
                    "Separate polymers MIXED together, not monomers polymerised together"),
    ("contamination", "unintended content from the recycling stream, e.g. '~5 wt% PP'"),
    ("prior_use", "feedstock stream or previous application, e.g. detergent bottles"),
    ("processing_history", "recycling or processing steps and number of cycles"),
    ("forming_method", "how specimens were made, e.g. injection moulded"),
    ("state", "melt, solid, or dissolved in solution — and if in solution, the solvent"),
]

# Ordered by the priority the group asked for: polymer type, commercial name,
# sample name and aliases, composition, then property and value, with conditions
# next and methods, processing history and source treated as optional.
FIELD_PRIORITY = [
    "sample_name", "aliases", "commercial_name", "polymer_type",
    "copolymer_composition", "composition",
    "contamination", "state", "prior_use", "forming_method", "processing_history", "source",
]

RULES = """
Hard rules, in order of importance:
1. Never calculate, average, convert or derive anything. Extract only what is printed.
2. Never invent. If the paper does not state something, write exactly "not_reported".
3. Copy each value exactly as the paper prints it. Keep its decimal separator
   whichever it uses, and keep anything printed with the number: an uncertainty,
   a greater-than or less-than sign, a range, a power of ten, a unit. Do not
   tidy, round or reformat any of it. Never write a value that is not printed in
   the passage above.
4. Metadata is scattered: composition may be in a table, processing in the methods
   section, source in the introduction. Gather it from the whole paper.
5. Output JSON only. No commentary before or after it.
""".strip()

SYSTEM = ("You extract polymer property data from scientific papers. You are precise and "
          "literal: you copy what the paper says and never fill gaps with plausible values.")


import safely  # noqa: E402

def _fields_block() -> str:
    return "\n".join(f"  - {name}: {desc}" for name, desc in METADATA_FIELDS)


def prompt_samples(text: str) -> str:
    return f"""List every distinct material sample that is measured in this paper.

A sample is one specific material: a commercial grade, a virgin reference, a
laboratory blend, a numbered recyclate. It is not the polymer in general — "HDPE"
alone is a class, "R-HDPE 8" is a sample.

What is NOT a separate material:
  - repeat measurements, specimens or replicates of the same material. "rPE-A
    sample 1" and "rPE-A sample 2" are one material, rPE-A, measured twice.
  - a group or category, such as "the recyclates" or "B5 with various amounts of
    compatibiliser". Only list materials that have their own measurements.
  - the same material written two ways. If the paper gives both a short code and a
    descriptive name (for example "B15" and "rPE-HD + 15 wt% rPP"), list it ONCE
    using the code the paper uses in its tables, and put the descriptive form in
    the composition field.

Use each material's FULL label exactly as its table prints it, including any
prefix. If the tables say "R-HDPE 2", the name is "R-HDPE 2" and never "HDPE 2" —
a dropped prefix can turn a recycled material into a virgin one.

For each sample record:
  - sample_name: the label the paper uses most often, especially in its tables
  - aliases: a list of every OTHER name the paper uses for this same material.
    Papers frequently introduce a material one way and then refer to it another —
    "resin A", "sample A", "the detergent-bottle recyclate" may all be one material.
    Include the descriptive form here if you chose a short code as the name.
{_fields_block()}

Three of those fields sound alike and must not be mixed up. They describe different
things: what the chain is made of, what was mixed into it, and what it was dissolved
in.

  copolymer_composition — the repeat units that make up ONE polymer chain, fixed
  when the polymer was made. "An ethylene-1-hexene copolymer with 2 mol% hexene" is
  a copolymer composition. So is "PP homopolymer" (100% propylene).

  composition — SEPARATE polymers and additives mixed together afterwards.
  "PE100 blended with 5 wt% recycled LDPE" is a composition, not a copolymer
  composition: nothing was polymerised, two finished materials were stirred together.

  state — whether the sample was melt, solid or dissolved, and in which solvent.
  "1 mg/mL in trichlorobenzene" is a solution, and belongs here. It is not a
  copolymer composition even though it has a ratio in it.

  A material can have several: "an ethylene-octene copolymer (3 mol% octene) blended
  with 10 wt% HDPE, dissolved in TCB" fills in all three.

  If the paper does not say which repeat units were used, write "not_reported". Do
  not guess it from the polymer's name, and never move blend ratios or solvent
  concentrations into this field.

Then, separately, list the QUANTITIES this paper measures, with the shorthand it
uses for each. Papers abbreviate heavily and a reader of the extracted data cannot
tell what "⟨Gp⟩" means without this:
  - name: the quantity's full name, exactly as this paper writes it
  - abbreviations: every short form THIS paper uses for it

  Report only quantities this paper actually measures. Any example anywhere in
  these instructions is an illustration of format, never a thing to report.

{RULES}

Return exactly:
{{"samples": [{{"sample_name": "...", "aliases": ["..."], \
{", ".join(f'"{n}": "..."' for n, _ in METADATA_FIELDS)}}}],
 "properties": [{{"name": "...", "abbreviations": ["..."]}}]}}

PAPER TEXT:
{text}"""


def prompt_records(text: str, sample_names: list[str]) -> str:
    roster = "\n".join(f"  - {name}" for name in sample_names)
    return f"""Extract every measured property value in this paper.

These are the materials in the paper. Every value must be attributed to one of
these exact names, or to "UNRESOLVED" if the paper does not make clear which
material it belongs to. Do not invent new material names:
{roster}

For each measurement record:
  - sample_id: one of the names above, or "UNRESOLVED"
  - property: the name EXACTLY as the paper prints it, preferably as it appears in
    the table heading. If the table says "<Gp>", write "<Gp>" — do not expand it to
    the full name. The full name is recorded separately in the property list.
  - value: exactly as printed
  - unit: e.g. "g/10 min", "MPa", "%"; "dimensionless" or "not_reported"
  - condition: ONLY the physical environment during the measurement — temperature,
    load, pressure, atmosphere, surrounding medium, strain or shear rate.
    For example "190 °C, 5 kg" or "23 °C, 50% relative humidity" or
    "40 °C in 10% Igepal solution".
    This is NOT the technique, the instrument, or how the specimen was prepared
    beforehand. "DSC", "Netzsch DSC 200" and "melted at 210 °C then cooled at
    30 °C/min" are not conditions — the first two are the method and the last is
    preparation. Write "not_reported" if no environment is stated.
  - method: the technique, standard and instrument, e.g. "ISO 1133", "DSC",
    "Zwick Roell Z010". Any sample-preparation protocol belongs here too.
  - evidence: the verbatim sentence supporting this record. If the value comes from
    a table, write the position instead, e.g. "Table 3, row R-HDPE 8" — do not paste
    scrambled table text.

{RULES}

Return exactly:
{{"records": [{{"sample_id": "...", "property": "...", "value": "...", "unit": "...",
  "condition": "...", "method": "...", "evidence": "..."}}]}}

PAPER TEXT:
{text}"""


# Publishers decorate headings differently: Springer prints "References" plain,
# ACS prefixes a glyph ("■REFERENCES"), MDPI and Nature HTML use markdown hashes
# ("## References"), and some number them ("6. References"). All are the same
# heading, so the decoration is optional in this pattern.
REFERENCES_HEADING = re.compile(
    r"^[\s#*■▪●•\-–—\d.)]*"
    r"(references|reference list|bibliography|literature cited|"
    r"acknowledgements?|acknowledgments?)"
    r"\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE)

# Never cut before this fraction of the document: a paper whose "References"
# heading appears in the first third is more likely a parsing artefact.
EARLIEST_CUT = 0.35


def strip_back_matter(text: str) -> tuple[str, int]:
    """Remove the reference list and acknowledgements.

    These are often a quarter of a paper's length and contain no measurements —
    only other papers' titles and author names, which actively mislead extraction
    (a model can read a cited paper's title as if it described this paper's work).

    Takes the LAST qualifying heading rather than the first, because HTML-derived
    text often continues past the references with figure captions and related-article
    lists, and those should go too.
    """
    matches = [m for m in REFERENCES_HEADING.finditer(text)
               if m.start() > len(text) * EARLIEST_CUT]
    if not matches:
        return text, 0
    # The earliest qualifying heading: everything after it is back matter.
    cut_from = matches[0].start()
    return text[:cut_from].rstrip(), len(text) - cut_from


SECTION_HEADING = re.compile(
    r"^\s*(?:\d+\.?\d*\.?\s+)?("
    r"abstract|introduction|background|experimental(?:\s+(?:section|part))?|"
    r"materials?(?:\s+and\s+methods?)?|methods?|methodology|theory|"
    r"results?(?:\s+and\s+discussions?)?|discussions?|conclusions?"
    r")\s*:?\s*$", re.IGNORECASE | re.MULTILINE)

# Enough of the abstract to say what the paper is about, without crowding the chunk.
ABSTRACT_CHARS = 1200


def find_sections(text: str) -> list[tuple[str, str]]:
    """Split a paper into (heading, body) pairs. Empty list if none are found."""
    marks = [(m.start(), m.end(), m.group(1).strip().title())
             for m in SECTION_HEADING.finditer(text)]
    if len(marks) < 2:
        return []
    sections = []
    for i, (start, end, name) in enumerate(marks):
        stop = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[end:stop].strip()
        if body:
            sections.append((name, body))
    return sections


def get_abstract(text: str, sections: list[tuple[str, str]]) -> str:
    """The abstract, or failing that the opening of the paper."""
    for name, body in sections:
        if name.lower() == "abstract":
            return body[:ABSTRACT_CHARS].strip()
    return text[:ABSTRACT_CHARS].strip()


def chunk_by_section(text: str, max_chars: int) -> list[str]:
    """Split a paper by its own sections, giving each chunk the abstract as context.

    Suggested in review, and better than cutting at a character count: a section is
    a coherent unit, so a value and the sentence explaining it stay together. The
    abstract rides along with every chunk because it names the materials and says
    what the paper is doing, which a chunk taken from the middle of the results
    otherwise has no way of knowing.

    The abstract is clearly marked as background. Without that the same values get
    extracted from it once per chunk, producing duplicates that look like data.

    Sections are PACKED: consecutive ones share a chunk until it is full. Giving
    every section its own call regardless of size was the obvious reading of the
    suggestion and the wrong one — a five-section paper became eight calls, each
    re-sending the abstract and the instructions, and one paper then consumed
    almost an entire day's token allowance. Packing keeps what matters (a section
    is never cut in the middle when it fits) and roughly halves the cost. A section
    too big for one chunk is still split, and the split is marked.
    """
    sections = find_sections(text)
    if not sections:
        return []

    abstract = get_abstract(text, sections)
    prefix = (f"CONTEXT — the abstract of this paper, for background only. Do NOT "
              f"extract anything from this part:\n{abstract}\n\n"
              f"{'-' * 60}\n") if abstract else ""

    room = max(1000, max_chars - len(prefix))
    blocks: list[str] = []
    for name, body in sections:
        if name.lower() in ("abstract", "acknowledgement", "acknowledgements",
                            "acknowledgment", "acknowledgments", "references"):
            continue
        pieces = chunk_text(body, room)
        for i, piece in enumerate(pieces):
            part = f" (part {i + 1} of {len(pieces)})" if len(pieces) > 1 else ""
            blocks.append(f"SECTION: {name}{part}\n\n{piece}")

    chunks, current = [], ""
    for block in blocks:
        if current and len(current) + len(block) + 2 > room:
            chunks.append(prefix + current.rstrip())
            current = ""
        current += block + "\n\n"
    if current.strip():
        chunks.append(prefix + current.rstrip())
    return chunks


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split into chunks that fit a request, preferring paragraph boundaries."""
    if len(text) <= max_chars:
        return [text]
    chunks, current = [], ""
    for paragraph in text.split("\n\n"):
        if len(current) + len(paragraph) + 2 > max_chars and current:
            chunks.append(current.strip())
            current = ""
        # A single paragraph longer than a whole chunk (common with mangled PDF
        # text) has to be cut mid-way.
        while len(paragraph) > max_chars:
            chunks.append(paragraph[:max_chars])
            paragraph = paragraph[max_chars:]
        current += paragraph + "\n\n"
    if current.strip():
        chunks.append(current.strip())
    return chunks


# "rPE-A sample 1", "R-HDPE 8 specimen 2", "PE100 replicate 3" — a repeat
# measurement of one material, not a different material.
REPEAT_SUFFIX = re.compile(
    r"\s*[-–—(,]?\s*\b(sample|specimen|replicate|repeat|run|test|measurement|batch|"
    r"trial|no|nr)\.?\s*#?\s*\d+\s*\)?\s*$",
    re.IGNORECASE)


def strip_repeat_suffix(name: str) -> str:
    """Reduce a repeat-measurement label to the material it belongs to.

    Applied repeatedly, because a model sometimes stacks them
    ("rPE-A sample 1 run 2").
    """
    previous = None
    current = str(name).strip()
    while previous != current:
        previous = current
        current = REPEAT_SUFFIX.sub("", current).strip()
    return current or str(name).strip()


def name_key(name: str) -> str:
    """Comparison key ignoring case, spaces, punctuation and repeat labels."""
    return re.sub(r"[^a-z0-9]", "", strip_repeat_suffix(name).lower())


def merge_samples(groups: list[list[dict]]) -> list[dict]:
    """Union of materials found in each chunk, keeping the fullest description.

    A material may be named in one chunk and described in another, so fields are
    merged rather than the first mention winning.

    The displayed name is the variant seen most often, not the longest. Models
    occasionally emit a stray character ("R-HDPE 2'"), and picking the longest
    string would enshrine the typo — which then fails to match the clean name used
    when extracting values.
    """
    merged: dict[str, dict] = {}
    variants: dict[str, Counter] = defaultdict(Counter)

    for group in groups:
        for sample in group:
            name = strip_repeat_suffix(sample.get("sample_name", ""))
            if not name:
                continue
            key = name_key(name)
            variants[key][name] += 1
            existing = merged.setdefault(key, {})
            for field, value in sample.items():
                if field == "sample_name":
                    continue
                value = str(value or "").strip()
                if not value or value == "not_reported":
                    continue
                if len(value) > len(str(existing.get(field, ""))):
                    existing[field] = value

    for key, record in merged.items():
        # Most frequent variant wins; ties broken by the shortest, which drops
        # trailing punctuation and appended commentary.
        best = sorted(variants[key].items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]
        record["sample_name"] = best

    return list(merged.values())


def merge_properties(entries: list[dict]) -> list[dict]:
    """Combine the property lists from each chunk into one, unioning abbreviations."""
    merged: dict[str, dict] = {}
    for entry in entries:
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        record = merged.setdefault(key, {"name": name, "abbreviations": []})
        if len(name) > len(record["name"]):
            record["name"] = name
        for abbreviation in entry.get("abbreviations", []) or []:
            abbreviation = str(abbreviation).strip()
            if abbreviation and abbreviation not in record["abbreviations"]:
                record["abbreviations"].append(abbreviation)
    return list(merged.values())


def find_near_duplicates(names: list[str]) -> list[tuple[str, str]]:
    """Material names that may be the same material written two ways.

    Reported, never merged automatically: "PE100 + 5% R-LDPE" and "PE100 + 10%
    R-LDPE" differ by one character and are genuinely different materials, so this
    is a question for a person, not a rule.
    """
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ka, kb = name_key(a), name_key(b)
            if not ka or not kb or ka == kb:
                continue
            # Similarity, not substring: "PE 100" sits inside "PE100 + 5% R-LDPE"
            # yet they are unrelated materials, while "PE100 + R-LDPE" and
            # "PE100 + 5% R-LDPE" differ by one character and probably are not.
            if SequenceMatcher(None, ka, kb).ratio() >= 0.88:
                pairs.append((a, b))
    return pairs


# Words that mean two finished polymers were mixed, not that monomers were joined.
BLEND_WORDS = ("blend", "blended", "blending", "mixed with", "masterbatch",
               "compatibilis", "compatibiliz", "filler", "additive", "reinforc")
# "HDPE + 5 wt% LDPE", "PE100 + 5 wt% recycled LDPE" — two named polymers joined by
# a plus, which is a recipe. The trailing \d* matters: grade names carry a number
# ("PE100", "PE80"), and requiring a word boundary straight after the letters missed
# every one of them.
BLEND_SHAPE = re.compile(
    r"\b(?:r-?hdpe|r-?pp|hdpe|lldpe|ldpe|pet|pvc|eva|pp|ps|pa|pe)\d*\b[^+]*\+",
    re.IGNORECASE)


# Dissolved, not polymerised. "1 mg/mL in trichlorobenzene" belongs in `state`.
#
# Note what is NOT here: the bare word "solution". "Solution SBR" and "solution
# polymerised" name how a polymer was MADE, not something it was dissolved in —
# solution-SBR with 25% styrene is a perfectly good copolymer composition. The
# example paper the group sent is exactly that case, which is how this was caught.
SOLVENT_WORDS = ("dissolved", "mg/ml", "mg ml", "g/l", "wt/vol",
                 "trichlorobenzene", "decalin", "xylene", "toluene",
                 "chloroform", "tetrahydrofuran")
# A solvent named as such, rather than as a polymerisation route.
SOLVENT_SHAPE = re.compile(r"\bin\s+(tcb|thf|decalin|xylene|toluene|chloroform)\b"
                           r"|\bsolvent\b|\bsolution\s+of\b", re.IGNORECASE)


def _not_a_chain_composition(value) -> str:
    """Why a copolymer_composition entry does not describe a polymer chain.

    Returns a short reason, or "" if it looks right. Three fields in this schema
    carry a ratio and sound alike — what the chain is made of, what was mixed into
    it, and what it was dissolved in — and the domain advisors asked for the first
    precisely because it affects properties differently from the other two.

    Repeat-unit names ("ethylene", "propylene", "1-hexene") describe a chain;
    polymer names joined with a plus describe a mixture; a concentration in a named
    solvent describes a solution.
    """
    text = str(value or "").strip().lower()
    if not text or text == "not_reported":
        return ""
    if any(word in text for word in SOLVENT_WORDS) or SOLVENT_SHAPE.search(text):
        return "a solution (belongs in state)"
    if any(word in text for word in BLEND_WORDS) or BLEND_SHAPE.search(text):
        return "a blend of separate polymers (belongs in composition)"
    return ""


def _looks_like_a_blend(value) -> bool:
    """Kept as the simple yes/no form, for callers that only need that."""
    return bool(_not_a_chain_composition(value))


def _cache_path(work_dir: Path | None, pass_name: str, index: int) -> Path | None:
    return work_dir / f"{pass_name}_{index:02d}.json" if work_dir else None


def _ask_chunk(prompt: str, model, cache: Path | None, stage: str,
               usage: Usage) -> tuple[dict, str]:
    """One model call, remembered on disk.

    A paper costs tens of thousands of tokens to read. Losing all of it because the
    quota ran out on the last chunk — which is what happened — is the expensive
    kind of failure, and the fix is cheap: write each reply down as it arrives and
    read it back instead of paying for it twice.

    Returns (parsed body, note) where note is "" for a fresh call, "cached" if the
    reply came from disk.
    """
    if cache and cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8")), "cached"
        except json.JSONDecodeError:
            cache.unlink()          # half-written by an interrupted run; redo it

    reply = llm.ask(prompt, model=model, system=SYSTEM, stage=stage)
    usage.add(reply)
    body = reply.as_json()
    body["_tokens"] = reply.prompt_tokens + reply.completion_tokens
    if reply.was_truncated:
        body["_truncated"] = True
    if cache:
        # Never cache a cut-off reply: it would freeze an incomplete extraction in
        # place, and every later run would silently reuse it.
        if not reply.was_truncated:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    return body, ""


def extract(text: str, doi: str = "", model: str | None = None,
            usage: Usage | None = None, chunk_chars: int | None = None,
            max_chunks: int = 0, by_length: bool = False,
            work_dir: Path | None = None) -> dict:
    """Run both passes over the paper, chunking it if it is too long for one call.

    work_dir, if given, is where each chunk's reply is kept so that an interrupted
    run resumes instead of starting again.
    """
    usage = usage or Usage()
    warnings: list[str] = []

    text, dropped = strip_back_matter(text)
    if dropped:
        print(f"  trimmed {dropped:,} characters of references/acknowledgements")

    chunk_chars = chunk_chars or llm.chunk_chars()
    # Prefer the paper's own sections; fall back to cutting by length if the
    # headings cannot be found (some PDFs convert to text without them).
    chunks = [] if by_length else chunk_by_section(text, chunk_chars)
    if chunks:
        print(f"  split by the paper's own sections ({len(chunks)} pieces, "
              f"each carrying the abstract as context)")
    else:
        chunks = chunk_text(text, chunk_chars)
        if not by_length:
            print("  no section headings found — falling back to splitting by length")
    if max_chunks and len(chunks) > max_chunks:
        # For checking that the machinery works, rather than extracting a paper.
        # Recorded in the output so a partial run is never mistaken for a full one.
        warnings.append(f"PARTIAL RUN: only the first {max_chunks} of {len(chunks)} "
                        "chunks were read — this is not a complete extraction")
        print(f"  PARTIAL RUN: reading only {max_chunks} of {len(chunks)} chunks")
        chunks = chunks[:max_chunks]
    if len(chunks) > 1 and not any("SECTION:" in c for c in chunks):
        why = ("a model on this machine handles small pieces better"
               if llm.is_local() else "the account's rate limit does not allow one request")
        print(f"  paper split into {len(chunks)} chunks of up to {chunk_chars:,} characters "
              f"({why})")

    if work_dir:
        done = len(list(work_dir.glob("pass*_*.json"))) if work_dir.exists() else 0
        if done:
            print(f"  resuming: {done} chunk reply/replies already on disk, "
                  f"they will not be paid for again")

    print("  pass A — listing materials, descriptions and property abbreviations…")
    sample_groups, property_groups = [], []
    for i, chunk in enumerate(chunks, start=1):
        body, note = _ask_chunk(prompt_samples(chunk), model,
                                _cache_path(work_dir, "passA", i), "text:samples", usage)
        warnings += body.get("_warnings", [])
        found = body.get("samples", [])
        sample_groups.append(found)
        property_groups += body.get("properties", []) or []
        if len(chunks) > 1:
            cost = note or f"{body.get('_tokens', 0):,} tokens"
            print(f"    chunk {i}/{len(chunks)}: {len(found)} material(s), {cost}")

    properties = merge_properties(property_groups)
    paper_alias_map = property_aliases.build_paper_map(properties)
    if properties:
        print(f"    {len(properties)} quantity name(s) with their abbreviations")

    samples = merge_samples(sample_groups)
    names = [str(s.get("sample_name", "")).strip() for s in samples if s.get("sample_name")]
    print(f"    {len(names)} material(s) after merging: "
          f"{', '.join(names[:6])}{'…' if len(names) > 6 else ''}")

    if not names:
        print("    WARNING: no materials found — the value pass has nothing to link to.")

    print("  pass B — extracting measurements…")
    records = []
    truncated_chunks = 0
    for i, chunk in enumerate(chunks, start=1):
        body, note = _ask_chunk(prompt_records(chunk, names), model,
                                _cache_path(work_dir, "passB", i), "text:records", usage)
        warnings += body.get("_warnings", [])
        found = body.get("records", [])
        records += found
        truncated_chunks += 1 if body.get("_truncated") else 0
        if len(chunks) > 1:
            cost = note or f"{body.get('_tokens', 0):,} tokens"
            print(f"    chunk {i}/{len(chunks)}: {len(found)} measurement(s), {cost}")

    print(f"    {len(records)} measurement(s) in total, ${usage.cost_usd:.4f} so far")

    # A truncated reply means records were lost, and the count will differ between
    # otherwise identical runs. That must never pass silently: it looks like the
    # paper simply contained fewer values.
    cut_off = max(len([r for r in usage.per_call if r.was_truncated]), truncated_chunks)
    if cut_off:
        warnings.append(
            f"{cut_off} model reply/replies were cut off at the output limit "
            f"({llm.settings.llm_local_max_output_tokens if llm.is_local() else llm.settings.llm_max_output_tokens:,} "
            "tokens), so some measurements are missing. Raise that limit if the "
            "model's context window has room for it, or lower --chunk-chars so "
            "each reply has less to say. Check the window first: `ollama ps` must "
            "show a CONTEXT larger than prompt + output, or the model silently "
            "drops the start of the prompt instead of erroring.")
        print(f"    WARNING: {cut_off} reply/replies hit the output limit. "
              f"This extraction is INCOMPLETE — reduce --chunk-chars and re-run.")

    # Keep what the paper printed, and add a normalised name beside it. The paper's
    # own abbreviation list wins over the project-wide table. A condition that was
    # written into the property name ("<Gp> 23 °C") is moved to where it belongs.
    for record in records:
        printed = str(record.get("property", "")).strip()
        record["property_as_written"] = printed
        base, embedded_condition = property_aliases.strip_condition(printed)
        record["property"] = property_aliases.normalise(printed, paper_alias_map)
        if embedded_condition:
            existing = str(record.get("condition", "")).strip()
            if not existing or existing == "not_reported":
                record["condition"] = embedded_condition
            elif embedded_condition.lower() not in existing.lower():
                record["condition"] = f"{existing}; {embedded_condition}"

    renamed = sum(1 for r in records
                  if r["property"].lower() != r["property_as_written"].lower())
    if renamed:
        print(f"    {renamed} property name(s) normalised "
              f"(printed form kept alongside)")

    # The condition field must describe the environment during measurement, not the
    # technique used. Flag rather than rewrite: moving text between fields
    # automatically risks losing it, and we want to know if the instruction worked.
    technique_words = ("dsc", "gpc", "ftir", "tga", "nmr", "sem", "rheometer",
                       "zwick", "netzsch", "instron", "spectrometer", "indexer")
    misfiled = [r for r in records
                if any(w in str(r.get("condition", "")).lower() for w in technique_words)]
    if misfiled:
        warnings.append(f"{len(misfiled)} condition field(s) appear to describe the "
                        "technique rather than the measurement environment")
        print(f"    {len(misfiled)} condition(s) look like a technique, not an environment "
              f"— flagged for review")

    # copolymer_composition is new and sits next to a field that sounds like it.
    # The predictable mistake is filing a blend ("PE100 + 5 wt% LDPE") as though the
    # monomers had been polymerised together. Flagged, not corrected: which of the
    # two is right is a chemistry judgement, and the reviewer can see both fields.
    confused = [(s, why) for s in samples
                if (why := _not_a_chain_composition(s.get("copolymer_composition")))]
    if confused:
        shown = "; ".join(f"{s.get('sample_name', '?')} — {why}"
                          for s, why in confused[:4])
        warnings.append(
            f"{len(confused)} copolymer_composition value(s) do not describe the "
            f"repeat units of a polymer chain: {shown}")
        print(f"    {len(confused)} copolymer composition(s) look misfiled "
              f"— flagged for review")

    unrecognised = property_aliases.unknown_properties(
        [r["property"] for r in records])
    unrecognised = [p for p in unrecognised
                    if property_aliases._fold(p) not in paper_alias_map]
    if unrecognised:
        warnings.append("property names not in the alias table, left as written: "
                        + ", ".join(unrecognised[:12]))
        print(f"    {len(unrecognised)} property name(s) not recognised, kept as written: "
              f"{', '.join(unrecognised[:4])}{'…' if len(unrecognised) > 4 else ''}")

    reply_b = usage.per_call[-1] if usage.per_call else None
    # Snap value-pass names back onto the roster where they differ only in case,
    # spacing or punctuation. Without this, "R-HDPE 2" and "R-HDPE 2'" become two
    # different materials in the dataset — a silent data-quality failure.
    roster_by_key = {name_key(n): n for n in names}
    repaired = 0
    for record in records:
        raw = str(record.get("sample_id", "")).strip()
        if not raw or raw.upper() == "UNRESOLVED" or raw in roster_by_key.values():
            continue
        match = roster_by_key.get(name_key(raw))
        if match:
            record["sample_id"] = match
            repaired += 1
    if repaired:
        print(f"    {repaired} record(s) had their material name normalised to the roster")

    unresolved = sum(1 for r in records if str(r.get("sample_id", "")).upper() == "UNRESOLVED")
    if unresolved:
        warnings.append(f"{unresolved} record(s) could not be tied to a material")
        print(f"    NOTE: {unresolved} record(s) marked UNRESOLVED — these will be flagged")

    # A name still missing from the roster is usually a real material the first pass
    # overlooked (the blends in a contamination study, for instance). Adding it keeps
    # every record pointing at a listed material — a record whose material does not
    # exist would break the dataset — and marks it so a reviewer can fill in the
    # description that was never captured.
    known = set(names) | {"UNRESOLVED"}
    discovered = sorted({str(r.get("sample_id", "")).strip() for r in records} - known - {""})
    for name in discovered:
        samples.append({
            "sample_name": name,
            "polymer_type": "not_reported",
            "source": "not_reported",
            "composition": "not_reported",
            "prior_use": "not_reported",
            "processing_history": "not_reported",
            "forming_method": "not_reported",
            "_discovered_in_values_pass": True,
        })
        names.append(name)
    if discovered:
        warnings.append(
            "these materials appeared only when values were extracted, so they have no "
            f"description yet — please check: {', '.join(discovered)}")
        print(f"    NOTE: {len(discovered)} material(s) found only in the value pass, "
              f"added without a description: {', '.join(discovered[:3])}"
              f"{'…' if len(discovered) > 3 else ''}")

    # A material with no measurements whose name is a variant of one that does have
    # them is a naming artefact, not a material — models emit "HDPE 2" alongside
    # "R-HDPE 2". Dropping these is safe because they carry no data. A material with
    # no measurements and no similar neighbour is kept: the paper may genuinely list
    # something it did not measure, and that is information.
    used = {str(r.get("sample_id", "")).strip() for r in records}
    duplicate_pairs = find_near_duplicates(names)
    has_twin = {name for pair in duplicate_pairs for name in pair}
    phantoms = [n for n in names if n not in used and n in has_twin]
    if phantoms:
        samples = [s for s in samples if s.get("sample_name") not in phantoms]
        names = [n for n in names if n not in phantoms]
        warnings.append("dropped naming variants with no measurements: "
                        + ", ".join(phantoms))
        print(f"    dropped {len(phantoms)} naming variant(s) with no measurements: "
              f"{', '.join(phantoms[:4])}{'…' if len(phantoms) > 4 else ''}")

    duplicates = find_near_duplicates(names)
    if duplicates:
        for a, b in duplicates:
            warnings.append(f"possible duplicate materials, please check: '{a}' and '{b}'")
        print(f"    NOTE: {len(duplicates)} possible duplicate material name(s) — "
              f"flagged for review, not merged automatically")

    return {
        "paper": {"doi": doi},
        "source": "text",
        "model": reply_b.model if reply_b else (model or ""),
        "chunks": len(chunks),
        "properties": properties,
        "samples": samples,
        "records": records,
        "extraction_notes": warnings,
        "usage": {"calls": usage.calls, "tokens": usage.prompt_tokens + usage.completion_tokens,
                  "cost_usd": round(usage.cost_usd, 6), "seconds": round(usage.seconds, 1)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract materials and measurements from paper text.")
    parser.add_argument("text_file", help="plain-text file produced by stage 2")
    parser.add_argument("--doi", default="", help="DOI, recorded in the output")
    parser.add_argument("--model", default=None, help="override MODEL_TEXT")
    parser.add_argument("--out", default=None, help="output JSON path")
    parser.add_argument("--max-chars", type=int, default=0,
                        help="truncate the text (for a cheap smoke test)")
    parser.add_argument("--chunk-chars", type=int, default=0,
                        help="characters per request; defaults to LLM_CHUNK_CHARS in .env")
    args = parser.parse_args()

    problems = llm.check_config()
    if problems:
        print("Cannot run:")
        for p in problems:
            print(f"  - {p}")
        return 1

    path = Path(args.text_file)
    if not path.exists():
        print(f"ERROR: no such file: {path}")
        return 1
    text = path.read_text(encoding="utf-8")
    if args.max_chars:
        text = text[:args.max_chars]

    print(f"Paper text : {path.name} ({len(text):,} characters)")
    print(f"Model      : {args.model or 'MODEL_TEXT from .env'}")

    result = extract(text, doi=args.doi, model=args.model,
                     chunk_chars=args.chunk_chars or None)

    out = Path(args.out) if args.out else path.with_suffix(".text_records.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    u = result["usage"]
    print(f"\nWritten    : {out}")
    print(f"Total      : {u['calls']} calls, {u['tokens']:,} tokens, "
          f"${u['cost_usd']:.4f}, {u['seconds']}s")
    return 0


if __name__ == "__main__":
    safely.guard(main)
