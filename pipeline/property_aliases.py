"""Turning the many names a paper uses for one quantity into a single name.

The problem this solves, from review feedback: a paper prints "⟨Gp⟩" in its table
and "strain hardening modulus" in its text. Two models extracted the same value and
disagreed only on what to call it, so the record appeared twice — and a reader of
the final dataset could not tell what "⟨Gp⟩" meant without opening the paper.

The approach mirrors how samples are handled:

  * the name exactly as printed is always kept (`property_as_written`)
  * a canonical name is recorded alongside it, for grouping and for the dataset
  * each paper's own abbreviation list is extracted and used first, because the
    paper is the authority on what its own shorthand means
  * this project-wide map is the fallback, and grows as new papers are read

Nothing is ever discarded: if a name cannot be normalised it is carried through
unchanged rather than guessed at.
"""

from __future__ import annotations

import re
import unicodedata

# canonical name -> the forms seen in papers.
# Keep abbreviations here; wording variations are handled by normalisation below.
ALIASES: dict[str, list[str]] = {
    "strain hardening modulus": ["gp", "g p", "gp modulus", "shm", "strain hardening modulus gp"],
    "stepwise isothermal segregation ratio": ["sis", "sis ratio", "stepwise isothermal segregation"],
    "natural draw ratio": ["ndr"],
    "environmental stress cracking resistance": [
        "escr", "environmental stress crack resistance", "environmental stress cracking",
        "esc resistance", "failure time", "time to failure"],
    "melt flow rate": ["mfr", "mfi", "melt flow index", "melt mass flow rate", "melt index"],
    "melt volume rate": ["mvr", "melt volume flow rate"],
    "density": ["specific gravity"],
    "crystallinity": ["degree of crystallinity", "percent crystallinity", "xc", "wc"],
    "melting temperature": ["tm", "melting peak", "melting point", "peak melting temperature"],
    "crystallisation temperature": ["tc", "crystallization temperature", "crystallisation peak"],
    "tensile modulus": ["e modulus", "youngs modulus", "young s modulus", "elastic modulus",
                        "modulus of elasticity"],
    "yield stress": ["yield strength", "tensile stress at yield", "sigma y"],
    "elongation at break": ["strain at break", "tensile strain at break", "eb",
                            "elongation at fracture"],
    "tensile strength": ["ultimate tensile strength", "uts", "tensile stress at break"],
    "charpy impact strength": ["charpy", "charpy notched impact strength", "notched impact strength",
                               "nis", "charpy impact"],
    "izod impact strength": ["izod", "izod notched impact strength"],
    "number average molecular weight": ["mn"],
    "weight average molecular weight": ["mw"],
    "z average molecular weight": ["mz"],
    "molecular weight distribution": ["mwd", "polydispersity", "polydispersity index", "pdi",
                                      "mw mn", "dispersity"],
    "zero shear viscosity": ["eta0", "eta 0", "zero shear rate viscosity", "n0"],
    "storage modulus": ["g prime", "g1"],
    "loss modulus": ["g double prime", "g2"],
    "complex viscosity": ["eta star", "eta complex"],
    "long chain branching": ["lcb"],
    "short chain branching": ["scb", "short chain branches"],
    "branching index": ["g prime index", "branching factor"],
    "oxidation induction time": ["oit"],
    "vicat softening temperature": ["vicat", "vst"],
    "shore d hardness": ["shore d", "hardness shore d"],
    "ash content": ["ash", "residual ash"],
    "pyrolysis residue": ["residual mass", "inorganic residue"],
}

# Words that add nothing to identity and only create spurious distinctions.
NOISE = re.compile(
    r"\b(the|a|an|of|for|at|in|on|value|values|results?|measured|test|tests|testing|data)\b")

# Conditions sometimes get glued onto a property name: "<Gp> 23 °C", "MFR (5 kg)".
# They belong in the condition field, not the name.
TRAILING_CONDITION = re.compile(
    r"\s*[\(\[]?\s*(?:at\s*)?-?\d+[.,]?\d*\s*(?:°\s*c|degc|c|k|kg|g|min|h|hours?|s|rpm|%)"
    r"\s*[\)\]]?\s*$", re.IGNORECASE)


def _fold(text: str) -> str:
    """Comparison form: no accents, no maths brackets, no punctuation, lower case."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("⟨", " ").replace("⟩", " ").replace("<", " ").replace(">", " ")
    text = text.lower()
    text = re.sub(r"[_\-–—/]", " ", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Strip filler words only when something identifying survives. Single letters
    # are real identifiers in this field — the Mark-Houwink coefficient "a", and
    # papers that label their resins "A" and "B" — and must not be filtered away.
    without_noise = re.sub(r"\s+", " ", NOISE.sub(" ", text)).strip()
    return without_noise or text


# Built once: every alias and canonical name in folded form -> canonical name.
_LOOKUP: dict[str, str] = {}
for canonical, forms in ALIASES.items():
    _LOOKUP[_fold(canonical)] = canonical
    for form in forms:
        _LOOKUP[_fold(form)] = canonical


# Table headings carry the unit with the name: "<Gp> 80 °C [MPa]", "NDR 23 °C [-]".
# The unit belongs in its own field, so it is removed before matching the name.
TRAILING_UNIT = re.compile(r"\s*[\[\(]\s*[^\[\]\(\)]{0,18}\s*[\]\)]\s*$")


def strip_unit(name: str) -> str:
    """Remove a bracketed unit from the end of a property name."""
    cleaned = str(name).strip()
    match = TRAILING_UNIT.search(cleaned)
    if not match:
        return cleaned
    inner = match.group(0).strip(" []()")
    if not inner:
        return cleaned
    # A unit is a short symbol with no number in front of it. Anything beginning
    # with a digit is a condition — "MFR (5 kg)" — and deleting it would throw the
    # condition away rather than moving it to its own field.
    if inner[0].isdigit() or inner[0] in "-+" and inner[1:2].isdigit():
        return cleaned
    # And a real qualifier such as "(second heating scan)" is not a unit either.
    if inner == "-" or len(inner.split()) <= 2:
        return cleaned[:match.start()].strip() or cleaned
    return cleaned


def strip_condition(name: str) -> tuple[str, str]:
    """Split "⟨Gp⟩ 23 °C [MPa]" into the property and the condition stuck to it."""
    cleaned = strip_unit(name)
    match = TRAILING_CONDITION.search(cleaned)
    if not match:
        return cleaned, ""
    return cleaned[:match.start()].strip(" ,;:-–—([") or cleaned, match.group(0).strip(" ()[]")


def normalise(name: str, paper_map: dict[str, str] | None = None) -> str:
    """Canonical name for a property, or the cleaned original if unknown.

    `paper_map` is the alias list the paper itself declared, in folded form. It wins
    over the project-wide table, because a paper defining "A" as its own shorthand
    is more authoritative than a global guess.
    """
    base, _ = strip_condition(name)
    folded = _fold(base)
    if not folded:
        return str(name).strip()
    if paper_map and folded in paper_map:
        return paper_map[folded]
    if folded in _LOOKUP:
        return _LOOKUP[folded]
    # Deliberately no fuzzy fallback. Matching on a trailing word would turn
    # "tie molecule density" into "density" and "cross-link density" into "density",
    # which are different quantities entirely. An unrecognised name is carried
    # through unchanged and reported by unknown_properties() for a human to add.
    return base.strip()


def build_paper_map(properties: list[dict]) -> dict[str, str]:
    """Fold a paper's own property roster into a lookup.

    Expects entries like {"name": "strain hardening modulus", "abbreviations": ["<Gp>"]}.
    """
    lookup: dict[str, str] = {}
    conflicts: set[str] = set()
    for entry in properties or []:
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        canonical = normalise(name)          # map the full name onto the global table too
        for form in [name, *(entry.get("abbreviations", []) or [])]:
            folded = _fold(form)
            if not folded:
                continue
            if folded in lookup and lookup[folded] != canonical:
                # Two different quantities claim the same shorthand. Case folding
                # makes this likely for single letters, where "A" and "a" are
                # genuinely different in polymer science. Guessing would silently
                # attach values to the wrong quantity, so neither wins.
                conflicts.add(folded)
                continue
            lookup[folded] = canonical
    for folded in conflicts:
        lookup.pop(folded, None)
    return lookup


def unknown_properties(names: list[str]) -> list[str]:
    """Names that normalised to themselves — candidates to add to the table."""
    unknown = []
    for name in names:
        base, _ = strip_condition(name)
        if _fold(base) not in _LOOKUP:
            unknown.append(base)
    return sorted(set(unknown))
