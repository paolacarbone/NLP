# Annotation Guidelines — DRAFT v0.1

Project: Annotated Corpus for Polymer Property Extraction (recycled HDPE)
Annotators: Shreyas, Miltiades
Tool: BRAT

## Entity types (core three, per Miltiades' example legend)

| Type | Colour | Definition | Examples |
|---|---|---|---|
| POLYMER | Yellow | Polymer names and trade names; differentiate between branching/sample grades | HDPE, BL3, BL4, EX3, rPE-HD, PE |
| PROPERTY | Purple | Quantities describing intrinsic characteristics of a polymer | tensile modulus, MFI, zero shear viscosity, PDI, Mw, branching index |
| CONDITION | Cyan | Environment/conditions a polymer is in when properties are measured; not intrinsic but affects the measurement | 180 °C, 5 kg load, 0.01–600 s⁻¹, nitrogen atmosphere |

## Extended types (from project plan — confirm with Miltiades)

- METHOD — characterisation methods/instruments: GPC, FTIR, DSC, MCR rheometer
- VALUE — numerical value + unit: 0.83 g/10 min, 1250 MPa
- SOURCE — material source/grade: post-consumer recyclate, bottle-grade, virgin
- PROCESSING — processing history: extrusion cycles, wash conditions
- COMPOSITION — contamination/additives: PP contamination (wt%), filler content

## Relations

Triplet structure: [POLYMER] —has_property→ [PROPERTY] —has_value→ [VALUE] —measured_at→ [CONDITION]

## Open questions / edge cases (to resolve in first meeting)

1. Value + unit: single VALUE entity, or separate VALUE and UNIT?
2. Abbreviations: tag every occurrence of "MFI", or only first definition "melt flow index (MFI)"?
3. Tables: annotate table content, text only, or extract tables separately?
4. Generic mentions ("the polymer", "all samples") — tag or skip?
5. Ranges ("0.001–100 s⁻¹") — one entity?
6. Start with 3 core types or all 8 from day one?

## Decisions log

| Date | Decision | Reason |
|---|---|---|
| | | |
