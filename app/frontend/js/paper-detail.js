// Paper detail page: editable measurements and material descriptions.

import { VERDICTS, api } from "./api.js";
import { debounceEach, esc, flashRow, getEditor, qs, setEditor, toast, truncate } from "./utils.js";

const doi = qs("doi");
const recordsBody = document.querySelector("#records tbody");
const samplesTable = document.querySelector("#samples");

let data = null;          // whole payload from /api/papers/{doi}
let nameOf = {};          // sample_uid -> readable name
let filter = "all";
let search = "";

// --- rendering: measurements ---------------------------------------------

// Row state reflects verification and review, not which model found the value.
// (Model agreement was only meaningful while several models were being compared;
// the production pipeline uses one model to extract and one to verify.)
function rowClass(record) {
  const classes = [];
  if (record.verdict === "Correct") classes.push("confirmed");
  else if (record.verdict) classes.push("disputed");
  if (record.is_flagged) classes.push("flagged");
  // A record a reviewer has rejected stays in the dataset — the group asked for
  // that, so the judgement is recorded alongside the data rather than the row
  // vanishing. It is dimmed instead of removed, and brightens on hover.
  if (record.verdict && record.verdict !== "Correct") classes.push("settled");
  return classes.join(" ");
}

// Whether both extraction passes found this value independently. On the
// reference paper every confirmed record was correct; single-pass ones were not.
// It is the most useful column on the page, so it gets its own cell.
function confidenceCell(record) {
  if (record.confidence === "confirmed") {
    return '<span class="tier" title="The text pass and the table pass found this ' +
           'value independently">both passes</span>';
  }
  if (record.confidence === "single_pass") {
    return '<span class="tier single" title="Only one pass found this value — ' +
           'worth checking">one pass</span>';
  }
  return '<span class="pill" title="Loaded before confidence was recorded">—</span>';
}

// What the automatic checks concluded about this record.
function checksCell(record) {
  const checks = record.checks || {};
  const names = Object.keys(checks);
  if (!names.length) {
    return '<span class="pill" title="The verification step has not run on this record yet">not checked</span>';
  }
  const failed = names.filter((n) => checks[n] === false);
  if (failed.length) {
    return `<span class="pill flag" title="Failed: ${esc(failed.join(", "))}">${failed.length} failed</span>`;
  }
  return `<span class="pill ok" title="Passed: ${esc(names.join(", "))}">verified</span>`;
}

function verdictOptions(selected) {
  return VERDICTS.map((v) =>
    `<option value="${esc(v)}"${v === selected ? " selected" : ""}>${esc(v || "—")}</option>`).join("");
}

function sourceCell(record) {
  // Prefer the table position when the value came from a table; otherwise the quote.
  if (record.location) return `<span class="small muted">${esc(truncate(record.location, 40))}</span>`;
  if (record.evidence) return `<span class="small muted" title="${esc(record.evidence)}">${esc(truncate(record.evidence, 40))}</span>`;
  return '<span class="muted small">—</span>';
}

function matches(record) {
  if (filter === "failed" && !record.is_flagged) return false;
  if (filter === "unchecked" && Object.keys(record.checks || {}).length) return false;
  if (filter === "unreviewed" && record.verdict) return false;
  if (filter === "corrected" && !record.was_corrected) return false;
  if (search) {
    const haystack = [nameOf[record.sample_uid], record.property, record.value,
                      record.condition, record.method].join(" ").toLowerCase();
    if (!haystack.includes(search)) return false;
  }
  return true;
}

function renderRecords() {
  const rows = data.records.filter(matches);
  document.getElementById("record-count").textContent =
    `${rows.length} of ${data.records.length} shown`;

  if (!rows.length) {
    recordsBody.innerHTML = `<tr><td colspan="11" class="state">Nothing matches this filter.</td></tr>`;
    return;
  }

  recordsBody.innerHTML = rows.map((r) => `
    <tr class="${rowClass(r)}" data-id="${esc(r.record_id)}">
      <td class="small">${esc(nameOf[r.sample_uid] || r.sample_uid) ||
        '<span class="pill flag" title="This value was not matched to any material">unlinked</span>'}</td>
      <td>
        <input class="cell-input" data-field="property" value="${esc(r.property)}">
        ${r.property_as_written && r.property_as_written.toLowerCase() !== r.property.toLowerCase()
          ? `<div class="small muted" title="as printed in the paper">printed: ${esc(r.property_as_written)}</div>` : ""}
      </td>
      <td>
        <input class="cell-input w-value" data-field="value" value="${esc(r.value)}">
        ${r.was_corrected ? `<div class="small"><span class="pill corrected">was ${esc(r.value_original)}</span></div>` : ""}
      </td>
      <td><input class="cell-input" data-field="unit" value="${esc(r.unit)}" style="min-width:70px"></td>
      <td><input class="cell-input w-cond" data-field="condition" value="${esc(r.condition)}"></td>
      <td><input class="cell-input" data-field="method" value="${esc(r.method)}" style="min-width:100px"></td>
      <td class="tight">${confidenceCell(r)}</td>
      <td class="tight">${checksCell(r)}</td>
      <td><select class="cell-select" data-field="verdict">${verdictOptions(r.verdict)}</select></td>
      <td><input class="cell-input w-note" data-field="note" value="${esc(r.note)}"></td>
      <td>${sourceCell(r)}</td>
    </tr>`).join("");
}

// --- rendering: materials -------------------------------------------------

// Column order follows the priority the group asked for, with anything else after.
const FIELD_ORDER = ["polymer_type", "commercial_name", "copolymer_composition",
                     "composition", "contamination",
                     "state", "prior_use", "forming_method", "processing_history", "source"];

function orderedFields(fields) {
  const known = FIELD_ORDER.filter((f) => fields.includes(f));
  return [...known, ...fields.filter((f) => !FIELD_ORDER.includes(f))];
}

function renderSamples() {
  const fields = orderedFields(data.metadata_fields);
  const head = ["ID", "Material", "Also called",
                ...fields.map((f) => f.replace(/_/g, " ")), "Verdict", "Note"];
  samplesTable.querySelector("thead").innerHTML =
    `<tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr>`;

  const body = data.samples.map((s) => `
    <tr data-uid="${esc(s.sample_uid)}">
      <td class="mono small tight">${esc(s.sample_uid)}</td>
      <td><strong>${esc(s.sample_name)}</strong>
        <div class="small muted">${esc(s.found_by) || "—"}</div></td>
      <td><input class="cell-input" data-field="aliases" value="${esc(s.aliases || "")}"
          style="min-width:150px" placeholder="other names, separated by ;"></td>
      ${fields.map((f) => `<td><input class="cell-input" data-meta="${esc(f)}"
          value="${esc(s.metadata[f] || "")}" style="min-width:150px"></td>`).join("")}
      <td><select class="cell-select" data-field="verdict">${verdictOptions(s.verdict)}</select></td>
      <td><input class="cell-input w-note" data-field="note" value="${esc(s.note)}"></td>
    </tr>`).join("");
  samplesTable.querySelector("tbody").innerHTML = body ||
    `<tr><td colspan="${head.length}" class="state">No materials found for this paper.</td></tr>`;
}

// --- rendering: the tables printed in the paper ---------------------------
// Shown as images cropped from the PDF. These journals typeset tables without
// ruling lines, so any automatic grid parse is unreliable — the published image
// is the honest thing to show a reviewer checking a value.

let tablesLoaded = false;

async function renderTables() {
  if (tablesLoaded) return;
  const host = document.getElementById("tables-list");
  host.innerHTML = '<div class="state">Reading the PDF…</div>';
  try {
    const { tables } = await api.listTables(doi);
    if (!tables.length) {
      host.innerHTML = `<div class="state">No tables detected in this PDF.
        <div class="small muted">Tables are located by their “Table N” caption.</div></div>`;
      tablesLoaded = true;
      return;
    }
    host.innerHTML = tables.map((t) => `
      <div class="card table-card">
        <div class="table-head">
          <strong>Table ${esc(t.number)}</strong>
          <span class="muted small">page ${t.page}</span>
          <span class="grow"></span>
          <a class="btn small-btn" href="${api.tableImageUrl(doi, t.index)}" target="_blank">Open full size</a>
        </div>
        <div class="table-caption small muted">${esc(t.caption)}</div>
        <img class="table-img" loading="lazy"
             src="${api.tableImageUrl(doi, t.index)}"
             alt="Table ${esc(t.number)} from page ${t.page}">
        <details class="raw">
          <summary class="small">Show as text (${t.text_lines.length} lines)</summary>
          <pre class="raw-text">${esc(t.text_lines.join("\n"))}</pre>
        </details>
      </div>`).join("");
    tablesLoaded = true;
  } catch (error) {
    host.innerHTML = `<div class="state error">Could not read the tables.
      <div class="small">${esc(error.message)}</div></div>`;
  }
}

// --- header and tiles -----------------------------------------------------

function renderHeader() {
  const p = data.paper, s = data.summary;
  document.getElementById("paper-title").textContent =
    p.title || "(title not found in Crossref)";
  document.getElementById("paper-meta").innerHTML = [
    esc(p.authors), p.year, esc(p.journal),
    p.n_pages ? `${p.n_pages} pages` : "",
    `<span class="mono small">${esc(p.doi)}</span>`,
  ].filter(Boolean).join(" · ");

  // How many records still need a person: anything flagged or seen by only one
  // pass, minus those already given a verdict. Same rule as the queue itself.
  const outstanding = data.records.filter(
    (r) => !r.verdict &&
           (Object.values(r.checks || {}).some((v) => v === false) ||
            r.confidence !== "confirmed")).length;
  const reviewLink = document.getElementById("review-link");
  if (reviewLink) {
    reviewLink.href = `/review?doi=${encodeURIComponent(p.doi)}`;
    reviewLink.textContent = outstanding
      ? `Review ${outstanding} record${outstanding === 1 ? "" : "s"} that need checking`
      : "Nothing needs checking";
    if (!outstanding) reviewLink.classList.remove("solid");
  }

  const unchecked = data.records.filter((r) => !Object.keys(r.checks || {}).length).length;
  document.getElementById("tiles").innerHTML = [
    ["Materials", s.samples, false],
    ["Measurements", s.records, false],
    ["Checks failed", s.flagged, true],
    ["Not checked", unchecked, true],
    ["Reviewed", s.reviewed, false],
    ["Corrected", s.corrected, false],
  ].map(([label, n, warn]) =>
    `<div class="tile${warn && n ? " warn" : ""}"><div class="n">${n}</div><div class="l">${label}</div></div>`
  ).join("");
}

// --- saving ---------------------------------------------------------------

async function saveRecord(row, field, value) {
  const id = row.dataset.id;
  try {
    await api.patchRecord(id, { [field]: value });
    const record = data.records.find((r) => r.record_id === id);
    if (record) {
      record[field] = value;
      if (field === "value") record.was_corrected = value !== record.value_original;
    }
    flashRow(row, "ok");
  } catch (error) {
    flashRow(row, "error");
    toast(`Could not save: ${error.message}`, "error");
  }
}

async function saveSample(row, payload) {
  try {
    await api.patchSample(row.dataset.uid, payload);
    flashRow(row, "ok");
  } catch (error) {
    flashRow(row, "error");
    toast(`Could not save: ${error.message}`, "error");
  }
}

// Debounced per cell, not globally. A single shared timer meant that typing in
// one row and then moving to another cancelled the first row's pending save —
// the edit vanished with no error and nothing on screen to suggest it had.
const debouncedRecord = debounceEach((row, field, value) => saveRecord(row, field, value), 700);
const debouncedSample = debounceEach((row, payload) => saveSample(row, payload), 700);

// One listener per table rather than per cell: rows are re-rendered often, and
// re-attaching hundreds of listeners each time is how these pages get slow.
function wireTable(container, kind) {
  container.addEventListener("input", (e) => {
    const input = e.target;
    if (!input.classList.contains("cell-input")) return;
    const row = input.closest("tr");
    // The key identifies the cell, so two cells never cancel each other.
    if (kind === "records") {
      debouncedRecord(`${row.dataset.id}:${input.dataset.field}`,
                      row, input.dataset.field, input.value);
    } else if (input.dataset.meta) {
      debouncedSample(`${row.dataset.uid}:${input.dataset.meta}`,
                      row, { metadata: { [input.dataset.meta]: input.value } });
    } else {
      debouncedSample(`${row.dataset.uid}:${input.dataset.field}`,
                      row, { [input.dataset.field]: input.value });
    }
  });

  // Dropdowns save immediately — a verdict is a deliberate act, not typing.
  container.addEventListener("change", (e) => {
    const select = e.target;
    if (!select.classList.contains("cell-select")) return;
    const row = select.closest("tr");
    if (kind === "records") saveRecord(row, "verdict", select.value);
    else saveSample(row, { verdict: select.value });
  });
}

// --- load -----------------------------------------------------------------

async function load() {
  if (!doi) {
    document.getElementById("paper-title").textContent = "No paper specified";
    return;
  }
  try {
    data = await api.getPaper(doi);
    nameOf = Object.fromEntries(data.samples.map((s) => [s.sample_uid, s.sample_name]));
    renderHeader();
    renderRecords();
    renderSamples();
  } catch (error) {
    document.getElementById("paper-title").textContent = "Could not load this paper";
    recordsBody.innerHTML = `<tr><td colspan="11" class="state error">${esc(error.message)}</td></tr>`;
  }
}

// --- wiring ---------------------------------------------------------------

const TABS = ["records", "samples", "tables"];

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const chosen = tab.dataset.tab;
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t === tab));
    TABS.forEach((name) => {
      document.getElementById(`tab-${name}`).hidden = name !== chosen;
    });
    // The PDF is only read when the tab is first opened, not on page load.
    if (chosen === "tables") renderTables();
  });
});

document.querySelectorAll(".chip[data-filter]").forEach((chip) => {
  chip.addEventListener("click", () => {
    filter = chip.dataset.filter;
    document.querySelectorAll(".chip[data-filter]").forEach((c) => c.classList.toggle("on", c === chip));
    renderRecords();
  });
});

document.getElementById("search").addEventListener("input", (e) => {
  search = e.target.value.trim().toLowerCase();
  renderRecords();
});

const editorInput = document.getElementById("editor");
editorInput.value = getEditor();
editorInput.addEventListener("change", () => setEditor(editorInput.value.trim()));

wireTable(document.querySelector("#records"), "records");
wireTable(samplesTable, "samples");

load();
