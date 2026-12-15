// Main page: the table of processed papers.

import { api } from "./api.js";
import { esc, getEditor, setEditor, sortBy, toast, truncate } from "./utils.js";

const tbody = document.querySelector("#papers tbody");
const COLUMNS = 10;

let papers = [];
let sort = { key: "date_processed", dir: "desc" };
let search = "";

function tiles(totals) {
  const host = document.getElementById("tiles");
  const items = [
    ["Papers", totals.papers, false],
    ["Materials", totals.samples, false],
    ["Measurements", totals.records, false],
    ["Needs check", totals.flagged, true],
  ];
  host.innerHTML = items
    .map(([label, n, warn]) =>
      `<div class="tile${warn && n ? " warn" : ""}"><div class="n">${n}</div><div class="l">${label}</div></div>`)
    .join("");
}

function statusPill(status) {
  const cls = status === "complete" ? "ok" : "";
  return `<span class="pill ${cls}">${esc(status || "not started")}</span>`;
}

function render() {
  const needle = search.trim().toLowerCase();
  let rows = papers;
  if (needle) {
    rows = rows.filter((p) =>
      [p.title, p.authors, p.doi, p.journal].join(" ").toLowerCase().includes(needle));
  }
  rows = sortBy(rows, sort.key, sort.dir);

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="${COLUMNS}" class="state">${
      papers.length ? "No paper matches that search." :
      "No papers loaded yet. Run scripts/load_from_pipeline.py to add one."
    }</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map((p) => {
    const href = `/paper?doi=${encodeURIComponent(p.doi)}`;
    const title = p.title || "(title not found — open to add it)";
    return `<tr>
      <td>
        <a href="${href}"><strong>${esc(truncate(title, 78))}</strong></a>
        <div class="small mono muted">${esc(p.doi)}</div>
      </td>
      <td class="small">${esc(truncate(p.authors, 46)) || '<span class="muted">—</span>'}</td>
      <td class="tight">${p.year ?? '<span class="muted">—</span>'}</td>
      <td class="small">${esc(truncate(p.journal, 26)) || '<span class="muted">—</span>'}</td>
      <td class="num">${p.n_pages ?? "—"}</td>
      <td class="num">${p.n_samples}</td>
      <td class="num">${p.n_records}</td>
      <td class="num">${p.n_flagged ? `<span class="pill flag">${p.n_flagged}</span>` : '<span class="muted">0</span>'}</td>
      <td class="tight">${statusPill(p.review_status)}</td>
      <td class="tight small muted">${esc(p.date_processed)}</td>
    </tr>`;
  }).join("");
}

async function load() {
  tbody.innerHTML = `<tr><td colspan="${COLUMNS}" class="state">Loading…</td></tr>`;
  try {
    const data = await api.listPapers();
    papers = data.papers;
    tiles(data.totals);
    render();
  } catch (error) {
    tbody.innerHTML = `<tr><td colspan="${COLUMNS}" class="state error">
      Could not reach the spreadsheet.<br><span class="small">${esc(error.message)}</span><br>
      <span class="small muted">Check /api/health for details.</span></td></tr>`;
  }
}

// --- wiring ---------------------------------------------------------------

document.querySelectorAll("th.sortable").forEach((th) => {
  th.addEventListener("click", () => {
    const key = th.dataset.key;
    sort = { key, dir: sort.key === key && sort.dir === "asc" ? "desc" : "asc" };
    render();
  });
});

document.getElementById("search").addEventListener("input", (e) => {
  search = e.target.value;
  render();
});

document.getElementById("refresh").addEventListener("click", async () => {
  await api.clearCache();          // drop the cached copy, then re-read
  toast("Refreshed from the spreadsheet");
  load();
});

const editorInput = document.getElementById("editor");
editorInput.value = getEditor();
editorInput.addEventListener("change", () => {
  setEditor(editorInput.value.trim());
  toast(`Edits will be recorded as “${editorInput.value.trim() || "unknown"}”`);
});

load();
