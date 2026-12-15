// The review queue: one doubtful record at a time, with its evidence beside it.
//
// The page it replaces showed all 62 records of a paper and left the reviewer to
// find the 8 that mattered. This shows those 8 and nothing else. The other 54
// were found independently by both extraction passes and passed every automatic
// check — asking a chemist to scan past them is the actual cost being removed.
//
// Three decisions worth knowing:
//
//  * Rejecting never deletes. Rejected rows stay in the dataset, shown more
//    quietly, so the judgement survives with the data.
//  * Editing happens in an inline field, not window.prompt(). prompt() is blocked
//    outright in some embedded browsers — including the one built into VS Code,
//    where this was first used — so the button silently did nothing.
//  * Every decision can be undone while the page is open. Keyboard review makes
//    a mis-keystroke easy, and the alternative is re-loading the paper.

import { api } from "./api.js";
import { esc, qs, getEditor, setEditor, toast } from "./utils.js";

const doi = qs("doi");
const main = document.getElementById("main");

let queue = [];        // records still needing a decision
let settled = [];      // decided during this session: {item, previous}
let summary = {};
let tables = [];
let position = 0;
let editing = false;   // suppresses keyboard shortcuts while a field is open
// One decision at a time. Without this a held-down key, a double click, or an
// impatient second press while the first request is still in flight sends two
// PATCHes and advances the position twice — skipping a record entirely and
// writing two entries to the audit trail for one decision.
let busy = false;

const KEYS = {
  a: "Correct",
  r: "Not a real fact",
  w: "Wrong value",
  s: "Wrong sample",
  u: "Unsure",
};

async function load() {
  if (!doi) {
    main.innerHTML = `<p class="muted">No paper chosen. <a href="/">Pick one</a>.</p>`;
    return;
  }
  document.getElementById("paper-link").href = `/paper?doi=${encodeURIComponent(doi)}`;

  const editor = document.getElementById("editor");
  editor.value = getEditor();
  editor.addEventListener("change", () => setEditor(editor.value.trim()));

  try {
    const data = await api.reviewQueue(doi);
    queue = data.queue;
    summary = data.summary;
    document.getElementById("paper-link").textContent = data.title || doi;
    try {
      tables = (await api.listTables(doi)).tables || [];
    } catch {
      tables = [];       // a paper with no tables still reviews fine
    }
    render();
  } catch (e) {
    main.innerHTML = `<p class="muted">Could not load the queue: ${esc(e.message)}</p>`;
  }
}

function render() {
  if (position >= queue.length) return renderDone();

  const item = queue[position];
  const pct = queue.length ? Math.round((position / queue.length) * 100) : 100;

  main.innerHTML = `
    <div class="meta">
      <strong>${esc(summary.no_action_needed)} of ${esc(summary.records)} needed no checking.</strong>
      These ${queue.length} do.
    </div>
    <div class="progress"><span style="width:${pct}%"></span></div>
    <div class="small muted">
      ${position} decided · ${queue.length - position} to go
      ${settled.length ? ` · <a href="#" data-action="undo">undo the last one</a>` : ""}
      · <a href="#" data-action="help">keys</a>
    </div>

    <div class="review-grid" style="margin-top:0.75rem">
      <div class="card">
        ${renderTier(item)}
        ${item.reasons.map(renderReason).join("")}

        <div class="field-label">Material</div>
        <div class="field-value">${esc(item.sample_name)}</div>

        <div class="field-label">Property</div>
        <div class="field-value">${esc(item.property || item.property_as_written)}
          ${item.property_as_written && item.property_as_written !== item.property
            ? `<span class="muted small">(printed as “${esc(item.property_as_written)}”)</span>` : ""}</div>

        <div class="field-label">Value</div>
        <div id="value-slot">${renderValue(item)}</div>

        ${renderCandidates(item)}

        <div class="field-label">Where it says it came from</div>
        <div class="small">${esc(item.location || item.evidence || "not recorded")}</div>
      </div>

      <div class="card">
        <div class="small muted" style="margin-bottom:0.5rem">
          ${item.table_number
            ? `Table ${esc(item.table_number)} — click to enlarge`
            : "Source"}
        </div>
        ${renderEvidence(item)}
      </div>
    </div>

    <div class="actions">
      <button class="btn btn-yes" data-verdict="Correct">Correct<span class="key">a</span></button>
      <button class="btn" data-action="edit">Fix value<span class="key">e</span></button>
      <button class="btn btn-no" data-verdict="Not a real fact">Reject<span class="key">r</span></button>
      <button class="btn" data-verdict="Wrong value">Wrong value<span class="key">w</span></button>
      <button class="btn" data-verdict="Wrong sample">Wrong material<span class="key">s</span></button>
      <button class="btn" data-verdict="Unsure">Unsure<span class="key">u</span></button>
      <span class="grow"></span>
      <button class="btn small-btn" data-action="skip">Skip<span class="key">→</span></button>
    </div>
    <p class="small muted" style="margin-top:0.5rem">
      Rejected rows stay in the dataset, marked and shown quietly — nothing is deleted.
    </p>

    ${renderSettled()}
  `;

  wire();
}

function wire() {
  main.querySelectorAll("[data-verdict]").forEach((b) =>
    b.addEventListener("click", () => decide(b.dataset.verdict)));

  const on = (action, fn) => {
    const el = main.querySelector(`[data-action="${action}"]`);
    if (el) el.addEventListener("click", (e) => { e.preventDefault(); fn(); });
  };
  on("edit", startEdit);
  on("skip", skip);
  on("undo", undo);
  on("help", showHelp);

  // Any of the values the two passes proposed can be taken with one click.
  main.querySelectorAll("[data-candidate]").forEach((b) =>
    b.addEventListener("click", () => saveValue(b.dataset.candidate)));

  const img = main.querySelector(".evidence-img");
  if (img) img.addEventListener("click", () => img.classList.toggle("zoomed"));
}

function renderTier(item) {
  const confirmed = item.confidence === "confirmed";
  return `<div style="margin-bottom:0.6rem">
    <span class="tier ${confirmed ? "" : "single"}">${
      confirmed ? "found by both passes" : "found by one pass only"}</span>
  </div>`;
}

function renderReason(reason) {
  return `<div class="reason"><b>${esc(reason.label)}</b><p>${esc(reason.detail)}</p></div>`;
}

function renderValue(item) {
  return `<p class="value-big">${esc(item.value)}</p>
    <div class="small muted">${esc(item.unit || "no unit recorded")}${
      item.condition && item.condition !== "not_reported" ? ` · ${esc(item.condition)}` : ""}</div>
    ${item.value_original && item.value_original !== item.value
      ? `<div class="small"><span class="pill corrected">AI first said ${esc(item.value_original)}</span></div>`
      : ""}`;
}

// When the two passes disagreed, show what each of them read and let the
// reviewer pick. Without this the page can say "they disagree" but not about
// what — which is the only thing needed to decide.
function renderCandidates(item) {
  if (!item.conflict_with) return "";
  const options = item.conflict_with.split(";").map((s) => s.trim()).filter(Boolean);
  if (options.length < 2) return "";
  return `
    <div class="field-label">The two passes read</div>
    <div class="candidates">
      ${options.map((v) => `
        <button class="btn candidate${v === item.value ? " chosen" : ""}"
                data-candidate="${esc(v)}">${esc(v)}${
          v === item.value ? '<span class="key">kept</span>' : ""}</button>`).join("")}
    </div>
    <div class="small muted">Click the one the table actually shows.</div>`;
}

function renderEvidence(item) {
  // Match on the printed table number, not position — "Table 3" is the third
  // table the paper labels, which is not always the third one found.
  const match = tables.find((t) => String(t.number) === String(item.table_number));
  if (!match) {
    return `<div class="evidence-missing">
      No table image for this one.<br>
      ${item.evidence ? `<span class="small">“${esc(item.evidence)}”</span>`
                      : "The value came from the running text."}
    </div>`;
  }
  // onerror matters: the image comes from the PDF on disk, and if PDF_DIR is
  // wrong or the file has moved the browser shows a broken-image icon with no
  // explanation. Say what happened instead.
  return `<img class="evidence-img" alt="Table ${esc(item.table_number)} from the paper"
               src="${api.tableImageUrl(doi, match.index)}"
               onerror="this.replaceWith(Object.assign(document.createElement('div'),
                        {className:'evidence-missing',
                         textContent:'The table image could not be loaded. Check that the PDF is still at the path recorded for this paper.'}))">`;
}

function renderSettled() {
  if (!settled.length) return "";
  return `<div style="margin-top:1.5rem">
    <div class="small muted">Decided in this sitting</div>
    ${settled.map(({ item }) => `
      <div class="card settled" style="padding:0.5rem 0.75rem;margin-top:0.4rem">
        <span class="verdict-pill ${item.verdict === "Correct" ? "good" : "bad"}">${esc(item.verdict)}</span>
        <span class="small">${esc(item.sample_name)} · ${esc(item.property)} · ${esc(item.value)}</span>
      </div>`).join("")}
  </div>`;
}

function renderDone() {
  const tpl = document.getElementById("tpl-done").content.cloneNode(true);
  // "0 decided in this sitting" reads as a failure when in fact there was never
  // anything to do. Two different situations, two different sentences.
  tpl.getElementById("done-detail").textContent = settled.length
    ? `${settled.length} decided in this sitting. ${summary.no_action_needed} of ` +
      `${summary.records} records never needed a person.`
    : `All ${summary.records} records passed the automatic checks and were found ` +
      `by both extraction passes. Nothing was left for a person to judge.`;
  tpl.getElementById("done-back").href = `/paper?doi=${encodeURIComponent(doi)}`;
  main.innerHTML = "";
  main.appendChild(tpl);

  // Undo still has to work after the last decision, otherwise the final record
  // of a paper is the one mistake that cannot be taken back.
  if (settled.length) {
    const again = document.createElement("p");
    again.innerHTML = `<a href="#" data-action="undo">Undo the last one</a>`;
    again.querySelector("a").addEventListener("click", (e) => {
      e.preventDefault();
      undo();
    });
    main.appendChild(again);
  }
}

// --- editing ----------------------------------------------------------------

// An inline field, not window.prompt(). prompt() is blocked in VS Code's
// built-in browser and in any sandboxed iframe, where it returns null without
// showing anything — the button appeared to do nothing at all.
function startEdit() {
  const item = queue[position];
  if (!item || editing) return;
  editing = true;

  const slot = document.getElementById("value-slot");
  slot.innerHTML = `
    <input id="value-input" class="cell-input" value="${esc(item.value)}"
           style="font-size:1.2rem;width:100%;max-width:18rem" aria-label="Corrected value">
    <div class="small muted" style="margin-top:0.3rem">
      Enter to save · Esc to cancel. The AI's original
      (${esc(item.value_original || item.value)}) is kept either way.
    </div>
    <div id="edit-error" class="small" style="color:#a5442f"></div>`;

  const input = document.getElementById("value-input");
  input.focus();
  input.select();

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); saveValue(input.value); }
    if (e.key === "Escape") { e.preventDefault(); cancelEdit(); }
  });

  // Cancelling on blur has to wait a tick. A click on another control fires
  // blur BEFORE the click, so cancelling immediately re-renders the page and
  // destroys the button the reviewer was aiming at — the click then lands on
  // nothing. Clicking one of the competing values while editing did exactly
  // that, and looked like the button was broken.
  input.addEventListener("blur", () => {
    setTimeout(() => { if (editing) cancelEdit(); }, 150);
  });
}

function cancelEdit() {
  if (!editing) return;
  editing = false;
  render();
}

function skip() {
  if (busy || editing) return;
  position = Math.min(position + 1, queue.length);
  render();
}

function back() {
  if (busy || editing || position === 0) return;
  position -= 1;
  render();
}

async function saveValue(raw) {
  const item = queue[position];
  if (!item || busy) return;
  const next = String(raw).trim();

  const error = document.getElementById("edit-error");
  if (!next) {
    if (error) error.textContent = "A value cannot be blank. Use Reject instead.";
    else toast("A value cannot be blank. Use Reject instead.", "error");
    return;
  }
  editing = false;
  if (next === item.value) return decide("Correct");

  busy = true;
  try {
    await api.patchRecord(item.record_id, { value: next, verdict: "Wrong value" });
    settled.unshift({ item: { ...item, value: next, verdict: "Wrong value" },
                      previous: { value: item.value, verdict: item.verdict },
                      at: position });
    position += 1;
    render();
    toast(`Saved ${next}`);
  } catch (e) {
    toast(`Could not save: ${e.message}`, "error");
    render();
  } finally {
    busy = false;
  }
}

async function decide(verdict) {
  const item = queue[position];
  if (!item || editing || busy) return;
  busy = true;
  try {
    await api.patchRecord(item.record_id, { verdict });
    // `at` remembers where this record sat, so undo returns to the right place
    // even if records were skipped in between.
    settled.unshift({ item: { ...item, verdict },
                      previous: { value: item.value, verdict: item.verdict },
                      at: position });
    position += 1;
    render();
  } catch (e) {
    toast(`Could not save: ${e.message}`, "error");
  } finally {
    busy = false;
  }
}

// Puts the record back in front of you and restores what it said before. The
// audit trail keeps both changes — undo is a correction, not an erasure.
async function undo() {
  if (busy) return;
  const last = settled[0];
  if (!last) return;
  busy = true;
  try {
    await api.patchRecord(last.item.record_id, {
      value: last.previous.value,
      // An empty verdict means "not yet decided", which is what undo restores.
      // The API ignores nulls, so this must be an empty string.
      verdict: last.previous.verdict || "",
    });
    settled.shift();
    // Jump back to where that record actually was. Decrementing by one is wrong
    // as soon as anything has been skipped: it lands on the skipped record and
    // leaves the undone one behind, still needing a decision.
    position = typeof last.at === "number" ? last.at : Math.max(0, position - 1);
    render();
    toast("Undone");
  } catch (e) {
    toast(`Could not undo: ${e.message}`, "error");
  } finally {
    busy = false;
  }
}

// An inline panel, not a toast. The toast was too small for eight shortcuts and
// disappeared while it was still being read.
function showHelp() {
  const existing = main.querySelector(".keyhelp");
  if (existing) return existing.remove();

  const keys = [
    ["a", "correct as it stands"],
    ["e", "fix the value"],
    ["r", "reject — kept in the data, marked"],
    ["w", "wrong value"],
    ["s", "wrong material"],
    ["u", "unsure, leave for someone else"],
    ["→", "skip without deciding"],
    ["←", "go back one"],
    ["z", "undo the last decision"],
  ];
  const panel = document.createElement("div");
  panel.className = "card keyhelp";
  panel.innerHTML = `<strong class="small">Keys</strong>
    <dl>${keys.map(([k, what]) =>
      `<dt>${esc(k)}</dt><dd>${esc(what)}</dd>`).join("")}</dl>`;
  main.appendChild(panel);
}

// --- keyboard ----------------------------------------------------------------

document.addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const tag = (event.target.tagName || "").toLowerCase();
  if (editing || tag === "input" || tag === "textarea" || tag === "select") return;
  if (event.target.isContentEditable) return;

  // Undo must still work once the queue is finished, so it is handled before
  // the "nothing left" guard below.
  const key = event.key.toLowerCase();
  if (key === "z") { event.preventDefault(); return undo(); }
  if (key === "?") { event.preventDefault(); return showHelp(); }

  if (position >= queue.length) return;

  if (key === "e") { event.preventDefault(); return startEdit(); }
  if (event.key === "ArrowRight") { event.preventDefault(); return skip(); }
  if (event.key === "ArrowLeft") { event.preventDefault(); return back(); }
  if (KEYS[key]) { event.preventDefault(); decide(KEYS[key]); }
});

load();
