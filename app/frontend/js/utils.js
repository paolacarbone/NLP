// Small helpers shared by both pages. No framework, no build step.

// Escape anything that came from the spreadsheet before putting it in the page.
// Paper text is full of <, > and & (e.g. "M<sub>w</sub>"), so this matters.
export function esc(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function qs(name) {
  return new URLSearchParams(window.location.search).get(name) || "";
}

// Wait until typing stops before saving, so one edit is one request.
export function debounce(fn, ms = 600) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

// Debounce PER THING, not globally.
//
// A single shared timer loses data here: typing in one row and then quickly
// typing in another cancels the first row's pending save, and that edit is gone
// with no error and no sign anything happened. Keying the timer by row and
// field means each cell settles on its own.
export function debounceEach(fn, ms = 600) {
  const timers = new Map();
  return (key, ...args) => {
    clearTimeout(timers.get(key));
    timers.set(key, setTimeout(() => {
      timers.delete(key);
      fn(...args);
    }, ms));
  };
}

export function truncate(text, max = 90) {
  const s = String(text ?? "");
  return s.length > max ? s.slice(0, max - 1) + "…" : s;
}

// The reviewer's name. No login, so it is declared once and remembered locally.
//
// localStorage throws rather than returning null in a few real situations —
// Safari private browsing, a sandboxed iframe, an embedded browser with storage
// disabled. An uncaught throw here happens during page setup and kills the whole
// script, so the page loads blank. Falling back to memory keeps the session
// working; the name is just not remembered next time.
const EDITOR_KEY = "polymer_review_editor";
let editorFallback = "";

export function getEditor() {
  try {
    return localStorage.getItem(EDITOR_KEY) || editorFallback;
  } catch {
    return editorFallback;
  }
}

export function setEditor(name) {
  editorFallback = name || "";
  try {
    localStorage.setItem(EDITOR_KEY, editorFallback);
  } catch {
    /* storage unavailable; the in-memory value still applies for this session */
  }
}

// Brief message in the corner: confirmation, or an error that needs noticing.
export function toast(message, kind = "ok") {
  let host = document.getElementById("toasts");
  if (!host) {
    host = document.createElement("div");
    host.id = "toasts";
    document.body.appendChild(host);
  }
  const el = document.createElement("div");
  el.className = `toast toast-${kind}`;
  el.textContent = message;
  host.appendChild(el);
  setTimeout(() => el.classList.add("fade"), kind === "error" ? 5000 : 2000);
  setTimeout(() => el.remove(), kind === "error" ? 5600 : 2600);
}

// Flash a row green when its edit saved, red when it did not.
export function flashRow(row, kind = "ok") {
  if (!row) return;
  const cls = kind === "ok" ? "saved" : "save-failed";
  row.classList.remove("saved", "save-failed");
  void row.offsetWidth; // restart the CSS animation
  row.classList.add(cls);
  setTimeout(() => row.classList.remove(cls), 1500);
}

export function sortBy(rows, key, direction) {
  const factor = direction === "desc" ? -1 : 1;
  return [...rows].sort((a, b) => {
    const x = a[key], y = b[key];
    const bothNumeric = typeof x === "number" && typeof y === "number";
    if (bothNumeric) return (x - y) * factor;
    return String(x ?? "").localeCompare(String(y ?? ""), undefined, { numeric: true }) * factor;
  });
}
