// Every call to the backend goes through here.
// One place to change if the API moves, and one place that handles errors.

import { getEditor } from "./utils.js";

const BASE = "";

// DOIs and sample ids contain "/", ":" and spaces. encodeURI escapes the spaces
// but leaves "/" and ":" alone, which is what the :path routes expect.
// (encodeURIComponent would turn "/" into %2F and break the route.)
//
// encodeURI also leaves "#" and "?" alone, and those are not path characters:
// a "#" truncates the URL at the fragment and a "?" starts the query string, so
// an id containing either would silently address the wrong record — or a
// missing one. Neither appears in a DOI, but sample ids are built from material
// names taken out of papers, and those can contain anything.
function safePath(id) {
  return encodeURI(String(id)).replace(/#/g, "%23").replace(/\?/g, "%3F");
}

async function request(path, options = {}) {
  const response = await fetch(BASE + path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* response was not JSON */ }
    throw new Error(detail);
  }
  return response.json();
}

export const api = {
  health: () => request("/api/health"),

  listPapers: () => request("/api/papers"),

  getPaper: (doi) => request(`/api/papers/${safePath(doi)}`),

  patchPaper: (doi, changes) =>
    request(`/api/papers/${safePath(doi)}`, {
      method: "PATCH",
      body: JSON.stringify({ ...changes, editor: getEditor() }),
    }),

  patchRecord: (recordId, changes) =>
    request(`/api/records/${safePath(recordId)}`, {
      method: "PATCH",
      body: JSON.stringify({ ...changes, editor: getEditor() }),
    }),

  patchSample: (sampleUid, changes) =>
    request(`/api/samples/${safePath(sampleUid)}`, {
      method: "PATCH",
      body: JSON.stringify({ ...changes, editor: getEditor() }),
    }),

  recordHistory: (recordId) => request(`/api/records/${safePath(recordId)}/history`),

  // The review queue: only the records that still need a person.
  reviewQueue: (doi) => request(`/api/review/${safePath(doi)}`),

  reviewOverview: () => request("/api/review"),

  listTables: (doi) => request(`/api/papers/${safePath(doi)}/tables`),

  tableImageUrl: (doi, index) => `/api/papers/${safePath(doi)}/tables/${index}/image`,

  clearCache: () => request("/api/cache/clear", { method: "POST" }),

  exportUrl: (format, verifiedOnly = false) =>
    `/api/export.${format}${verifiedOnly ? "?verified_only=true" : ""}`,
};

// The verdicts a reviewer can pick. Kept identical to the Verdict type in
// backend/models.py — if one changes, change both.
export const VERDICTS = [
  "",
  "Correct",
  "Wrong value",
  "Wrong sample",
  "Wrong condition",
  "Wrong unit/method",
  "Not a real fact",
  "Duplicate",
  "Unsure",
];
