const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

test("structured report shows citations and audit with escaped content", () => {
  const element = { addEventListener() {}, classList: { add() {}, remove() {}, toggle() {} } };
  const context = {
    document: { querySelectorAll: () => [], querySelector: () => element },
    fetch: async () => ({ ok: true, json: async () => ({}) }),
    setInterval() {}, URL, FormData, console,
  };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(require("node:path").join(__dirname, "app.js"), "utf8"), context);
  const html = context.renderNote({ report: {
    analyst: { summary: "Summary <script>", severity: "high", key_findings: ["murmur"] },
    cardiologist: { assessment: "Assessment", recommendations: ["Review"], citations: [
      { source: "ESC", excerpt: "Evidence", score: 0.8 },
    ] },
    audit: { verdict: "needs_review", is_grounded: false, issues: ["Check evidence"] },
    disclaimer: "Clinical review required",
  } }, true);
  for (const value of ["Summary &lt;script&gt;", "ESC", "Evidence", "needs_review", "Check evidence"]) {
    assert.ok(html.includes(value), value);
  }
  assert.ok(!html.includes("<script>"));
});
