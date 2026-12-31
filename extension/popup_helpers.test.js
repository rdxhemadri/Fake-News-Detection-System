"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const helpers = require("./popup_helpers.js");

test("safeHttpUrl accepts only http and https URLs", () => {
  assert.equal(helpers.safeHttpUrl("https://example.org/a"), "https://example.org/a");
  assert.equal(helpers.safeHttpUrl(" http://example.org/b "), "http://example.org/b");
  assert.equal(helpers.safeHttpUrl("javascript:alert(1)"), null);
  assert.equal(helpers.safeHttpUrl("data:text/html,<b>x</b>"), null);
  assert.equal(helpers.safeHttpUrl("file:///etc/passwd"), null);
  assert.equal(helpers.safeHttpUrl(""), null);
  assert.equal(helpers.safeHttpUrl(null), null);
});

test("normalizeApiUrl validates and strips hash/query/trailing slash", () => {
  assert.equal(
    helpers.normalizeApiUrl("https://api.example.org/base/?x=1#frag"),
    "https://api.example.org/base"
  );
  assert.equal(helpers.normalizeApiUrl("http://127.0.0.1:5000/"), "http://127.0.0.1:5000");
  assert.equal(helpers.normalizeApiUrl("javascript:alert(1)"), null);
  assert.equal(helpers.normalizeApiUrl("not a url"), null);
  assert.equal(helpers.normalizeApiUrl(""), null);
});

test("permissionPattern omits the port and rejects non-http schemes", () => {
  assert.equal(helpers.permissionPattern("http://127.0.0.1:5000"), "http://127.0.0.1/*");
  assert.equal(helpers.permissionPattern("https://api.example.org/v1"), "https://api.example.org/*");
  assert.equal(helpers.permissionPattern("file:///tmp/x"), null);
});

test("clampText and evidenceItems cap result size", () => {
  assert.equal(helpers.clampText("abcdef", 4), "abcd");
  assert.equal(helpers.clampText("abc", 10), "abc");
  assert.equal(helpers.clampText(null, 10), "");
  const evidence = [];
  for (let i = 0; i < 12; i += 1) evidence.push({ source: "s" + i, url: "https://e/" + i });
  const capped = helpers.evidenceItems({ evidence });
  assert.equal(capped.length, helpers.MAX_EVIDENCE_ITEMS);
  assert.deepEqual(helpers.evidenceItems({ evidence: [null, "x", { source: "ok" }] }), [{ source: "ok" }]);
  assert.deepEqual(helpers.evidenceItems(null), []);
});
