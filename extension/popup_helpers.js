/* Pure helpers shared by popup.js and the Node smoke tests. */
(function (root, factory) {
  "use strict";
  var helpers = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = helpers;
  }
  if (root) {
    root.FNDPopupHelpers = helpers;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var MAX_PAGE_CHARS = 20000;
  var MAX_EVIDENCE_ITEMS = 5;
  var MAX_REASON_CHARS = 2000;
  var DEFAULT_CONFIDENCE_NOTE =
    "Model scores are uncalibrated and are not probabilities that the claim is true.";

  function safeHttpUrl(value) {
    if (typeof value !== "string") return null;
    var raw = value.trim();
    if (!raw) return null;
    try {
      var url = new URL(raw);
      if (url.protocol !== "http:" && url.protocol !== "https:") return null;
      return url.href;
    } catch (error) {
      return null;
    }
  }

  function normalizeApiUrl(value) {
    var raw = String(value == null ? "" : value).trim();
    if (!raw) return null;
    try {
      var url = new URL(raw);
      if (url.protocol !== "http:" && url.protocol !== "https:") return null;
      url.hash = "";
      url.search = "";
      var normalized = url.toString().replace(/\/+$/, "");
      return normalized;
    } catch (error) {
      return null;
    }
  }

  // Chrome match patterns omit the port: scheme://hostname/*
  function permissionPattern(value) {
    var normalized = normalizeApiUrl(value);
    if (!normalized) return null;
    var url = new URL(normalized);
    return url.protocol + "//" + url.hostname + "/*";
  }

  function clampText(value, limit) {
    var text = String(value == null ? "" : value);
    var max = typeof limit === "number" && limit > 0 ? limit : 0;
    if (max && text.length > max) return text.slice(0, max);
    return text;
  }

  function evidenceItems(payload) {
    if (!payload || !Array.isArray(payload.evidence)) return [];
    return payload.evidence
      .filter(function (item) {
        return item && typeof item === "object";
      })
      .slice(0, MAX_EVIDENCE_ITEMS);
  }

  return {
    MAX_PAGE_CHARS: MAX_PAGE_CHARS,
    MAX_EVIDENCE_ITEMS: MAX_EVIDENCE_ITEMS,
    MAX_REASON_CHARS: MAX_REASON_CHARS,
    DEFAULT_CONFIDENCE_NOTE: DEFAULT_CONFIDENCE_NOTE,
    safeHttpUrl: safeHttpUrl,
    normalizeApiUrl: normalizeApiUrl,
    permissionPattern: permissionPattern,
    clampText: clampText,
    evidenceItems: evidenceItems,
  };
});
