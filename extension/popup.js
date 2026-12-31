/* Send the current page text to a configured /api/predict endpoint. */
(function () {
  "use strict";

  var helpers = window.FNDPopupHelpers;
  var urlInput = document.getElementById("api-url");
  var keyInput = document.getElementById("api-key");
  var button = document.getElementById("check");
  var clearKeyButton = document.getElementById("clear-key");
  var statusEl = document.getElementById("status");
  var resultEl = document.getElementById("result");
  var privacyNote = document.getElementById("privacy-note");

  function saveSettings() {
    if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
      chrome.storage.local.set({
        apiUrl: urlInput.value.trim(),
        apiKey: keyInput.value.trim(),
      });
    }
  }

  function loadSettings() {
    if (typeof chrome === "undefined" || !chrome.storage || !chrome.storage.local) return;
    chrome.storage.local.get(["apiUrl", "apiKey"], function (data) {
      if (data.apiUrl) urlInput.value = data.apiUrl;
      if (data.apiKey) keyInput.value = data.apiKey;
    });
  }

  function clearResult() {
    while (resultEl.firstChild) {
      resultEl.removeChild(resultEl.firstChild);
    }
  }

  function node(tag, className, text) {
    var element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = String(text);
    return element;
  }

  function meta(text) {
    return node("div", "meta", helpers.clampText(text, helpers.MAX_REASON_CHARS));
  }

  function labelClass(label) {
    if (label === "Fake") return "fake";
    if (label === "Satire") return "satire";
    if (label === "Real") return "real";
    return "unknown";
  }

  function render(payload) {
    clearResult();
    if (!payload || typeof payload !== "object") {
      resultEl.appendChild(meta("The server returned an unexpected response."));
      return;
    }
    var label = helpers.clampText(payload.label || "Unknown", 40);
    var confidence =
      typeof payload.confidence === "number" && isFinite(payload.confidence)
        ? String(payload.confidence)
        : "n/a";
    resultEl.appendChild(
      node("div", "label " + labelClass(label), label + " (" + confidence + "%)")
    );
    if (payload.method) {
      resultEl.appendChild(meta("Method: " + helpers.clampText(payload.method, 120)));
    }
    if (payload.content_type) {
      resultEl.appendChild(
        meta("Content type: " + helpers.clampText(payload.content_type, 80))
      );
    }
    if (payload.ai_generated && typeof payload.ai_generated === "object") {
      resultEl.appendChild(
        meta(
          "AI text: " +
            helpers.clampText(payload.ai_generated.label, 60) +
            " (" +
            helpers.clampText(payload.ai_generated.ai_probability, 20) +
            "%)"
        )
      );
    }
    if (payload.reason) {
      resultEl.appendChild(meta("Reason: " + payload.reason));
    }
    resultEl.appendChild(
      meta(
        "Note: " +
          (payload.confidence_note || helpers.DEFAULT_CONFIDENCE_NOTE)
      )
    );

    var evidence = helpers.evidenceItems(payload);
    if (evidence.length) {
      var box = meta("Evidence:");
      evidence.forEach(function (item) {
        var row = node("div", "meta");
        var safeUrl = helpers.safeHttpUrl(item.url);
        var source = helpers.clampText(item.source || "source", 120);
        if (safeUrl) {
          var link = node("a", "", source);
          link.href = safeUrl;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          row.appendChild(link);
        } else {
          row.appendChild(node("span", "", source + " (link omitted)"));
        }
        if (item.stance) {
          row.appendChild(node("span", "", " (" + helpers.clampText(item.stance, 40) + ")"));
        }
        box.appendChild(row);
      });
      resultEl.appendChild(box);
    }
    if (payload.audit && payload.audit.id) {
      resultEl.appendChild(
        meta("Audit ID: " + helpers.clampText(payload.audit.id, 80))
      );
    }
  }

  function requestHostPermission(apiUrl, callback) {
    var pattern = helpers.permissionPattern(apiUrl);
    if (!pattern) {
      callback(false);
      return;
    }
    if (
      typeof chrome === "undefined" ||
      !chrome.permissions ||
      !chrome.permissions.request
    ) {
      callback(true);
      return;
    }
    try {
      chrome.permissions.request({ origins: [pattern] }, function (granted) {
        if (chrome.runtime && chrome.runtime.lastError) {
          callback(false);
          return;
        }
        callback(Boolean(granted));
      });
    } catch (error) {
      callback(false);
    }
  }

  function runCheck(apiUrl) {
    statusEl.textContent = "Reading page...";
    clearResult();

    chrome.tabs.query({ active: true, currentWindow: true }, function (tabs) {
      var tab = tabs && tabs[0];
      if (!tab || !tab.id) {
        button.disabled = false;
        statusEl.textContent = "No active tab found.";
        return;
      }
      chrome.scripting.executeScript(
        { target: { tabId: tab.id }, func: function () { return document.body.innerText; } },
        function (results) {
          var text = results && results[0] ? String(results[0].result || "").trim() : "";
          if (text.length < 40) {
            button.disabled = false;
            statusEl.textContent = "This page has too little readable text.";
            return;
          }
          var truncated = text.length > helpers.MAX_PAGE_CHARS;
          text = helpers.clampText(text, helpers.MAX_PAGE_CHARS);
          statusEl.textContent = "Checking...";
          var headers = { "Content-Type": "application/json" };
          if (keyInput.value.trim()) headers["X-API-Key"] = keyInput.value.trim();
          fetch(apiUrl + "/api/predict", {
            method: "POST",
            headers: headers,
            body: JSON.stringify({ text: text }),
          })
            .then(function (response) {
              return response.json().then(function (data) {
                if (!response.ok) throw new Error(data.error || ("HTTP " + response.status));
                return data;
              });
            })
            .then(function (payload) {
              statusEl.textContent = truncated
                ? "Done. Page text was capped at 20,000 characters."
                : "Done.";
              render(payload);
            })
            .catch(function (error) {
              statusEl.textContent = "Check failed: " + error.message;
            })
            .then(function () {
              button.disabled = false;
            });
        }
      );
    });
  }

  button.addEventListener("click", function () {
    var apiUrl = helpers.normalizeApiUrl(urlInput.value);
    if (!apiUrl) {
      statusEl.textContent = "Enter a valid http(s) API URL first.";
      return;
    }
    saveSettings();
    button.disabled = true;
    statusEl.textContent = "Requesting API host permission...";
    requestHostPermission(apiUrl, function (allowed) {
      if (!allowed) {
        button.disabled = false;
        statusEl.textContent =
          "API host permission was denied. Allow the API URL host to run checks.";
        return;
      }
      runCheck(apiUrl);
    });
  });

  if (clearKeyButton) {
    clearKeyButton.addEventListener("click", function () {
      keyInput.value = "";
      if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
        chrome.storage.local.remove("apiKey");
      }
      statusEl.textContent = "Saved API key cleared from this browser.";
    });
  }

  if (privacyNote) {
    privacyNote.textContent =
      "Visible page text is sent only to the API URL above. The API key is stored in plaintext in this browser's extension storage and can be cleared below.";
  }

  loadSettings();
})();
