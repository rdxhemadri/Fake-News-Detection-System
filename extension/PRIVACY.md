# Privacy note for the browser extension

The Fake News Detection System Chrome/Edge extension sends text only to the API
URL you configure in the popup.

- **What is sent:** the visible text (`document.body.innerText`) of the active
  tab, capped at 20,000 characters, to `POST <your API URL>/api/predict`. Page
  HTML, cookies, tabs, history and the URL are not sent by the extension.
- **Where it goes:** the extension calls only the API origin you enter and
  approve. It has no analytics, telemetry, ads or third-party endpoints.
- **API key storage:** if you enter an API key (`X-API-Key`), it is stored in
  plaintext in `chrome.storage.local` so the popup can reuse it. Use the
  **Clear saved API key** button to remove it, or clear extension data in the
  browser. Anyone with access to your browser profile can read local extension
  storage; do not use a shared profile for a privileged key.
- **Permissions:** `activeTab` and `scripting` read the visible text of the tab
  only after you click **Check this page**. `storage` keeps the API URL and
  optional key. Localhost API hosts are allowed by default; any other HTTP(S)
  API host is requested at click time via `optional_host_permissions` and only
  the host you enter is requested.
- **Server-side data:** your configured server may keep audit bundles,
  evidence snapshots and logs according to its own configuration and retention
  policy. The extension does not control or delete server-side data.

Supported browser: Chrome and Edge (Manifest V3, Chromium). Firefox and Safari
are not currently supported; they use different extension packaging and
permission/signing flows and no Firefox build is shipped yet.
