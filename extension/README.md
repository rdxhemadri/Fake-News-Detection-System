# Browser extension (Manifest V3, Chrome / Edge / Firefox)

Send the readable visible text of the current tab to your running Fake News
Detection System API.

## Load it locally

1. Start the API, for example `python app.py` on `http://127.0.0.1:5000`.
2. Open `chrome://extensions` (or `edge://extensions`).
3. Turn on **Developer mode**.
4. Click **Load unpacked** and select this `extension/` folder (Chromium), or
   load the built Firefox manifest described below.
5. Open the extension popup. Set the API URL. The default local hosts
   (`127.0.0.1`, `localhost`) work without a prompt; for any other HTTP(S) API
   host, approve the host permission prompt when you click **Check this page**.
   Add the API key only if you set `FND_API_KEYS` on your own server.
6. Open a news article and click **Check this page**.

The extension calls `POST /api/predict` with `{"text": "..."}`. It does not send
cookies, page HTML, the URL or browser history, only visible text capped at
20,000 characters. It cannot run on browser internal pages such as `chrome://`.

## Security and privacy

- **Minimal permissions:** `activeTab` + `scripting` read the active tab only
  after a click. `host_permissions` is limited to local API hosts. Remote API
  origins are requested one host at a time via `optional_host_permissions`
  when you click **Check this page**; there is no `<all_urls>` grant.
- **Evidence links:** only `http:` and `https:` URLs are rendered; `javascript:`,
  `data:` and other schemes are dropped. The popup builds DOM nodes with
  `textContent`/`href` and does not use `innerHTML`. Reason text and the number
  of evidence rows are capped.
- **API key storage:** an optional API key is stored **in plaintext** in
  `chrome.storage.local` so the popup can reuse it. Use **Clear saved API key**
  to remove it. Do not use a shared browser profile for a privileged key.
- **Uncalibrated scores:** the popup displays the API's uncalibrated-score note;
  scores are not probabilities that a claim is true.
- **No telemetry:** no analytics, ads or third-party requests. See
  [`PRIVACY.md`](PRIVACY.md) for the full privacy note.
- **Store metadata:** [`store/listing.json`](store/listing.json) has the short
  description, permission rationale, privacy link and screenshot reference;
  `store/screenshot-1.png` is the store screenshot and `icons/` has 16/32/48/128
  pixel icons.

## Browser support policy

| Browser | Status | How to install |
| --- | --- | --- |
| Chrome / Edge (Chromium MV3) | Supported | Load `extension/` unpacked, or build and submit the Chromium zip |
| Firefox 140+ (MV3) | Supported build | Build the Firefox package and load it temporarily, or submit the zip to AMO |
| Safari | Not supported | Needs a separate Xcode/Safari Web Extension conversion and Apple Developer account |

Firefox uses the same popup code through its `chrome.*` callback compatibility
layer. Firefox-specific manifest keys live in `manifest.firefox.json` and are
merged into the packaged manifest; the unpacked `extension/manifest.json` stays
valid for Chromium.

### Build packages (no browser or signing key needed)

```bash
python scripts/build_extension.py            # writes dist/extension/*.zip and prints sha256
python scripts/build_extension.py --json     # machine-readable paths and hashes
```

The build is deterministic (fixed zip timestamps) and writes:

- `dist/extension/fake-news-detection-chromium-<version>.zip` — Chrome Web Store / Edge Add-ons upload
- `dist/extension/fake-news-detection-firefox-<version>.zip` — Firefox add-on upload; the merged manifest adds
  `browser_specific_settings.gecko` (add-on id, minimum version 140, data collection `none`)

The Release workflow runs the same build into `dist/` (checking that
`extension/manifest.json` matches the release tag), signs both zips with
Sigstore and attaches them to the GitHub Release, so non-developers can
download a package without running Python. Publishing to the stores still
needs the maintainer's Chrome Web Store, Edge Add-ons and AMO accounts.

### Firefox install and AMO submission checklist

1. Build the Firefox zip with `python scripts/build_extension.py`.
2. For a local test without signing: open `about:debugging#/runtime/this-firefox`,
   choose **Load Temporary Add-on**, and select the **`manifest.json` inside the
   built Firefox zip** (or unzip it to a folder first). The add-on is removed when
   Firefox restarts.
3. For a permanent install, submit the Firefox zip at
   <https://addons.mozilla.org/developers/>. Choose **On your own** (self-distribution)
   or **On this site** (listed); AMO signs the package and returns the `.xpi`.
   No Firefox signing key or account exists in this repository, so the owner must
   upload the package and complete the AMO review.
4. Paste the metadata from [`store/firefox-listing.json`](store/firefox-listing.json)
   (summary, description, categories, privacy policy URL and data collection `none`).
5. Confirm the AMO permission prompt lists only `activeTab`, `scripting` and
   `storage`, plus the two localhost hosts. Remote API hosts are requested at
   runtime through `optional_host_permissions`.
6. Record the AMO listing URL in the README after approval. Do not commit a
   listing URL before it exists.

Chrome Web Store and Edge Add-ons steps are the same as before: upload the
Chromium zip from the build script and use [`store/listing.json`](store/listing.json).

## Checks

Run the extension smoke checks from the repo root:

```bash
python scripts/check_extension.py
node --test extension/popup_helpers.test.js
```

`scripts/check_extension.py` validates both manifests (Chromium and the Firefox
fragment), icon dimensions, store metadata for Chrome/Edge and Firefox, popup
HTML/JS safety properties and privacy copy. `tests/test_extension.py` also runs
`scripts/build_extension.py` in a temporary directory and checks the packaged
manifests and deterministic output. The Node test covers URL/scheme validation
and text caps in `popup_helpers.js`.
