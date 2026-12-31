# Browser extension (Manifest V3)

Send the readable visible text of the current tab to your running Fake News
Detection System API.

## Load it locally

1. Start the API, for example `python app.py` on `http://127.0.0.1:5000`.
2. Open `chrome://extensions` (or `edge://extensions`).
3. Turn on **Developer mode**.
4. Click **Load unpacked** and select this `extension/` folder.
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

Chrome and Edge (Chromium Manifest V3) are supported. Firefox and Safari are
**not supported**: they use different extension packaging, signing and
permission flows, and no Firefox/Safari build is shipped. A Firefox build would
need its own manifest/gecko settings and review; track that as a separate
enhancement.

## Checks

Run the extension smoke checks from the repo root:

```bash
python scripts/check_extension.py
node --test extension/popup_helpers.test.js
```

`scripts/check_extension.py` validates the manifest, icon dimensions, store
metadata, popup HTML/JS safety properties and privacy copy. The Node test covers
URL/scheme validation and text caps in `popup_helpers.js`.
