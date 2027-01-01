# Reverse-image lookup (optional, self-hosted)

The media report computes a 64-bit difference hash (`phash`, dHash64) for
images. Reverse-image lookup is an opt-in adapter that sends **only that hash**
to an HTTP index you configure. There is no bundled index, no default network
call, and the image itself is never uploaded by this adapter.

## Enable it

```bash
export FND_MEDIA_REVERSE_LOOKUP_ENDPOINT=http://127.0.0.1:8030/lookup
export FND_MEDIA_REVERSE_LOOKUP_API_KEY=optional-bearer-token
export FND_MEDIA_REVERSE_LOOKUP_TIMEOUT=3
```

Or put the same settings in `.env` (see `.env.example`). Behavior:

- Images only: `phash` is not computed for video or audio.
- Skipped when `FND_OFFLINE=true`, when no endpoint is configured, or when the
  image cannot be hashed.
- Failures are non-fatal: analysis continues and the report records
  `available: false` with a reason (`not configured`, `invalid endpoint`,
  `index unavailable`, `invalid index response`, `index response too large`).
- Results appear in the JSON `reverse_lookup` field, in the media page, in the
  CLI text output and in the audit record provenance.

## Contract

`POST` JSON to the configured endpoint:

```json
{
  "phash": "0123456789abcdef",
  "algorithm": "dhash64",
  "min_score": 0.9
}
```

Headers: `Accept: application/json`, plus `Authorization: Bearer <key>` when
`FND_MEDIA_REVERSE_LOOKUP_API_KEY` is set.

Expected response:

```json
{
  "matches": [
    {
      "source": "Example archive",
      "url": "https://example.org/original.jpg",
      "score": 0.97,
      "title": "Original photo"
    }
  ]
}
```

- `score` is a similarity in `[0, 1]` (higher is closer). The default
  `min_score` is `0.9`; scores below it are dropped. For a 64-bit dHash, `0.9`
  corresponds to a Hamming distance of at most 6 bits out of 64.
- `source` defaults to the URL host and `title` is optional.
- Only `http`/`https` URLs without embedded credentials are kept; duplicates
  are collapsed to the highest-scoring entry; results are sorted by score
  descending and limited to 10. Response bodies over 1,000,000 bytes are
  rejected.
- The default `phash` is 16 lowercase hex characters (`dhash64`). A 64-character
  hex hash is sent as `pdq256` if a caller supplies one; the bundled app itself
  computes dHash64 only. The implementation is in `fnd/reverse_image.py`
  (`lookup(phash, endpoint, ..., client=None)`), with an injectable HTTP client
  for offline tests.

## Self-hosting a small index

For a small archive, a SQLite table of hashes is enough. The example below uses
the `imagehash` package (`pip install imagehash`) to build dHash64 values that
match the app's `phash`, and Flask to serve the contract. These are examples,
not bundled dependencies.

Build the index from images you are allowed to index:

```python
# build_index.py
import sqlite3

import imagehash
from PIL import Image

db = sqlite3.connect("images.db")
db.execute(
    "CREATE TABLE IF NOT EXISTS images "
    "(phash TEXT, source TEXT, url TEXT, title TEXT)"
)
for path, source, url, title in [
    ("archive/photo-001.jpg", "Example archive", "https://example.org/photo-001", "Photo 1"),
]:
    with Image.open(path) as image:
        phash = str(imagehash.dhash(image, hash_size=8))
    db.execute("INSERT INTO images VALUES (?, ?, ?, ?)", (phash, source, url, title))
db.commit()
```

Serve the lookup:

```python
# lookup_server.py
import sqlite3

from flask import Flask, jsonify, request

app = Flask(__name__)


@app.post("/lookup")
def lookup():
    body = request.get_json(silent=True) or {}
    query = str(body.get("phash", "")).strip().lower()
    if len(query) != 16:
        return jsonify({"matches": []}), 400
    try:
        query_bits = int(query, 16)
    except ValueError:
        return jsonify({"matches": []}), 400

    try:
        threshold = min(1.0, max(0.0, float(body.get("min_score", 0.9))))
    except (TypeError, ValueError):
        threshold = 0.9

    matches = []
    with sqlite3.connect("images.db") as db:
        for phash, source, url, title in db.execute(
            "SELECT phash, source, url, title FROM images"
        ):
            if len(phash) != 16:
                continue
            try:
                similarity = 1.0 - ((int(phash, 16) ^ query_bits).bit_count() / 64.0)
            except ValueError:
                continue
            if similarity >= threshold:
                matches.append(
                    {"source": source, "url": url, "title": title, "score": round(similarity, 4)}
                )
    matches.sort(key=lambda item: item["score"], reverse=True)
    return jsonify({"matches": matches[:10]})
```

Run it behind a reverse proxy with TLS if it is remote, require the bearer
token (check the `Authorization` header), and add rate limiting. The full scan
above is for a small archive (thousands of images). For larger or
privacy-sensitive indexes, partition hashes by bit prefixes to find candidates
within the allowed Hamming distance, or use a dedicated service such as a PDQ
implementation and send hashes accordingly. Keep index provenance and
per-image usage rights with every row.

## What a match proves

- A match means the same or a very similar image appears elsewhere (or was
  already in your index). It can help spot recycled old photos, misattributed
  images, out-of-context reposts and earlier publication.
- It does **not** prove the image is AI-generated, that it was manipulated, or
  that the attached claim is true or false. Pair it with hashes, metadata, C2PA
  status, reverse-search context and human review.
- A miss does not prove originality: the image may be absent from the index,
  cropped, mirrored, overlaid, recompressed, or too recent.

## Privacy and limits

- Only the perceptual hash leaves the app, but a hash is still a fingerprint
  that may identify a confidential image. Do not send hashes of sensitive media
  to third parties without approval; a self-hosted index keeps queries local.
- dHash64 is computed on an 8×8 grayscale thumbnail. Crops, rotations, flips,
  text overlays, borders, animations and color edits can push similarity below
  `0.9`; near-duplicates often need a lower threshold and a more robust hash
  (PDQ) or embedding search.
- Index coverage, recency and bias decide what can be found. Log and review
  lookup failures instead of treating "no match" as verification.
