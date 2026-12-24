# Live scanning

A *live scan* fetches real images from the public internet at scan time and runs
them through the same MPI matcher as the offline corpus. Nothing is simulated:
each connector calls a real API or fetches a real URL.

Choose **Live scan** on the New scan page. The results page and evidence PDF label
every match **LIVE** (downloaded from the internet) or **SIMULATED** (offline corpus).

## Connectors

| Source | Needs | What it does |
|---|---|---|
| Wikimedia Commons | nothing | keyword search of the Commons file namespace |
| Flickr | `FLICKR_API_KEY` | `flickr.photos.search` (safe search on) |
| Unsplash | `UNSPLASH_ACCESS_KEY` | photo search |
| Supplied pages | nothing | images (`<img>`, `og:image`) found on page URLs you give, or the image URL itself |
| Google reverse image (SerpApi) | `SERPAPI_KEY` + a public URL of your image | reverse search; your vault copy is **not** uploaded |
| TinEye | `TINEYE_API_KEY` + per-scan consent | reverse search; **uploads the image to TinEye** |

Set keys as environment variables before starting the app (never in the repo):

```bash
export FLICKR_API_KEY=...      # optional
export UNSPLASH_ACCESS_KEY=... # optional
export SERPAPI_KEY=...         # optional
export TINEYE_API_KEY=...      # optional
export SDW_LIVE_USER_AGENT="MyScanner/1.0 (you@example.org)"   # recommended; Wikimedia asks clients to identify themselves
python manage.py run
```

Keys are read from the environment only. They are not stored in the database,
manifests, audit log or evidence PDF. A connector without its key is shown as
disabled.

## How it runs

1. Web side: connectors return candidate image URLs; images are downloaded
   (max 8 MB each, validated with Pillow, de-duplicated by SHA-256, default cap 60,
   hard cap 200) into `instance/live/` (git-ignored).
2. A manifest in the corpus format is written and the MPI job is launched on it.
3. Ranks match candidates with the multi-stage matcher (see MATCHING.md).
4. Matches, deepfake scores, EXIF and the evidence package work as for corpus scans.

A connector that fails (rate limit, bad key, network) is reported on the results page
under "Unavailable sources" and never hidden. If no image can be retrieved the scan
fails with the reasons.

## Safety

- Only public sources. No dark web or Tor, no login walls, no private-profile scraping,
  and no platform that forbids scraping (Instagram, Facebook, X) is crawled.
- Fetching user-supplied URLs is an SSRF risk, so every request and redirect hop is
  limited to http(s), refuses private, loopback, link-local and reserved addresses and
  embedded credentials, and has size and time caps. Behind an egress proxy the proxy
  resolves names, so only literal-IP checks apply there; DNS-rebinding between the check
  and the fetch is not fully excluded. Run the app on a trusted network.
- Reverse-search uploads are opt-in per scan (TinEye) or avoided entirely (SerpApi).
- Downloaded third-party images stay local. Respect the licence/terms of what you fetch.

## What is verified

| Check | How |
|---|---|
| Wikimedia connector, download, manifest, MPI, DB, UI | real network, `SDW_LIVE_NETWORK_TESTS=1 pytest tests/test_live.py` |
| Same pipeline without network | tests replace only the download step with local bytes |
| Flickr, Unsplash, SerpApi, TinEye, pages | **response parsing tested against mocked replies only**; not run against the real services (no keys here) |
| SSRF guards, path traversal, validation | unit tests |

## Limits

- A live search needs a query: keywords, page URLs or a reverse-search service. The tool
  cannot enumerate "the whole internet". Reverse-image services are the only route
  that searches by image content.
- Results depend on those services' indexes and rate limits (Wikimedia's search
  sometimes answers "too busy"; the connector retries and then reports the error).
- Bing Visual Search was retired by Microsoft in 2025 and is not offered.
