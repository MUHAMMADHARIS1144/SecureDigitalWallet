"""Live scanning: fetch real images from the internet, then match them with MPI.

Nothing here is simulated. Each connector calls a real public API (or fetches
a real URL); the downloaded images are written under ``instance/live`` with a
manifest in the same format the MPI workers already read, so the distributed
matcher is exactly the one used for the offline corpus.

Connectors
    wikimedia   Wikimedia Commons keyword search          (no key needed)
    flickr      Flickr photo search                       (FLICKR_API_KEY)
    unsplash    Unsplash photo search                     (UNSPLASH_ACCESS_KEY)
    pages       images found on page URLs you supply      (no key needed)
    serpapi     Google reverse-image search via SerpApi   (SERPAPI_KEY; needs a
                public URL of YOUR image - the vault copy is never uploaded)
    tineye      TinEye reverse-image search               (TINEYE_API_KEY; uploads
                the image to TinEye, so it needs explicit per-scan consent)

Safety
    * Server-side fetching of user-supplied URLs is an SSRF risk, so every
      request (and every redirect hop) is checked: http/https only, no
      private, loopback, link-local or reserved addresses, size and time caps.
    * Only public sources are queried. There is no dark-web, Tor, login-wall
      or private-profile access, and no scraping of platforms that forbid it.
    * API keys come from environment variables only and are never stored in
      the database, the manifest or the audit log.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import ipaddress
import json
import os
import re
import socket
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

import requests
from PIL import Image

from sdw.config import LIVE_DIR

# Wikimedia asks automated clients to identify themselves with contact details.
# Set SDW_LIVE_USER_AGENT to e.g. "MyTool/1.0 (you@example.org)". The default is
# deliberately generic: no personal or project details leave this machine.
USER_AGENT = os.environ.get("SDW_LIVE_USER_AGENT", "").strip() or \
    "image-copy-detector/1.0 (python-requests)"
MAX_BYTES = 8 * 1024 * 1024
TIMEOUT = 15
MAX_PIXELS = 40_000_000
DEFAULT_MAX_CANDIDATES = 60
HARD_MAX_CANDIDATES = 200
MAX_REDIRECTS = 3

Image.MAX_IMAGE_PIXELS = MAX_PIXELS

SOURCE_DEFS: dict[str, dict[str, Any]] = {
    "live_wikimedia": {"name": "Wikimedia Commons (live API)", "category": "surface_web",
                       "needs": None, "label": "Wikimedia Commons keyword search"},
    "live_flickr": {"name": "Flickr (live API)", "category": "social_media",
                    "needs": "FLICKR_API_KEY", "label": "Flickr photo search"},
    "live_unsplash": {"name": "Unsplash (live API)", "category": "surface_web",
                      "needs": "UNSPLASH_ACCESS_KEY", "label": "Unsplash photo search"},
    "live_pages": {"name": "Supplied web pages (live fetch)", "category": "surface_web",
                   "needs": None, "label": "Images on page URLs you provide"},
    "live_serpapi": {"name": "Google reverse image search via SerpApi", "category": "surface_web",
                     "needs": "SERPAPI_KEY", "label": "Reverse search from a public image URL"},
    "live_tineye": {"name": "TinEye reverse image search", "category": "surface_web",
                    "needs": "TINEYE_API_KEY", "label": "Reverse search (uploads the image)"},
}


class LiveError(Exception):
    """A live-scan configuration or fetch problem the user can act on."""


def source_status() -> list[dict[str, Any]]:
    """Every connector with whether its key is configured (never the key)."""
    out = []
    for sid, d in SOURCE_DEFS.items():
        ok = d["needs"] is None or bool(os.environ.get(d["needs"], "").strip())
        out.append({"source_id": sid, **d, "configured": ok})
    return out


# ------------------------------------------------------------------ safe HTTP
def _proxied() -> bool:
    return any(os.environ.get(k) for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"))


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _check_url(url: str) -> urllib.parse.ParseResult:
    u = urllib.parse.urlparse(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise LiveError(f"Only http(s) URLs are allowed: {url[:80]}")
    if u.username or u.password:
        raise LiveError("URLs with embedded credentials are not allowed.")
    if _is_ip(u.hostname):
        infos = [(None, None, None, None, (u.hostname.strip("[]"), 0))]
    else:
        try:
            infos = socket.getaddrinfo(
                u.hostname, u.port or (443 if u.scheme == "https" else 80),
                type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            # Behind an egress proxy the proxy resolves names, so local DNS can
            # fail for good hosts. Literal IPs are still checked (no DNS needed).
            if _proxied():
                return u
            raise LiveError(f"Cannot resolve {u.hostname}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified):
            raise LiveError(f"Refusing to fetch {u.hostname}: it resolves to a "
                            "non-public address.")
    return u


def safe_get(url: str, *, max_bytes: int = MAX_BYTES, accept: str = "*/*",
             params: dict | None = None, headers: dict | None = None,
             session: requests.Session | None = None) -> tuple[bytes, str, str]:
    """GET with SSRF checks on every hop. Returns (body, content_type, final_url)."""
    s = session or requests
    hdrs = {"User-Agent": USER_AGENT, "Accept": accept, **(headers or {})}
    cur = url
    retries = 0
    for _ in range(MAX_REDIRECTS + 3):
        _check_url(cur)
        r = s.get(cur, headers=hdrs, params=params if cur == url else None,
                  timeout=TIMEOUT, stream=True, allow_redirects=False)
        try:
            if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
                cur = urllib.parse.urljoin(cur, r.headers.get("Location", ""))
                continue
            if r.status_code == 429 and retries < 2:
                retries += 1
                time.sleep(float(r.headers.get("Retry-After", 2)) if
                           str(r.headers.get("Retry-After", "")).isdigit() else 2 * retries)
                continue
            if r.status_code != 200:
                raise LiveError(f"HTTP {r.status_code} from {urllib.parse.urlparse(cur).hostname}")
            body = bytearray()
            for chunk in r.iter_content(65536):
                body += chunk
                if len(body) > max_bytes:
                    raise LiveError("Response too large; skipped.")
            return bytes(body), r.headers.get("Content-Type", ""), cur
        finally:
            r.close()
    raise LiveError("Too many redirects.")


def _json(url: str, **kw) -> dict:
    body, _, _ = safe_get(url, accept="application/json", max_bytes=2_000_000, **kw)
    return json.loads(body.decode("utf-8", "replace"))


# ----------------------------------------------------------------- connectors
@dataclass
class Remote:
    image_url: str
    page_url: str
    title: str
    source_id: str


def _wiki_query(params: dict) -> dict:
    """MediaWiki API call; surfaces API-level errors and retries 'too busy'."""
    for attempt in range(4):
        data = _json("https://commons.wikimedia.org/w/api.php", params=params)
        err = data.get("error")
        if not err:
            return data
        if "busy" in str(err.get("code", "")) and attempt < 3:
            time.sleep(3 * (attempt + 1))
            continue
        raise LiveError(f"Wikimedia API error: {err.get('code')}")
    raise LiveError("Wikimedia API stayed busy.")


def wikimedia(keywords: list[str], limit: int) -> list[Remote]:
    out: list[Remote] = []
    for kw in keywords:
        data = _wiki_query({
            "action": "query", "format": "json", "generator": "search",
            "gsrnamespace": 6, "gsrsearch": kw, "gsrlimit": min(limit, 50),
            "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": 800})
        for page in (data.get("query", {}).get("pages", {}) or {}).values():
            ii = (page.get("imageinfo") or [{}])[0]
            if not str(ii.get("mime", "")).startswith("image/"):
                continue
            url = ii.get("thumburl") or ii.get("url")
            if url:
                out.append(Remote(url, ii.get("descriptionurl", ""), page.get("title", ""),
                                  "live_wikimedia"))
    return out


def flickr(keywords: list[str], limit: int) -> list[Remote]:
    key = os.environ["FLICKR_API_KEY"]
    out = []
    for kw in keywords:
        data = _json("https://www.flickr.com/services/rest/", params={
            "method": "flickr.photos.search", "api_key": key, "text": kw,
            "format": "json", "nojsoncallback": 1, "per_page": min(limit, 50),
            "safe_search": 1, "media": "photos", "content_types": 0, "sort": "relevance"})
        for p in data.get("photos", {}).get("photo", []):
            img = f"https://live.staticflickr.com/{p['server']}/{p['id']}_{p['secret']}_c.jpg"
            out.append(Remote(img, f"https://www.flickr.com/photos/{p['owner']}/{p['id']}",
                              p.get("title", ""), "live_flickr"))
    return out


def unsplash(keywords: list[str], limit: int) -> list[Remote]:
    key = os.environ["UNSPLASH_ACCESS_KEY"]
    out = []
    for kw in keywords:
        data = _json("https://api.unsplash.com/search/photos",
                     params={"query": kw, "per_page": min(limit, 30)},
                     headers={"Authorization": f"Client-ID {key}"})
        for p in data.get("results", []):
            out.append(Remote(p["urls"]["regular"], p["links"]["html"],
                              p.get("description") or p.get("alt_description") or "",
                              "live_unsplash"))
    return out


class _ImgParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img":
            for k in ("src", "data-src"):
                if a.get(k):
                    self.urls.append(a[k])
        elif tag == "meta" and a.get("property") in ("og:image", "twitter:image") and a.get("content"):
            self.urls.append(a["content"])
        elif tag == "meta" and a.get("name") in ("twitter:image",) and a.get("content"):
            self.urls.append(a["content"])


def pages(page_urls: list[str], limit: int) -> list[Remote]:
    out = []
    for pu in page_urls:
        body, ctype, final = safe_get(pu, accept="text/html,*/*", max_bytes=3_000_000)
        if ctype.lower().startswith("image/"):
            out.append(Remote(final, final, "", "live_pages"))
            continue
        parser = _ImgParser()
        parser.feed(body.decode("utf-8", "replace"))
        seen = set()
        for raw in parser.urls:
            if raw.startswith("data:"):
                continue
            absu = urllib.parse.urljoin(final, raw)
            if absu not in seen:
                seen.add(absu)
                out.append(Remote(absu, final, "", "live_pages"))
            if len(seen) >= limit:
                break
    return out


def serpapi(image_url: str, limit: int) -> list[Remote]:
    data = _json("https://serpapi.com/search.json", params={
        "engine": "google_reverse_image", "image_url": image_url,
        "api_key": os.environ["SERPAPI_KEY"]})
    out = []
    for r in (data.get("image_results") or [])[:limit]:
        link = r.get("link")
        thumb = r.get("thumbnail") or r.get("original")
        if link:
            out.append(Remote(r.get("original") or thumb or link, link,
                              r.get("title", ""), "live_serpapi"))
    return out


def tineye(image_bytes: bytes, limit: int) -> list[Remote]:
    r = requests.post("https://api.tineye.com/rest/search/",
                      params={"api_key": os.environ["TINEYE_API_KEY"], "limit": limit},
                      files={"image_upload": ("query.jpg", image_bytes)},
                      headers={"User-Agent": USER_AGENT}, timeout=60)
    if r.status_code != 200:
        raise LiveError(f"TinEye returned HTTP {r.status_code}")
    out = []
    for m in (r.json().get("results", {}).get("matches") or [])[:limit]:
        bl = (m.get("backlinks") or [{}])[0]
        out.append(Remote(m.get("image_url", ""), bl.get("backlink") or bl.get("url", ""),
                          m.get("domain", ""), "live_tineye"))
    return [x for x in out if x.image_url]


# ------------------------------------------------------------------- pipeline
@dataclass
class LiveRequest:
    sources: list[str]
    keywords: list[str] = field(default_factory=list)
    page_urls: list[str] = field(default_factory=list)
    public_image_url: str = ""
    tineye_consent: bool = False
    max_candidates: int = DEFAULT_MAX_CANDIDATES


def _split(text: str, n: int = 10) -> list[str]:
    return [t.strip() for t in re.split(r"[\n,]+", text or "") if t.strip()][:n]


def parse_request(form_sources: list[str], keywords: str, page_urls: str,
                  public_image_url: str, tineye_consent: bool,
                  max_candidates: int | None) -> LiveRequest:
    sources = [s for s in form_sources if s in SOURCE_DEFS]
    if not sources:
        raise LiveError("Choose at least one live source.")
    status = {s["source_id"]: s for s in source_status()}
    missing = [s for s in sources if not status[s]["configured"]]
    if missing:
        names = ", ".join(f"{s} (set {SOURCE_DEFS[s]['needs']})" for s in missing)
        raise LiveError(f"These sources are not configured: {names}. "
                        "Set the environment variable and restart the app.")
    req = LiveRequest(sources=sources, keywords=_split(keywords),
                      page_urls=_split(page_urls), public_image_url=public_image_url.strip(),
                      tineye_consent=tineye_consent,
                      max_candidates=max(1, min(int(max_candidates or DEFAULT_MAX_CANDIDATES),
                                                HARD_MAX_CANDIDATES)))
    kw_sources = {"live_wikimedia", "live_flickr", "live_unsplash"} & set(sources)
    if kw_sources and not req.keywords:
        raise LiveError("Keyword sources need at least one search keyword.")
    if "live_pages" in sources and not req.page_urls:
        raise LiveError("Supplied-pages source needs at least one page URL.")
    if "live_serpapi" in sources and not req.public_image_url:
        raise LiveError("SerpApi needs a public URL of your image (your vault copy is "
                        "never uploaded).")
    if "live_tineye" in sources and not req.tineye_consent:
        raise LiveError("TinEye uploads your image to a third party. Tick the consent box "
                        "to allow it for this scan.")
    return req


def collect(req: LiveRequest, query_image: bytes | None) -> tuple[list[Remote], list[dict]]:
    """Run every connector. A failing connector is reported, never hidden."""
    per = max(5, req.max_candidates)
    calls: dict[str, Callable[[], list[Remote]]] = {
        "live_wikimedia": lambda: wikimedia(req.keywords, per),
        "live_flickr": lambda: flickr(req.keywords, per),
        "live_unsplash": lambda: unsplash(req.keywords, per),
        "live_pages": lambda: pages(req.page_urls, per),
        "live_serpapi": lambda: serpapi(req.public_image_url, per),
        "live_tineye": lambda: tineye(query_image or b"", per),
    }
    found: list[Remote] = []
    report = []
    for sid in req.sources:
        try:
            got = calls[sid]()
            found += got
            report.append({"source_id": sid, "name": SOURCE_DEFS[sid]["name"],
                           "status": "OK", "found": len(got), "error": None})
        except Exception as exc:                       # noqa: BLE001
            report.append({"source_id": sid, "name": SOURCE_DEFS[sid]["name"],
                           "status": "FAILED", "found": 0,
                           "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    return found, report


def _download(r: Remote) -> tuple[Remote, bytes | None, str | None]:
    try:
        body, ctype, final = safe_get(r.image_url, accept="image/*")
        with Image.open(io.BytesIO(body)) as im:
            im.verify()
        with Image.open(io.BytesIO(body)) as im:
            fmt = (im.format or "JPEG").lower()
            if im.width * im.height > MAX_PIXELS:
                raise LiveError("Image too large.")
        r.image_url = final
        return r, body, fmt
    except Exception:                                   # noqa: BLE001
        return r, None, None


def build_manifest(scan_uid: str, remotes: list[Remote], report: list[dict],
                   max_candidates: int) -> dict[str, Any]:
    """Download, validate and de-duplicate candidates; write the MPI manifest."""
    from sdw.fingerprint import fingerprint_bytes

    uniq, seen_urls = [], set()
    for r in remotes:
        if r.image_url and r.image_url not in seen_urls:
            seen_urls.add(r.image_url)
            uniq.append(r)
    uniq = uniq[:max_candidates]

    data_dir = LIVE_DIR / "data" / scan_uid
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cands, skipped, n = [], 0, 0
    seen_sha: set[str] = set()
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for r, body, fmt in pool.map(_download, uniq):
            if body is None:
                skipped += 1
                continue
            fp = fingerprint_bytes(body)
            if fp.sha256 in seen_sha:
                continue
            seen_sha.add(fp.sha256)
            n += 1
            ext = {"jpeg": "jpg"}.get(fmt, fmt)
            rel = f"{scan_uid}/L{n:04d}.{ext}"
            (LIVE_DIR / "data" / rel).write_bytes(body)
            d = SOURCE_DEFS[r.source_id]
            cands.append({
                "candidate_id": f"LIVE-{n:04d}", "relpath": rel,
                "source_id": r.source_id, "source_name": d["name"],
                "source_category": d["category"],
                "source_url": r.page_url or r.image_url,
                "post_reference": (r.title or "")[:200] or None,
                "collected_at": now, "sha256": fp.sha256,
                "phash": fp.phash_hex, "width": fp.width, "height": fp.height,
                "size_bytes": len(body), "format": fmt,
                "ground_truth": "LIVE_UNLABELLED", "is_manipulated": None,
                "metadata_mode": "live",
            })
    manifest = {
        "notice": "LIVE scan: candidates were downloaded from the internet at "
                  f"{now}. Coverage is limited to the queries and sources listed.",
        "live": True, "generated_at": now, "candidates": cands,
        "connector_report": report, "skipped_undownloadable": skipped,
    }
    path = LIVE_DIR / f"{scan_uid}.manifest.json"
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    manifest["_path"] = str(path)
    return manifest


# ------------------------------------------------------------ path resolution
def resolve_candidate(relpath: str) -> Path:
    """Where a stored candidate lives: live downloads or the offline corpus."""
    from sdw.config import CORPUS_MANIFEST
    rel = str(relpath)
    base = (LIVE_DIR / "data") if rel.startswith("SCAN-") else (CORPUS_MANIFEST.parent / "data")
    base = base.resolve()
    p = (base / rel).resolve()
    if base != p and base not in p.parents:
        raise ValueError("candidate path escapes its directory")
    return p


def is_live_source(source_id: str | None) -> bool:
    return bool(source_id) and str(source_id).startswith("live_")
