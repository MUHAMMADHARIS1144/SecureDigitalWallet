"""Live scanning: SSRF guards, connectors (HTTP mocked), and the full
fetch -> manifest -> MPI -> database pipeline.

The pipeline test replaces only the *network download* with local bytes (a
cropped copy of the protected image plus unrelated corpus images); everything
after that - manifest, mpirun, matching, persistence, UI - is the real code.
Set SDW_LIVE_NETWORK_TESTS=1 to also run one test against the real Wikimedia API.
"""
import io
import json
import os

import pytest
from PIL import Image

from sdw import live
from tests.test_web import _db, _uid_from, _wait, needs_mpi, seeded  # noqa: F401


# ------------------------------------------------------------------ guards
@pytest.mark.parametrize("url", [
    "http://127.0.0.1:5000/", "http://localhost/", "http://169.254.169.254/latest/meta-data",
    "http://10.0.0.5/", "http://[::1]/", "file:///etc/passwd", "ftp://example.com/x",
    "http://user:pw@example.com/", "gopher://example.com"])
def test_unsafe_urls_are_refused(url):
    with pytest.raises(live.LiveError):
        live.safe_get(url)


def test_candidate_path_cannot_escape():
    with pytest.raises(ValueError):
        live.resolve_candidate("SCAN-AAAA/../../../etc/passwd")
    with pytest.raises(ValueError):
        live.resolve_candidate("../../etc/passwd")


def test_request_validation(monkeypatch):
    monkeypatch.delenv("FLICKR_API_KEY", raising=False)
    with pytest.raises(live.LiveError, match="at least one"):
        live.parse_request([], "x", "", "", False, 10)
    with pytest.raises(live.LiveError, match="keyword"):
        live.parse_request(["live_wikimedia"], "", "", "", False, 10)
    with pytest.raises(live.LiveError, match="not configured"):
        live.parse_request(["live_flickr"], "x", "", "", False, 10)
    monkeypatch.setenv("TINEYE_API_KEY", "k")
    with pytest.raises(live.LiveError, match="consent"):
        live.parse_request(["live_tineye"], "", "", "", False, 10)
    monkeypatch.setenv("SERPAPI_KEY", "k")
    with pytest.raises(live.LiveError, match="public URL"):
        live.parse_request(["live_serpapi"], "", "", "", False, 10)
    ok = live.parse_request(["live_wikimedia"], "a, b\nc", "", "", False, 9999)
    assert ok.keywords == ["a", "b", "c"] and ok.max_candidates == live.HARD_MAX_CANDIDATES


def test_source_status_never_leaks_keys(monkeypatch):
    monkeypatch.setenv("FLICKR_API_KEY", "SECRET-VALUE")
    assert "SECRET-VALUE" not in json.dumps(live.source_status())


# -------------------------------------------------------------- connectors
def test_wikimedia_parses_api_response(monkeypatch):
    monkeypatch.setattr(live, "_wiki_query", lambda params: {"query": {"pages": {
        "1": {"title": "File:A.jpg", "imageinfo": [{"mime": "image/jpeg",
              "thumburl": "https://upload.wikimedia.org/a.jpg",
              "descriptionurl": "https://commons.wikimedia.org/wiki/File:A.jpg"}]},
        "2": {"title": "File:B.ogg", "imageinfo": [{"mime": "audio/ogg", "url": "x"}]}}}})
    r = live.wikimedia(["x"], 5)
    assert [x.title for x in r] == ["File:A.jpg"] and r[0].source_id == "live_wikimedia"


def test_wikimedia_api_error_is_not_silent(monkeypatch):
    monkeypatch.setattr(live, "_json", lambda *a, **k: {"error": {"code": "badthing"}})
    with pytest.raises(live.LiveError, match="badthing"):
        live._wiki_query({})


def test_flickr_and_unsplash_and_serpapi_parsing(monkeypatch):
    monkeypatch.setenv("FLICKR_API_KEY", "k")
    monkeypatch.setenv("UNSPLASH_ACCESS_KEY", "k")
    monkeypatch.setenv("SERPAPI_KEY", "k")
    seen = {}

    def fake(url, **kw):
        seen[url] = kw
        if "flickr" in url:
            return {"photos": {"photo": [{"server": "1", "id": "2", "secret": "3",
                                          "owner": "o", "title": "t"}]}}
        if "unsplash" in url:
            return {"results": [{"urls": {"regular": "https://images.unsplash.com/x"},
                                 "links": {"html": "https://unsplash.com/photos/x"},
                                 "description": "d"}]}
        return {"image_results": [{"link": "https://site.example/p", "title": "T",
                                   "thumbnail": "https://t.example/i.jpg"}]}
    monkeypatch.setattr(live, "_json", fake)
    assert live.flickr(["k"], 5)[0].image_url.endswith("1/2_3_c.jpg")
    assert live.unsplash(["k"], 5)[0].page_url == "https://unsplash.com/photos/x"
    assert live.serpapi("https://me.example/p.jpg", 5)[0].page_url == "https://site.example/p"
    assert seen["https://api.unsplash.com/search/photos"]["headers"]["Authorization"].startswith("Client-ID")


def test_tineye_uploads_only_with_key(monkeypatch):
    monkeypatch.setenv("TINEYE_API_KEY", "k")
    calls = {}

    class R:
        status_code = 200
        def json(self):
            return {"results": {"matches": [{"image_url": "https://x.example/i.jpg",
                                             "domain": "x.example",
                                             "backlinks": [{"backlink": "https://x.example/p"}]}]}}
    def fake_post(url, **kw):
        calls.update(kw)
        return R()
    monkeypatch.setattr(live.requests, "post", fake_post)
    out = live.tineye(b"IMG", 5)
    assert out[0].page_url == "https://x.example/p" and "image_upload" in calls["files"]


def test_page_parser_extracts_images(monkeypatch):
    html = (b'<html><head><meta property="og:image" content="/og.jpg"></head><body>'
            b'<img src="a.png"><img data-src="https://cdn.example/b.jpg"><img src="data:x"></body></html>')
    monkeypatch.setattr(live, "safe_get", lambda *a, **k: (html, "text/html", "https://site.example/dir/"))
    urls = [r.image_url for r in live.pages(["https://site.example/dir/"], 10)]
    assert "https://site.example/og.jpg" in urls and "https://site.example/dir/a.png" in urls
    assert "https://cdn.example/b.jpg" in urls and not any(u.startswith("data:") for u in urls)


# ---------------------------------------------------------- full pipeline
@needs_mpi
@pytest.mark.mpi
def test_live_scan_end_to_end(seeded, app, corpus, monkeypatch):
    from sdw.config import CORPUS_MANIFEST
    web, uid = seeded
    root = CORPUS_MANIFEST.parent
    seed = corpus["protected_seeds"][0]
    with Image.open(root.parent / seed["path"]) as im:
        w, h = im.size
        buf = io.BytesIO()
        im.convert("RGB").resize((int(w * .7), int(h * .7))).save(buf, "JPEG", quality=80)
    copy_bytes = buf.getvalue()
    unrelated = [c for c in corpus["candidates"] if c["ground_truth"] == "UNRELATED"][:6]
    pool = {"https://img.example/copy.jpg": copy_bytes}
    for i, c in enumerate(unrelated):
        pool[f"https://img.example/other{i}.jpg"] = (root / "data" / c["relpath"]).read_bytes()

    monkeypatch.setattr(live, "collect", lambda req, qb: (
        [live.Remote(u, "https://site.example/page/" + u[-9:], "t", "live_wikimedia") for u in pool],
        [{"source_id": "live_wikimedia", "name": "Wikimedia Commons (live API)",
          "status": "OK", "found": len(pool), "error": None}]))

    def fake_download(r):
        body = pool[r.image_url]
        with Image.open(io.BytesIO(body)) as im:
            fmt = (im.format or "JPEG").lower()
        return r, body, fmt
    monkeypatch.setattr(live, "_download", fake_download)

    r = web.post("/scan/start", {"image_uid": uid, "scan_type": "live", "ranks": "2",
                                 "live_sources": "live_wikimedia", "keywords": "anything"},
                 token_from="/scan/new")
    scan_uid = _uid_from(r)
    assert _wait(web, scan_uid)["status"] == "COMPLETE"
    c = _db(app)
    s = c.execute("SELECT * FROM scans WHERE scan_uid=?", (scan_uid,)).fetchone()
    assert s["scan_mode"] == "LIVE" and s["candidates_total"] == len(pool)
    rows = c.execute("SELECT * FROM matches WHERE scan_id=?", (s["id"],)).fetchall()
    assert any(m["source_id"] == "live_wikimedia" and m["match_method"] in ("GEOMETRIC", "HASH")
               for m in rows), [dict(m) for m in rows]
    assert all(m["candidate_path"].startswith(scan_uid) for m in rows)
    html = web.c.get(f"/scan/{scan_uid}").get_data(as_text=True)
    assert "LIVE" in html
    mid = rows[0]["id"]
    assert web.c.get(f"/match/{mid}/image").status_code == 200
    assert web.c.get(f"/match/{mid}").status_code == 200
    assert not (live.LIVE_DIR / "data" / "x").exists()


def test_live_scan_rejects_unconfigured_source(seeded):
    web, uid = seeded
    r = web.post("/scan/start", {"image_uid": uid, "scan_type": "live",
                                 "live_sources": "live_flickr", "keywords": "x"},
                 token_from="/scan/new")
    assert r.status_code == 302
    page = web.c.get(r.headers["Location"]).get_data(as_text=True)
    assert "not configured" in page


@pytest.mark.skipif(os.environ.get("SDW_LIVE_NETWORK_TESTS") != "1",
                    reason="set SDW_LIVE_NETWORK_TESTS=1 to hit the real Wikimedia API")
def test_wikimedia_real_network():
    req = live.LiveRequest(sources=["live_wikimedia"], keywords=["sunset"], max_candidates=4)
    found, report = live.collect(req, None)
    assert report[0]["status"] == "OK" and found


@needs_mpi
@pytest.mark.mpi
@pytest.mark.skipif(os.environ.get("SDW_LIVE_NETWORK_TESTS") != "1",
                    reason="set SDW_LIVE_NETWORK_TESTS=1 to run against the real internet")
def test_live_scan_real_internet_finds_mirrored_copy(web, app):
    """Real network, real MPI: protect a *mirrored, recompressed* copy of a real
    Wikimedia photo and check a live scan finds the original online."""
    from PIL import ImageOps
    req = live.LiveRequest(sources=["live_wikimedia"], keywords=["Blackbird sunset"],
                           max_candidates=12)
    found, _ = live.collect(req, None)
    assert found, "Wikimedia returned nothing"
    _, body, _ = live._download(found[0])
    assert body, "could not download the first candidate"
    with Image.open(io.BytesIO(body)) as im:
        buf = io.BytesIO()
        ImageOps.mirror(im.convert("RGB")).save(buf, "JPEG", quality=82)
    web.signup("alice")
    uid = _uid_from(web.upload(buf.getvalue(), "mine.jpg"))
    r = web.post("/scan/start", {"image_uid": uid, "scan_type": "live", "ranks": "2",
                                 "live_sources": "live_wikimedia",
                                 "keywords": "Blackbird sunset", "max_candidates": "12"},
                 token_from="/scan/new")
    scan_uid = _uid_from(r)
    assert _wait(web, scan_uid, timeout=400)["status"] == "COMPLETE"
    rows = _db(app).execute("SELECT * FROM matches").fetchall()
    assert rows and rows[0]["source_id"] == "live_wikimedia"
    assert rows[0]["similarity"] >= 90 or rows[0]["match_method"] == "GEOMETRIC"
