"""Evidence package generation.

Builds a downloadable PDF complaint package containing the matched images,
source references, metadata, timestamps, stated model limitations and the
hash-linked audit records, then hashes the PDF itself so the package's own
integrity can be verified.
"""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

from sdw import audit
from sdw.live import resolve_candidate
from sdw.config import (
    CORPUS_MANIFEST, NCCIA_AGENCY_NAME, NCCIA_PORTAL_URL, REPORT_DIR,
)
from sdw.exif_forensics import extract_exif
from sdw.fingerprint import sha256_file
from sdw.nccia import required_disclosures

__all__ = ["generate_evidence_pdf", "EvidenceError"]

_ACCENT = colors.HexColor("#1b3a5c")
_MUTED = colors.HexColor("#4a5568")
_WARN = colors.HexColor("#8a3b12")
_LINE = colors.HexColor("#c3cbd6")
_BG = colors.HexColor("#eef2f7")


class EvidenceError(RuntimeError):
    """Raised when an evidence package cannot be built."""


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=17,
                                leading=21, textColor=_ACCENT, spaceAfter=2),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=9,
                              leading=12, textColor=_MUTED, spaceAfter=10),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontSize=12.5,
                             leading=15, textColor=_ACCENT, spaceBefore=12,
                             spaceAfter=5),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=10.5,
                             leading=13, textColor=_ACCENT, spaceBefore=8,
                             spaceAfter=3),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=8.8,
                               leading=12, alignment=TA_LEFT, spaceAfter=4),
        "small": ParagraphStyle("sm", parent=base["Normal"], fontSize=7.6,
                                leading=10, textColor=_MUTED),
        "mono": ParagraphStyle("m", parent=base["Normal"],
                               fontName="Courier", fontSize=7.2, leading=9),
        "warn": ParagraphStyle("w", parent=base["Normal"], fontSize=8.5,
                               leading=11.5, textColor=_WARN, spaceAfter=4),
    }


def _kv_table(rows: list[tuple[str, str]], st: dict,
              widths: tuple[float, float] = (46 * mm, 124 * mm)) -> Table:
    data = [[Paragraph(f"<b>{k}</b>", st["body"]), Paragraph(v, st["body"])]
            for k, v in rows]
    t = Table(data, colWidths=list(widths), hAlign="LEFT")
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, _LINE),
        ("BACKGROUND", (0, 0), (0, -1), _BG),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t


def _evidence_text(m) -> str:
    method = m["match_method"]
    if method == "GEOMETRIC":
        return (f"local-feature match verified by RANSAC "
                f"({m['inliers']} consistent keypoints)")
    if method == "HASH":
        return f"256-bit hash ensemble (similarity {m['hash_score']:.1f}%)"
    if method == "EXACT":
        return "byte-identical (SHA-256)"
    return "64-bit perceptual hash rule"


def _esc(value: Any) -> str:
    """Escape for ReportLab's mini-HTML paragraph markup."""
    if value is None:
        return "<i>not present</i>"
    text = "".join(ch for ch in str(value) if ch >= " " or ch in "\t")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _thumb(path: Path, max_w: float, max_h: float) -> RLImage | None:
    """Embed an image scaled to fit, without distorting its aspect ratio."""
    try:
        from PIL import Image as PILImage

        with PILImage.open(path) as im:
            w, h = im.size
    except Exception:
        return None
    scale = min(max_w / w, max_h / h, 1.0)
    try:
        return RLImage(str(path), width=w * scale, height=h * scale)
    except Exception:
        return None


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(_MUTED)
    canvas.drawString(18 * mm, 10 * mm,
                      "SecureDigitalWallet - simulated evidence package. "
                      "Not a law-enforcement product.")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.setStrokeColor(_LINE)
    canvas.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    canvas.restoreState()


# ---------------------------------------------------------------------------
def generate_evidence_pdf(conn, scan_id: int, username: str) -> dict[str, Any]:
    """Build the evidence PDF for one completed scan.

    Returns a dict with ``bundle_uid``, ``pdf_path``, ``pdf_sha256``,
    ``match_count`` and ``has_gps``.
    """
    st = _styles()

    scan = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    if scan is None:
        raise EvidenceError(f"Scan {scan_id} does not exist.")
    if scan["status"] != "COMPLETE":
        raise EvidenceError(
            f"Scan {scan['scan_uid']} is {scan['status']}; an evidence "
            "package can only be built from a completed scan.")

    image = conn.execute("SELECT * FROM images WHERE id = ?",
                         (scan["image_id"],)).fetchone()
    matches = conn.execute(
        """SELECT m.*, d.model_name, d.model_version, d.likelihood,
                  d.classification, d.threshold_used, d.compute_backend,
                  d.preprocess_backend, d.device_name, d.notes AS det_notes,
                  d.preprocess_ms, d.inference_ms
             FROM matches m LEFT JOIN detections d ON d.match_id = m.id
            WHERE m.scan_id = ?
            ORDER BY m.exact_match DESC, m.similarity DESC""",
        (scan_id,)).fetchall()

    scope = json.loads(scan["scope_json"] or "{}")
    unavailable = json.loads(scan["sources_unavailable"] or "[]")
    rank_info = json.loads(scan["rank_stats_json"] or "{}")
    corpus_root = CORPUS_MANIFEST.parent / "data"

    bundle_uid = "EVID-" + secrets.token_hex(7).upper()
    generated_at = datetime.now(timezone.utc)
    pdf_path = REPORT_DIR / f"{bundle_uid}.pdf"

    chain = audit.verify_chain(conn)
    audit_rows = audit.fetch_chain(conn)

    story: list[Any] = []

    # ============================ cover =============================
    story.append(Paragraph("Digital Image Misuse - Evidence Package", st["title"]))
    story.append(Paragraph(
        f"SecureDigitalWallet &middot; prepared for voluntary submission to "
        f"{_esc(NCCIA_AGENCY_NAME)}", st["sub"]))

    _is_live = json.loads(scan["scope_json"] or "{}").get("live")
    if _is_live:
        story.append(Paragraph(
            "<b>LIVE SCAN DATA, SIMULATED HANDOFF.</b> The candidate images in "
            "this package were retrieved from the public internet sources listed "
            "below at scan time. Only those sources and queries were searched "
            "(no dark web, no private profiles), so coverage is partial. The "
            "agency handoff is a demonstration and nothing in this package has "
            "been transmitted to any agency.", st["warn"]))
    else:
        story.append(Paragraph(
            "<b>SIMULATED DEMONSTRATION PACKAGE.</b> This document was produced "
            "by a demonstration build of SecureDigitalWallet. The search ran entirely against an "
            "offline corpus of synthetic images. No live web crawl, no "
            "social-media API call and no Tor access took place, and nothing in "
            "this package has been transmitted to any agency.", st["warn"]))

    story.append(Paragraph("1. Package identification", st["h1"]))
    story.append(_kv_table([
        ("Bundle ID", _esc(bundle_uid)),
        ("Scan ID", _esc(scan["scan_uid"])),
        ("Complainant (account)", _esc(username)),
        ("Generated at (UTC)", generated_at.isoformat(timespec="seconds")),
        ("Scan mode", _esc(scan["scan_mode"])),
        ("Similarity rule", f"exact SHA-256 match OR perceptual similarity "
                            f"&ge; {scan['similarity_threshold']}%"),
        ("MPI ranks used", _esc(scan["mpi_ranks"])),
        ("MPI library", _esc(rank_info.get("mpi_library", "n/a"))),
        ("Qualifying matches", _esc(len(matches))),
    ], st))

    # ================= protected image ==============================
    story.append(Paragraph("2. Registered (protected) image", st["h1"]))
    story.append(Paragraph(
        "This is the image the complainant registered into their private "
        "vault. The original is stored encrypted at rest and is not embedded "
        "in this package; it is identified by its cryptographic hashes.",
        st["body"]))
    story.append(_kv_table([
        ("Image ID", _esc(image["image_uid"])),
        ("Original filename", _esc(image["original_name"])),
        ("Registered at (UTC)", _esc(image["registered_at"])),
        ("Dimensions", f"{image['width']} &times; {image['height']} px "
                       f"({_esc(image['pillow_format'])})"),
        ("Size", f"{image['size_bytes']:,} bytes"),
        ("SHA-256 (exact fingerprint)",
         f"<font face='Courier' size='7'>{_esc(image['sha256'])}</font>"),
        ("Perceptual hash (64-bit)",
         f"<font face='Courier'>{_esc(image['phash'])}</font>"),
    ], st))

    # ================= scope ========================================
    story.append(Paragraph("3. Searched scope and source availability", st["h1"]))
    cats = scope.get("categories", [])
    story.append(Paragraph(
        f"Categories searched: <b>{_esc(', '.join(cats) or 'none')}</b>. "
        f"Sources searched: <b>{len(scope.get('source_ids', []))}</b>.",
        st["body"]))

    src_rows = [["Source ID", "Name", "Category", "Status"]]
    for s in scope.get("sources", []):
        src_rows.append([Paragraph(_esc(s["source_id"]), st["small"]),
                         Paragraph(_esc(s["name"]), st["small"]),
                         Paragraph(_esc(s["category"]), st["small"]),
                         Paragraph("searched", st["small"])])
    for u in unavailable:
        src_rows.append([Paragraph(_esc(u["source_id"]), st["small"]),
                         Paragraph(_esc(u["name"]), st["small"]),
                         Paragraph(_esc(u["category"]), st["small"]),
                         Paragraph(f"<b>NOT searched</b> - {_esc(u['availability'])}",
                                   st["small"])])
    t = Table(src_rows, colWidths=[30 * mm, 62 * mm, 30 * mm, 48 * mm],
              hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, _LINE),
        ("BACKGROUND", (0, 0), (-1, 0), _ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, 0), 7.6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t)
    if unavailable:
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph(
            "<b>Inaccessible sources are recorded separately and were not "
            "searched.</b> Their absence means this package cannot speak to "
            "whether the image appears there.", st["warn"]))

    inaccessible = rank_info.get("inaccessible", [])
    if inaccessible:
        story.append(Paragraph(
            f"Additionally, {len(inaccessible)} candidate object(s) inside "
            "searched sources could not be decoded and were skipped.",
            st["warn"]))

    # ================= distributed search evidence ==================
    story.append(Paragraph("4. Distributed search execution (MPI)", st["h1"]))
    timing = rank_info.get("timing", {})
    story.append(_kv_table([
        ("Candidates in scope", _esc(scan["candidates_total"])),
        ("Candidates scanned", _esc(scan["candidates_scanned"])),
        ("Matches before deduplication",
         _esc(rank_info.get("matches_before_dedup", "n/a"))),
        ("Duplicate sightings collapsed",
         _esc(rank_info.get("duplicates_collapsed", "n/a"))),
        ("Wall-clock time", f"{scan['wall_time_s']:.3f} s"
         if scan["wall_time_s"] else "n/a"),
        ("Slowest rank compute", f"{timing.get('compute_max_s', 0):.4f} s"),
        ("Communication time", f"{timing.get('communication_s', 0):.4f} s"),
        ("Load imbalance (max/mean)", _esc(timing.get("load_imbalance"))),
    ], st))

    rs = rank_info.get("rank_stats", [])
    if rs:
        rrows = [["Rank", "Host", "Candidates", "Compute s", "Bcast ms",
                  "Scatter ms", "Gather ms"]]
        for s in rs:
            rrows.append([str(s.get("rank")), _esc(s.get("hostname")),
                          str(s.get("assigned")),
                          f"{s.get('compute_s', 0):.4f}",
                          f"{s.get('bcast_s', 0) * 1000:.3f}",
                          f"{s.get('scatter_s', 0) * 1000:.3f}",
                          f"{s.get('gather_s', 0) * 1000:.3f}"])
        t = Table(rrows, colWidths=[14 * mm, 28 * mm, 24 * mm, 24 * mm,
                                    24 * mm, 26 * mm, 26 * mm],
                  hAlign="LEFT", repeatRows=1)
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, _LINE),
            ("BACKGROUND", (0, 0), (-1, 0), _ACCENT),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.2),
            ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(Spacer(1, 3 * mm))
        story.append(t)

    # ================= matched items ================================
    story.append(PageBreak())
    story.append(Paragraph("5. Matched items", st["h1"]))
    if not matches:
        story.append(Paragraph(
            "<b>NO MATCHES.</b> No candidate in the searched scope met the "
            "qualification rule. This is recorded as a no-match result.",
            st["warn"]))

    def _band(m) -> str:
        from sdw_mpi.protocol import confidence_band
        method = m["match_method"]
        return confidence_band(m["similarity"], bool(m["exact_match"]),
                               None if method in (None, "CLASSIC") else method,
                               m["inliers"] or 0)

    has_gps = False
    exif_cache: dict[str, Any] = {}
    for m in matches:                          # EXIF is extracted for EVERY match
        rep = extract_exif(resolve_candidate(m["candidate_path"]))
        exif_cache[m["candidate_id"]] = rep
        has_gps = has_gps or rep.gps_present

    if matches:
        counts = {b: sum(1 for m in matches if _band(m) == b)
                  for b in ("EXACT", "STRONG", "MODERATE", "WEAK")}
        story.append(Paragraph(
            f"<b>Overview.</b> {len(matches)} item(s) qualified under the "
            f"{scan['similarity_threshold']}% rule: {counts['EXACT']} exact, "
            f"{counts['STRONG']} strong, {counts['MODERATE']} moderate, "
            f"{counts['WEAK']} weak. Bands reflect the evidence: byte-identical, "
            f"geometrically verified feature match, or hash similarity.", st["body"]))
        story.append(Paragraph(
            "<b>Read the weak band with care.</b> For a 64-bit perceptual "
            "hash, two unrelated images reach 60% similarity by chance about "
            "4% of the time, so items below 75% are dominated by coincidental "
            "collisions (false positives). They are listed in full, and not "
            "discarded, because the 60% qualification rule is the project's "
            "stated rule - but they are far less likely to be genuine copies.",
            st["warn"]))
        orow = [["ID", "Category", "Similarity", "Band", "Deepfake", "Class."]]
        for m in matches:
            orow.append([
                Paragraph(_esc(m["candidate_id"]), st["small"]),
                Paragraph(_esc(m["source_category"]), st["small"]),
                f"{m['similarity']:.1f}%", _band(m),
                (f"{m['likelihood']:.1f}%" if m["likelihood"] is not None else "n/a"),
                Paragraph(_esc((m["classification"] or "-").replace("_", " ")),
                          st["small"])])
        t = Table(orow, colWidths=[28 * mm, 30 * mm, 24 * mm, 24 * mm,
                                   24 * mm, 40 * mm], hAlign="LEFT", repeatRows=1)
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, _LINE),
            ("BACKGROUND", (0, 0), (-1, 0), _ACCENT),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.4),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
        ]))
        story.append(Spacer(1, 2 * mm))
        story.append(t)
        story.append(Spacer(1, 4 * mm))

    def _exif_rows(rep) -> list[tuple[str, str]]:
        rows = [
            ("EXIF present", "yes" if rep.has_exif else "<b>NO EXIF PRESENT</b>"),
            ("Camera", f"{_esc(rep.camera_make)} / {_esc(rep.camera_model)}"),
            ("Software", _esc(rep.software)),
            ("Captured (DateTimeOriginal)", _esc(rep.datetime_original)),
            ("Modified (DateTime)", _esc(rep.datetime_modified)),
            ("Editing software detected",
             "<b>yes</b>" if rep.editing_software_detected else "no"),
        ]
        if rep.gps_present:
            rows.append((
                "GPS (SENSITIVE)",
                f"lat {_esc(rep.gps_latitude)}, lon {_esc(rep.gps_longitude)}"
                + (f", alt {_esc(rep.gps_altitude)} m" if rep.gps_altitude else "")
                + " &mdash; <i>where the file claims it was captured; not any "
                  "person's current location</i>"))
        else:
            rows.append(("GPS", "no GPS tags present"))
        if rep.flags:
            rows.append(("Metadata flags",
                         "<b>" + _esc(", ".join(rep.flags)) + "</b>"))
        return rows

    detailed = [m for m in matches if _band(m) != "WEAK"]
    weak = [m for m in matches if _band(m) == "WEAK"]

    for i, m in enumerate(detailed, 1):
        block: list[Any] = [Paragraph(
            f"5.{i} {_esc(m['candidate_id'])} "
            f"&mdash; {_esc(m['source_category'])}", st["h2"])]
        cand_path = resolve_candidate(m["candidate_path"])
        img_flowable = _thumb(cand_path, 52 * mm, 40 * mm)
        band = _band(m)
        like = (f"{m['likelihood']:.1f}%" if m["likelihood"] is not None
                else "not available")
        info = _kv_table([
            ("Source", f"{_esc(m['source_name'])} "
                       f"(<font face='Courier' size='7'>{_esc(m['source_id'])}</font>)"),
            ("URL / dataset ID",
             f"<font face='Courier' size='6.5'>{_esc(m['source_url'])}</font>"),
            ("Post reference", _esc(m["post_reference"])),
            ("Collected at (UTC)", _esc(m["collected_at"])),
            ("Similarity", f"<b>{m['similarity']:.2f}%</b> "
                           f"(Hamming {m['hamming_distance']}/64, "
                           f"confidence band <b>{band}</b>)"),
            ("Matched by", _esc(_evidence_text(m))),
            ("Exact SHA-256 match", "<b>YES</b>" if m["exact_match"] else "no"),
            ("Evidence hash (SHA-256)",
             f"<font face='Courier' size='6.5'>{_esc(m['candidate_sha256'])}</font>"),
            ("Perceptual hash",
             f"<font face='Courier'>{_esc(m['candidate_phash'])}</font>"),
            ("Computed by MPI rank", _esc(m["computed_by_rank"])),
            ("Deepfake likelihood", f"<b>{like}</b> &mdash; "
                                    f"{_esc(m['classification'] or 'not analysed')}"),
            ("Classifier", f"{_esc(m['model_name'])} v{_esc(m['model_version'])} "
                           f"(threshold {_esc(m['threshold_used'])}%)"),
            ("Execution backend",
             f"inference: <b>{_esc(m['compute_backend'])}</b>, "
             f"preprocessing: <b>{_esc(m['preprocess_backend'])}</b>"
             + (f", device: {_esc(m['device_name'])}" if m["device_name"] else "")),
        ], st, widths=(40 * mm, 76 * mm))
        if img_flowable is not None:
            row = Table([[img_flowable, info]],
                        colWidths=[54 * mm, 118 * mm], hAlign="LEFT")
            row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
            block.append(row)
        else:
            block.append(info)
        block.append(Spacer(1, 2 * mm))
        block.append(Paragraph("Metadata forensics", st["h2"]))
        block.append(_kv_table(_exif_rows(exif_cache[m["candidate_id"]]), st,
                               widths=(46 * mm, 124 * mm)))
        also = conn.execute(
            """SELECT source_name, source_category FROM matches
                WHERE scan_id = ? AND candidate_sha256 = ? AND id != ?""",
            (scan_id, m["candidate_sha256"], m["id"])).fetchall()
        if also:
            block.append(Paragraph(
                "Identical content was also seen at: "
                + _esc("; ".join(f"{a['source_name']} ({a['source_category']})"
                                 for a in also)), st["small"]))
        story.append(KeepTogether(block))
        story.append(Spacer(1, 4 * mm))

    if weak:
        story.append(Paragraph(
            f"5.{len(detailed) + 1} Weak-band matches ({len(weak)}), compact form",
            st["h2"]))
        story.append(Paragraph(
            "Each row carries the full evidence hash, source reference, "
            "deepfake result and extracted metadata. Individual detail pages "
            "are available in the application.", st["small"]))
        wrows = [["Image", "Candidate / source / URL", "Hashes", "Scores",
                  "Metadata"]]
        for m in weak:
            rep = exif_cache[m["candidate_id"]]
            th = _thumb(resolve_candidate(m["candidate_path"]), 20 * mm, 16 * mm)
            gps = ""
            if rep.gps_present:
                gps = (f"<br/><b>GPS (sensitive):</b> {_esc(rep.gps_latitude)}, "
                       f"{_esc(rep.gps_longitude)}")
            meta = (f"{'EXIF yes' if rep.has_exif else '<b>NO EXIF</b>'}; "
                    f"{_esc(rep.camera_model or 'no camera model')}; "
                    f"captured {_esc(rep.datetime_original or 'n/a')}; "
                    f"editor {'<b>yes</b>' if rep.editing_software_detected else 'no'}"
                    + gps
                    + (f"<br/><b>{_esc(', '.join(rep.flags))}</b>" if rep.flags else ""))
            like = (f"{m['likelihood']:.1f}% {_esc((m['classification'] or '').replace('_', ' '))}"
                    if m["likelihood"] is not None else "n/a")
            wrows.append([
                th or "",
                Paragraph(f"<b>{_esc(m['candidate_id'])}</b><br/>"
                          f"{_esc(m['source_name'])}<br/>"
                          f"<font face='Courier' size='5.5'>{_esc(m['source_url'])}</font><br/>"
                          f"collected {_esc(m['collected_at'])[:19]}", st["small"]),
                Paragraph(f"<font face='Courier' size='5.5'>sha256 {_esc(m['candidate_sha256'])}<br/>"
                          f"pHash {_esc(m['candidate_phash'])}</font>", st["small"]),
                Paragraph(f"sim <b>{m['similarity']:.1f}%</b><br/>deepfake {like}<br/>"
                          f"rank {_esc(m['computed_by_rank'])}", st["small"]),
                Paragraph(meta, st["small"])])
        t = Table(wrows, colWidths=[23 * mm, 48 * mm, 40 * mm, 26 * mm, 35 * mm],
                  hAlign="LEFT", repeatRows=1)
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, _LINE),
            ("BACKGROUND", (0, 0), (-1, 0), _ACCENT),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, 0), 7.2),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(t)

    # ================= integrity ====================================
    story.append(PageBreak())
    story.append(Paragraph("6. Evidence integrity", st["h1"]))
    story.append(Paragraph(
        "Every action in this system appends a record to a hash-linked audit "
        "log. Each record stores the previous record's SHA-256 digest and its "
        "own, so modifying, deleting, inserting or reordering any historical "
        "record breaks the chain at a detectable point.", st["body"]))
    story.append(_kv_table([
        ("Chain status", "<b>INTACT</b>" if chain.valid
         else f"<b>BROKEN &mdash; {len(chain.breaks)} failure(s) detected</b>"),
        ("Records in chain", _esc(chain.record_count)),
        ("Chain head hash",
         f"<font face='Courier' size='6.5'>{_esc(chain.head_hash)}</font>"),
        ("Verified at (UTC)", _esc(chain.verified_at)),
    ], st))

    if chain.breaks:
        story.append(Spacer(1, 2 * mm))
        for b in chain.breaks[:10]:
            story.append(Paragraph(
                f"Record {b.record_id} ({_esc(b.action)}): "
                f"<b>{_esc(b.kind)}</b> &mdash; {_esc(b.detail)}", st["warn"]))

    story.append(Paragraph("Audit records for this scan", st["h2"]))
    rel = [r for r in audit_rows
           if r["subject"] in {scan["scan_uid"], image["image_uid"], bundle_uid}]
    arows = [["#", "Recorded at (UTC)", "Actor", "Action",
              "prev_hash", "record_hash"]]
    for r in (rel or audit_rows[-12:]):
        arows.append([str(r["id"]), _esc(r["recorded_at"])[:19],
                      _esc(r["actor"]), _esc(r["action"]),
                      _esc(r["prev_hash"])[:16] + "...",
                      _esc(r["record_hash"])[:16] + "..."])
    t = Table(arows, colWidths=[9 * mm, 32 * mm, 22 * mm, 42 * mm,
                                33 * mm, 33 * mm], hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, _LINE),
        ("BACKGROUND", (0, 0), (-1, 0), _ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 6.4),
        ("FONTNAME", (4, 1), (-1, -1), "Courier"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    story.append(t)

    # ================= limitations ==================================
    story.append(Paragraph("7. Stated limitations and model caveats", st["h1"]))
    for d in required_disclosures():
        story.append(Paragraph(f"&bull; {_esc(d)}", st["warn"]))

    story.append(Paragraph("8. How to file this complaint", st["h1"]))
    story.append(Paragraph(
        f"This application does not submit complaints. To file, visit the "
        f"official portal of {_esc(NCCIA_AGENCY_NAME)} at "
        f"<font face='Courier' size='7.5'>{_esc(NCCIA_PORTAL_URL)}</font> and "
        "attach this package. Review every page first: it may contain false "
        "positives.", st["body"]))

    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=18 * mm,
        title=f"SecureDigitalWallet Evidence Package {bundle_uid}",
        author="SecureDigitalWallet",
        subject=f"Evidence package for scan {scan['scan_uid']}",
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)

    pdf_sha = sha256_file(pdf_path)

    conn.execute(
        """INSERT INTO evidence_bundles
             (bundle_uid, scan_id, owner_id, pdf_object, pdf_sha256,
              match_count, generated_at)
           VALUES (?,?,?,?,?,?,?)""",
        (bundle_uid, scan_id, scan["owner_id"], pdf_path.name, pdf_sha,
         len(matches), generated_at.isoformat(timespec="seconds")))
    conn.commit()

    audit.append_record(conn, actor=username, action="EVIDENCE_PACKAGE_GENERATED",
                        subject=bundle_uid, payload={
                            "scan_uid": scan["scan_uid"],
                            "match_count": len(matches),
                            "pdf_sha256": pdf_sha,
                            "chain_valid_at_generation": chain.valid,
                            "contains_gps": has_gps,
                        })

    (REPORT_DIR / f"{bundle_uid}.meta.json").write_text(json.dumps({
        "bundle_uid": bundle_uid, "scan_uid": scan["scan_uid"],
        "has_gps": has_gps, "chain_valid": chain.valid,
        "match_count": len(matches), "pdf_sha256": pdf_sha,
    }), encoding="utf-8")

    return {
        "bundle_uid": bundle_uid,
        "pdf_path": pdf_path,
        "pdf_sha256": pdf_sha,
        "match_count": len(matches),
        "has_gps": has_gps,
        "chain_valid": chain.valid,
    }
