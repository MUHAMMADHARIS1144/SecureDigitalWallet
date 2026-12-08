"""Simulated NCCIA complaint handoff (assignment section 7).

What this module does and does not do
-------------------------------------
It records that the *user reviewed and consented* to a complaint, mints a
local reference number, and returns the official public complaint-portal URL
so the interface can direct the user there.

It NEVER transmits a complaint, an image, metadata or any evidence to any
external service. There is no outbound network call anywhere in this file.
The assignment requires a simulated submission for the demonstration and
forbids transmitting real complaints or private evidence automatically, so
the final step is deliberately a *handoff*: the user is shown what would be
filed, consents, and is then pointed at the official channel to file it
themselves.
"""
from __future__ import annotations

import secrets
from datetime import datetime, timezone
from typing import Any

from sdw.config import NCCIA_AGENCY_NAME, NCCIA_PORTAL_URL, NCCIA_SIMULATED

__all__ = [
    "build_handoff", "consent_statement", "NCCIA_PORTAL_URL",
    "NCCIA_AGENCY_NAME", "required_disclosures",
]


def consent_statement(match_count: int, has_gps: bool) -> str:
    """Exact text the user must agree to before the handoff is recorded."""
    lines = [
        "I confirm that I own, or am lawfully authorised to act for the owner "
        "of, the image I registered.",
        f"I have reviewed all {match_count} matched item(s) and the deepfake "
        "analysis attached to them.",
        "I understand that a similarity score is a project rule and not a "
        "validated identity match, and that a deepfake likelihood score is a "
        "model output, not proof that an image is or is not authentic.",
        "I understand this evidence package may contain false positives and "
        "may have missed genuine matches.",
    ]
    if has_gps:
        lines.append(
            "I understand that GPS coordinates embedded in matched images are "
            "included in the evidence package, that they describe where a "
            "file claims to have been captured and not where any person is "
            "now, and that they must be handled as sensitive location data.")
    lines.append(
        "I consent to preparing this complaint package for submission to "
        f"{NCCIA_AGENCY_NAME}, and I understand that this application will "
        "NOT submit it for me: I will file it myself through the official "
        "channel.")
    return "\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1))


def required_disclosures() -> list[str]:
    """Statements that must appear in any generated complaint package."""
    return [
        "Coverage is SIMULATED and NOT exhaustive. The search ran against an "
        "offline authorized corpus of synthetic images. No live web crawl, no "
        "social-media API call and no Tor access took place.",
        "A perceptual-similarity score of 60% or above is this project's "
        "qualification rule. It is not a validated identity match. For a "
        "64-bit perceptual hash, two unrelated images coincidentally reach "
        "60% similarity about 4% of the time.",
        "The deepfake likelihood score is the output of a locally trained "
        "baseline classifier. It is not a measurement of the percentage of "
        "manipulated pixels and a low score is not proof of authenticity.",
        "Metadata cannot establish uploader identity or current location. No "
        "attempt was made to deanonymise or track any individual.",
        "Evidence integrity is asserted by SHA-256 hashes and a hash-linked "
        "audit chain recorded in this package, which can be re-verified "
        "independently.",
    ]


def build_handoff(bundle_uid: str, scan_uid: str, username: str,
                  match_count: int, has_gps: bool,
                  pdf_sha256: str) -> dict[str, Any]:
    """Produce the handoff record written to the database and shown to the user.

    ``status`` is always ``SIMULATED_READY_FOR_USER_SUBMISSION``: nothing was
    sent anywhere.
    """
    reference = "SDW-SIM-" + secrets.token_hex(6).upper()
    return {
        "reference": reference,
        "simulated": NCCIA_SIMULATED,
        "status": "SIMULATED_READY_FOR_USER_SUBMISSION",
        "agency": NCCIA_AGENCY_NAME,
        "portal_url": NCCIA_PORTAL_URL,
        "bundle_uid": bundle_uid,
        "scan_uid": scan_uid,
        "complainant": username,
        "match_count": match_count,
        "evidence_pdf_sha256": pdf_sha256,
        "consent_recorded_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "consent_statement": consent_statement(match_count, has_gps),
        "disclosures": required_disclosures(),
        "transmitted": False,
        "transmission_note": (
            "NOTHING WAS TRANSMITTED. This application made no outbound "
            "request. The reference number above is generated locally for "
            "the user's own records. To file the complaint, the user must "
            f"visit {NCCIA_PORTAL_URL} and submit the downloaded evidence "
            "package themselves."
        ),
    }
