"""Registry of the four authorized source categories (assignment section 4).

    surface_web   - public, indexable sites
    social_media  - approved platform APIs or released datasets
    deep_web      - authorized non-indexed repositories
    dark_web      - approved threat-intelligence datasets / simulated Tor

SIMULATED-COVERAGE LABEL (sections 4 and 9):
    Every source below is a LOCAL, OFFLINE, SIMULATED stand-in backed by the
    synthetic corpus in ``corpus/data``. This project performs no live network
    crawling, contacts no real platform API, and reaches no Tor service. It
    does not bypass access controls and does not scrape private profiles.
    Coverage is therefore NOT exhaustive and must never be presented as such.

Each source declares an ``availability`` mode so that the UI can demonstrate
"unavailable-source status" (section 4) deterministically rather than by luck.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

__all__ = [
    "CATEGORIES",
    "CATEGORY_LABELS",
    "SOURCES",
    "SourceDef",
    "get_source",
    "sources_for_categories",
    "resolve_scope",
    "ScopeError",
    "all_source_ids",
]

CATEGORIES: tuple[str, ...] = (
    "surface_web", "social_media", "deep_web", "dark_web",
)

CATEGORY_LABELS: dict[str, str] = {
    "surface_web": "Surface Web (public sites)",
    "social_media": "Social Media (approved APIs / datasets)",
    "deep_web": "Deep Web (authorized non-indexed repositories)",
    "dark_web": "Dark Web (approved threat-intel / simulated Tor)",
}

CATEGORY_ICONS: dict[str, str] = {
    "surface_web": "globe",
    "social_media": "users",
    "deep_web": "database",
    "dark_web": "shield",
}


@dataclass(frozen=True)
class SourceDef:
    """One authorized, simulated source inside a category."""

    source_id: str
    name: str
    category: str
    #: How candidate URLs are presented in evidence. ``{cid}`` is substituted
    #: with the candidate's dataset ID.
    url_template: str
    #: ``available``  - responds normally
    #: ``offline``    - deterministically unavailable (demonstrates status)
    #: ``restricted`` - reachable but returns no candidates without a warrant
    availability: str = "available"
    note: str = ""
    #: Human-readable provenance of the simulated data behind this source.
    dataset_note: str = "Local synthetic corpus (simulated coverage)."

    @property
    def is_available(self) -> bool:
        return self.availability == "available"

    def url_for(self, candidate_id: str) -> str:
        return self.url_template.format(cid=candidate_id)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["category_label"] = CATEGORY_LABELS[self.category]
        data["is_available"] = self.is_available
        return data


# ---------------------------------------------------------------------------
# The registry. URLs use RFC 2606 / RFC 7686 reserved names
# (example.com, .invalid, .onion) so nothing here can resolve to a real host.
# ---------------------------------------------------------------------------
SOURCES: tuple[SourceDef, ...] = (
    # ----------------------------------------------------- surface web ----
    SourceDef(
        "sw_imagehost", "PublicImageHost (mirror)", "surface_web",
        "https://images.example.com/view/{cid}",
        note="Public image host mirror, crawled under its robots policy.",
    ),
    SourceDef(
        "sw_newswire", "OpenNewswire Photo Archive", "surface_web",
        "https://newswire.example.org/photo/{cid}",
        note="Openly licensed press photo archive.",
    ),
    SourceDef(
        "sw_blogring", "CommunityBlogRing", "surface_web",
        "https://blogs.example.net/post/{cid}",
        note="Aggregated public blog attachments.",
    ),
    SourceDef(
        "sw_marketplace", "ClassifiedsMarketplace", "surface_web",
        "https://market.example.com/listing/{cid}",
        availability="offline",
        note="Demonstrates unavailable-source handling: host returns HTTP 503.",
    ),
    # ---------------------------------------------------- social media ----
    SourceDef(
        "sm_facebook", "Facebook Graph API (approved sandbox)", "social_media",
        "https://graph.example-facebook.test/v19.0/photo/{cid}",
        note="Approved sandbox app; public posts only. No private profiles.",
        dataset_note="Mock Graph API responses backed by the local corpus.",
    ),
    SourceDef(
        "sm_instagram", "Instagram Basic Display (approved sandbox)", "social_media",
        "https://graph.example-instagram.test/v19.0/media/{cid}",
        note="Approved sandbox app; consented test accounts only.",
        dataset_note="Mock Basic Display responses backed by the local corpus.",
    ),
    SourceDef(
        "sm_microblog", "OpenMicroblog Public Firehose", "social_media",
        "https://firehose.example.social/status/{cid}",
        note="Public firehose sample released for research.",
    ),
    SourceDef(
        "sm_privategroups", "Private Groups Index", "social_media",
        "https://graph.example-facebook.test/v19.0/group/{cid}",
        availability="restricted",
        note=("Intentionally NOT scanned. Private profiles and closed groups "
              "are out of scope (section 9): scraping them is prohibited."),
        dataset_note="No data is read from this source by design.",
    ),
    # -------------------------------------------------------- deep web ----
    SourceDef(
        "dw_academic", "Authorized Academic Media Repository", "deep_web",
        "https://repo.example.edu/record/{cid}",
        note="Credentialed, non-indexed institutional repository.",
    ),
    SourceDef(
        "dw_forensic", "Forensic Case Image Store", "deep_web",
        "https://cases.example-forensics.invalid/object/{cid}",
        note="Authorized internal case store; access logged.",
    ),
    SourceDef(
        "dw_archive", "Paywalled Media Archive", "deep_web",
        "https://archive.example-press.invalid/asset/{cid}",
        availability="offline",
        note="Demonstrates unavailable-source handling: credentials expired.",
    ),
    # -------------------------------------------------------- dark web ----
    SourceDef(
        "dk_ti_leakfeed", "Threat-Intel Leak Feed (dataset snapshot)", "dark_web",
        "http://ti-leakfeed.example.onion/item/{cid}",
        note=("Instructor-approved lawful threat-intelligence dataset "
              "snapshot. No live Tor connection is made."),
        dataset_note=("Offline snapshot. SIMULATED: no Tor circuit, no hidden "
                      "service is contacted."),
    ),
    SourceDef(
        "dk_ti_marketplace", "Simulated Tor Marketplace Mirror", "dark_web",
        "http://market-mirror.example.onion/listing/{cid}",
        note="Simulated resource standing in for a Tor marketplace mirror.",
        dataset_note="Fully synthetic. SIMULATED resource.",
    ),
    SourceDef(
        "dk_ti_pasteboard", "Simulated Paste Board Mirror", "dark_web",
        "http://paste-mirror.example.onion/p/{cid}",
        availability="offline",
        note="Demonstrates unavailable-source handling: mirror unreachable.",
        dataset_note="Fully synthetic. SIMULATED resource.",
    ),
)

_BY_ID: dict[str, SourceDef] = {s.source_id: s for s in SOURCES}


class ScopeError(ValueError):
    """Raised when a requested scan scope is invalid (section 4)."""


def all_source_ids() -> list[str]:
    return [s.source_id for s in SOURCES]


def get_source(source_id: str) -> SourceDef:
    try:
        return _BY_ID[source_id]
    except KeyError as exc:
        raise ScopeError(f"Unknown source '{source_id}'.") from exc


def sources_for_categories(categories: list[str] | tuple[str, ...]) -> list[SourceDef]:
    return [s for s in SOURCES if s.category in set(categories)]


def resolve_scope(mode: str,
                  categories: list[str] | None = None,
                  source_ids: list[str] | None = None) -> dict[str, Any]:
    """Validate a scan scope and return the concrete source set.

    ``GENERAL`` ignores any narrowing input and always covers all four
    categories. ``CUSTOM`` requires at least one valid category or source and
    rejects anything outside the registry, which is what restricts the MPI
    workers to the chosen scope.

    Returns a dict with ``mode``, ``categories``, ``source_ids`` (the ones
    that will actually be searched), ``unavailable`` (selected but skipped,
    with reasons) and ``simulated`` (always True for this project).
    """
    mode = (mode or "").strip().upper()
    if mode not in {"GENERAL", "CUSTOM"}:
        raise ScopeError("Scan mode must be either GENERAL or CUSTOM.")

    if mode == "GENERAL":
        selected = list(SOURCES)
        selected_categories = list(CATEGORIES)
    else:
        categories = [c.strip() for c in (categories or []) if c and c.strip()]
        source_ids = [s.strip() for s in (source_ids or []) if s and s.strip()]
        if not categories and not source_ids:
            raise ScopeError(
                "A Custom Scan needs at least one source category or one "
                "specific source. Choose a scope, or run a General Scan."
            )
        bad_cats = [c for c in categories if c not in CATEGORIES]
        if bad_cats:
            raise ScopeError(
                "Unsupported source categor"
                + ("ies: " if len(bad_cats) > 1 else "y: ")
                + ", ".join(bad_cats)
                + ". Allowed: " + ", ".join(CATEGORIES) + "."
            )
        bad_srcs = [s for s in source_ids if s not in _BY_ID]
        if bad_srcs:
            raise ScopeError(
                "Unknown or unauthorized source"
                + ("s: " if len(bad_srcs) > 1 else ": ")
                + ", ".join(bad_srcs)
                + ". Only sources in the authorized registry may be scanned."
            )
        chosen: dict[str, SourceDef] = {}
        for src in sources_for_categories(categories):
            chosen[src.source_id] = src
        for sid in source_ids:
            chosen[sid] = _BY_ID[sid]
        selected = sorted(chosen.values(), key=lambda s: (s.category, s.source_id))
        selected_categories = sorted({s.category for s in selected},
                                     key=CATEGORIES.index)

    searchable = [s for s in selected if s.is_available]
    unavailable = [
        {
            "source_id": s.source_id,
            "name": s.name,
            "category": s.category,
            "category_label": CATEGORY_LABELS[s.category],
            "availability": s.availability,
            "reason": s.note or (
                "Source did not respond." if s.availability == "offline"
                else "Source is restricted and was intentionally not scanned."
            ),
        }
        for s in selected if not s.is_available
    ]

    if not searchable:
        raise ScopeError(
            "Every source in the selected scope is offline or restricted, so "
            "there is nothing to search. Widen the scope and try again."
        )

    return {
        "mode": mode,
        "categories": selected_categories,
        "selected_source_ids": [s.source_id for s in selected],
        "source_ids": [s.source_id for s in searchable],
        "sources": [s.to_dict() for s in searchable],
        "unavailable": unavailable,
        "simulated": True,
        "coverage_label": (
            "SIMULATED COVERAGE - offline authorized corpus only. Not "
            "exhaustive web coverage."
        ),
    }
