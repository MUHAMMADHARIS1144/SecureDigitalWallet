import pytest

from sdw.sources import (CATEGORIES, SOURCES, ScopeError, get_source,
                         resolve_scope)


def test_general_scan_covers_all_four_categories():
    s = resolve_scope("GENERAL")
    assert s["categories"] == list(CATEGORIES) and len(CATEGORIES) == 4
    cats = {x["category"] for x in s["sources"]}
    assert cats == set(CATEGORIES)


def test_general_ignores_narrowing_input():
    s = resolve_scope("GENERAL", categories=["dark_web"], source_ids=["sw_newswire"])
    assert s["categories"] == list(CATEGORIES)


def test_custom_by_category():
    s = resolve_scope("CUSTOM", categories=["dark_web"])
    assert s["categories"] == ["dark_web"]
    assert all(get_source(i).category == "dark_web" for i in s["source_ids"])


def test_custom_by_specific_sources_restricts_scope():
    s = resolve_scope("CUSTOM", source_ids=["sw_newswire", "sm_instagram"])
    assert sorted(s["source_ids"]) == ["sm_instagram", "sw_newswire"]
    assert s["categories"] == ["surface_web", "social_media"]


def test_custom_union_of_category_and_source():
    s = resolve_scope("CUSTOM", categories=["dark_web"], source_ids=["sw_newswire"])
    assert "sw_newswire" in s["source_ids"] and "dk_ti_leakfeed" in s["source_ids"]


def test_custom_requires_a_selection():
    with pytest.raises(ScopeError, match="at least one"):
        resolve_scope("CUSTOM")


@pytest.mark.parametrize("kw", [dict(categories=["mars_web"]),
                                dict(source_ids=["sw_hacker"]),
                                dict(source_ids=["../../etc/passwd"]),
                                dict(categories=["surface_web; DROP TABLE"])])
def test_custom_rejects_unauthorised_scope(kw):
    with pytest.raises(ScopeError):
        resolve_scope("CUSTOM", **kw)


def test_unknown_mode_rejected():
    with pytest.raises(ScopeError):
        resolve_scope("WEIRD")


def test_unavailable_sources_reported_separately_and_not_searched():
    s = resolve_scope("GENERAL")
    unavailable = {u["source_id"] for u in s["unavailable"]}
    assert {"sw_marketplace", "dw_archive", "dk_ti_pasteboard",
            "sm_privategroups"} <= unavailable
    assert unavailable.isdisjoint(s["source_ids"])
    assert all(u["reason"] for u in s["unavailable"])


def test_all_unavailable_scope_is_refused():
    with pytest.raises(ScopeError, match="nothing to search"):
        resolve_scope("CUSTOM", source_ids=["sw_marketplace"])


def test_private_groups_never_searchable():
    assert get_source("sm_privategroups").availability == "restricted"
    s = resolve_scope("CUSTOM", categories=["social_media"])
    assert "sm_privategroups" not in s["source_ids"]


def test_simulated_label_present_and_urls_are_unroutable():
    s = resolve_scope("GENERAL")
    assert s["simulated"] and "SIMULATED" in s["coverage_label"]
    for src in SOURCES:
        host = src.url_template.split("//")[1].split("/")[0]
        assert host.endswith((".example.com", ".example.org", ".example.net",
                              ".example.edu", ".example.social", ".invalid",
                              ".test", ".onion")), host
