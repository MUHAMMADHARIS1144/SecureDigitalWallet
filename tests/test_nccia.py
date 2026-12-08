import ast
from pathlib import Path

from sdw.nccia import (NCCIA_PORTAL_URL, build_handoff, consent_statement,
                       required_disclosures)

SRC = Path(__file__).resolve().parent.parent / "sdw" / "nccia.py"


def test_handoff_never_transmits():
    h = build_handoff("B1", "S1", "alice", 3, False, "ab" * 32)
    assert h["transmitted"] is False and h["simulated"] is True
    assert h["status"] == "SIMULATED_READY_FOR_USER_SUBMISSION"
    assert "NOTHING WAS TRANSMITTED" in h["transmission_note"]
    assert h["reference"].startswith("SDW-SIM-")
    assert h["portal_url"] == NCCIA_PORTAL_URL


def test_nccia_module_has_no_network_capability():
    """The handoff module must not even be able to open a socket."""
    tree = ast.parse(SRC.read_text())
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            imported.add(n.module.split(".")[0])
    assert imported.isdisjoint({"socket", "urllib", "requests", "http", "httpx",
                                "smtplib", "ftplib", "aiohttp", "subprocess"})


def test_references_are_unique():
    refs = {build_handoff("B", "S", "u", 1, False, "0" * 64)["reference"]
            for _ in range(50)}
    assert len(refs) == 50


def test_consent_mentions_gps_only_when_present():
    assert "GPS" not in consent_statement(2, False)
    assert "GPS" in consent_statement(2, True)


def test_consent_states_user_files_it_themselves_and_score_caveats():
    t = consent_statement(5, False)
    assert "will NOT submit" in t
    assert "not a validated identity match" in t
    assert "not proof" in t


def test_disclosures_cover_required_limitations():
    d = " ".join(required_disclosures())
    for phrase in ("SIMULATED", "not a validated identity match", "percentage of "
                   "manipulated pixels", "uploader identity", "deanonymise"):
        assert phrase in d
