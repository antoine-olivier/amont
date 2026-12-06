"""Unit tests for Vigicrues bulletin parsing, GeoJSON level parsing, and safety quarantine."""
from __future__ import annotations

from amont.vigicrues import _extract_bulletin_fields, _strip_html


def test_extract_bulletin_fields_handles_beta_schema_and_html():
    raw = {
        "version": "Beta 0.2a",
        "CdEntVigiCru": 18,
        "NomEntVigiCru": "Rhône amont-Saône",
        "InfoVigiCru": {
            "DtHrInfoVigiCru": "2026-12-06T14:00:00+01:00",
            "NivInfoVigiCru": 2,
            "Qualification": "<p>Crue <b>modérée</b> sur l'Ain.</p>",
            "Situation": "Montée lente<br/>en cours.",
        },
    }
    out = _extract_bulletin_fields(raw, "18")
    assert out["spc_name"] == "Rhône amont-Saône"
    assert out["issued"] == "2026-12-06T14:00:00+01:00"
    assert out["level_num"] == 2
    assert "Crue modérée sur l'Ain." in out["raw_text"]
    assert "Montée lente\nen cours." in out["raw_text"]


def test_extract_bulletin_fields_falls_back_to_monitored_reaches():
    raw = {
        "CdEntVigiCru": 18,
        "NomEntVigiCru": "Rhône amont-Saône",
        "FilsBoitEntVigiCru": [
            {"CdEntVigiCru": "RS130", "NomEntVigiCru": "Haut Rhône en amont du Guiers"},
            {"CdEntVigiCru": "RS50", "NomEntVigiCru": "Ain"},
        ],
    }
    out = _extract_bulletin_fields(raw, "18")
    assert out["level_num"] == 1
    assert "Haut Rhône en amont du Guiers" in out["raw_text"]
    assert "Ain" in out["raw_text"]


def test_strip_html_normalizes_tags_and_breaks():
    assert _strip_html("<div>Alpha<br>Beta</div><p>Gamma</p>") == "Alpha\nBeta Gamma"
