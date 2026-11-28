"""Tests for the risk lookup the app shows next to each detection (F3)."""

from pathlib import Path

import pandas as pd
import pytest

from src.risk import lookup_risk, nearest_measured, risk_level

SUMMARY = pd.read_csv(Path(__file__).resolve().parent.parent / "results" / "summary.csv")


@pytest.mark.parametrize("rate, level", [(1.0, "Low"), (0.70, "Low"), (0.6999, "Medium"),
                                         (0.40, "Medium"), (0.3999, "High"), (0.0, "High")])
def test_risk_level_thresholds(rate, level):
    assert risk_level(rate) == level


def test_nearest_measured_breaks_ties_upward():
    measured = [1, 3, 5]
    assert [nearest_measured(s, measured) for s in range(6)] == [1, 1, 3, 3, 5, 5]


def test_none_is_low_and_shows_clean_success():
    out = lookup_risk("none", 0, SUMMARY)
    assert out["level"] == "Low" and out["success_rate"] == pytest.approx(0.85) and out["note"] == ""


def test_measured_severity_uses_its_own_row():
    out = lookup_risk("motion_blur", 1, SUMMARY)
    assert out["success_rate"] == pytest.approx(0.40) and out["level"] == "Medium"
    assert out["measured_severity"] == 1 and out["note"] == ""
    assert lookup_risk("low_light", 5, SUMMARY)["level"] == "High"
    assert lookup_risk("low_light", 3, SUMMARY)["level"] == "Low"


def test_unmeasured_severity_says_so():
    out = lookup_risk("fog", 4, SUMMARY)
    assert out["measured_severity"] == 5 and out["level"] == "High"
    assert "Severity 4 was not run" in out["note"]


def test_every_detector_output_has_a_readout():
    for kind in ("motion_blur", "defocus_blur", "low_light", "fog"):
        for severity in range(1, 6):
            assert lookup_risk(kind, severity, SUMMARY)["level"] in {"Low", "Medium", "High"}
    with pytest.raises(ValueError):
        lookup_risk("rain", 2, SUMMARY)
