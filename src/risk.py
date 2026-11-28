"""Map a detected (kind, severity) to SmolVLA's measured success and a risk level (F3).

Rules from docs/FINAL_PLAN.md: success >= 70% is Low, 40-70% is Medium, below 40% is High, and
"none" is Low. The sweep measured severities 1, 3 and 5 only, so other severities use the nearest
measured one, and the readout says so.
"""

import pandas as pd

LOW_AT = 0.70
MEDIUM_AT = 0.40


def risk_level(success_rate: float) -> str:
    """Return Low, Medium or High for a measured success rate in [0, 1]."""
    if success_rate >= LOW_AT:
        return "Low"
    if success_rate >= MEDIUM_AT:
        return "Medium"
    return "High"


def nearest_measured(severity: int, measured: list[int]) -> int:
    """Return the measured severity closest to `severity`.

    Severities 2 and 4 sit exactly between two measured ones. They take the higher neighbor,
    because the readout is a warning, and overstating risk is the safer error.
    """
    return min(measured, key=lambda s: (abs(s - severity), -s))


def lookup_risk(kind: str, severity: int, summary: pd.DataFrame) -> dict:
    """Return the risk readout for one detection.

    summary is results/summary.csv. Returns level, success_rate, ci_low, ci_high, n,
    measured_severity, and note (empty unless a nearby severity stood in).
    """
    rows = summary[(summary["camera"] == "both") & (summary["policy"] == "smolvla")]
    if kind == "none":
        row = rows[rows["corruption"] == "none"].iloc[0]
        return _readout("Low", row, 0, "")

    kind_rows = rows[rows["corruption"] == kind]
    if kind_rows.empty:
        raise ValueError(f"No SmolVLA results for {kind!r} in the summary.")
    measured = sorted(int(s) for s in kind_rows["severity"])
    used = nearest_measured(severity, measured)
    row = kind_rows[kind_rows["severity"] == used].iloc[0]
    note = "" if used == severity else (
        f"Severity {severity} was not run; showing the nearest measured severity, {used}."
    )
    return _readout(risk_level(float(row["success_rate"])), row, used, note)


def _readout(level: str, row: pd.Series, used: int, note: str) -> dict:
    """Pack one summary row into the readout dict."""
    return {
        "level": level,
        "success_rate": float(row["success_rate"]),
        "ci_low": float(row["ci_low"]),
        "ci_high": float(row["ci_high"]),
        "n": int(row["n"]),
        "measured_severity": used,
        "note": note,
    }
