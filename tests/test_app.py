"""Smoke tests for the Streamlit app (F3). Run in the app environment, which has Streamlit:

    .venv/bin/python -m pytest tests/test_app.py

They are skipped in the simulation environment, which doesn't install Streamlit.
"""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = "../app/streamlit_app.py"  # resolved against this file


@pytest.fixture
def app():
    # Every tab renders on each run, so one run exercises the detector too.
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def test_all_tabs_render(app):
    assert [t.label for t in app.tabs] == [
        "Explore corruptions", "Results", "Rollouts", "Check an image", "About"
    ]


def test_slider_covers_every_severity_and_kind(app):
    for kind in ("motion_blur", "defocus_blur", "low_light", "fog"):
        app.selectbox(key="explore_kind").set_value(kind).run()
        for severity in range(6):
            app.slider(key="explore_severity").set_value(severity).run()
            assert not app.exception, (kind, severity, app.exception)


def test_check_tab_reports_detection_and_risk(app):
    app.selectbox(key="check_kind").set_value("low_light").run()
    app.slider(key="check_severity").set_value(5).run()
    markdown = " ".join(m.value for m in app.markdown)
    assert "Detected: Low light, severity 5" in markdown
    assert any("Risk: High" in e.value for e in app.error)


def test_check_tab_clean_sample_is_low_risk(app):
    app.selectbox(key="check_kind").set_value("none").run()
    markdown = " ".join(m.value for m in app.markdown)
    assert "Detected: None (clean)" in markdown
    assert any("Risk: Low" in s.value for s in app.success)
