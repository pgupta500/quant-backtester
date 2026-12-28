"""Smoke tests for the Streamlit app. Skipped when Streamlit isn't installed."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"


def run_app_with_sample_data(strategy: str) -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["source"] = "Sample file"  # No network in tests.
    app.run()
    app.sidebar.selectbox[0].set_value(strategy)
    app.run()
    return app


def test_app_shows_results_for_sample_data():
    app = run_app_with_sample_data("Buy and hold")

    assert not app.exception
    assert not app.error
    assert [header.value for header in app.subheader] == [
        "Equity curve",
        "Drawdown",
        "Metrics",
        "Trades",
    ]
    assert app.metric[2].value == "1"


def test_app_reports_invalid_settings():
    app = run_app_with_sample_data("Moving average crossover")
    app.sidebar.number_input[0].set_value(200)  # same as the long window
    app.run()

    assert not app.exception
    assert "must be smaller than" in app.error[0].value


def test_app_runs_with_position_sizing():
    app = run_app_with_sample_data("Buy and hold")
    app.sidebar.selectbox[1].set_value("Fixed fraction")
    app.run()

    assert not app.exception
    assert not app.error
    assert "50% fixed" in app.caption[0].value


def test_app_runs_with_risk_limits():
    app = run_app_with_sample_data("Buy and hold")
    stop_loss = next(
        box for box in app.sidebar.number_input if box.label == "Stop loss (%)"
    )
    stop_loss.set_value(0.5)
    app.run()

    assert not app.exception
    assert "Risk limits that fired" in [header.value for header in app.subheader]
