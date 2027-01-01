"""The quick-start example in README.md must run and print what it shows."""

import runpy
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"


def test_quickstart_runs_and_matches_the_readme(capsys):
    main = runpy.run_path(str(EXAMPLE))["main"]

    table = main()

    printed = capsys.readouterr().out
    assert "MA crossover (50/200)" in printed
    assert len(table) == 5
    # The numbers quoted in README.md:
    assert table.loc["BuyAndHold", "total_return"] == pytest.approx(0.424, abs=5e-4)
    assert table.loc["BuyAndHold", "max_drawdown"] == pytest.approx(-0.324, abs=5e-4)
    crossover = table.loc["MA crossover (50/200)"]
    assert crossover["total_return"] == pytest.approx(0.215, abs=5e-4)
    assert crossover["max_drawdown"] == pytest.approx(-0.158, abs=5e-4)
