"""Smoke test for the synthetic weather forecasting example."""

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "probabilistic_forecasts.py"


def test_probabilistic_forecasts_runs_offline(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Log loss: 64 days, 3 trials" in result.stdout
    assert "Brier: 64 days, 3 trials" in result.stdout
    assert result.stdout.count("Reality Check p-value:") == 2
    assert result.stdout.count("StepM discoveries:") == 2
    assert result.stdout.count("(70 splits)") == 2
