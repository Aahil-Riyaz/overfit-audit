"""Audit the synthetic panel; there is no real market data or strategy."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from overfit_audit import audit

RULES = ["rule_a", "rule_b", "rule_c"]


def main() -> None:
    """Validate the panel and write machine- and human-readable reports."""
    returns = pd.read_csv("input.csv", index_col="decision_time")
    if returns.columns.tolist() != RULES or len(returns) != 48:
        raise ValueError("Expected 48 decisions and three synthetic rules")
    times = pd.to_datetime(returns.index, utc=True, errors="raise")
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Decision timestamps must be unique and increasing")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Expected only finite synthetic returns")
    report = audit(returns, n_boot=1000, pbo_blocks=8, seed=17)
    if report.n_obs != len(returns) or report.n_observed_trials != len(RULES):
        raise RuntimeError("Audit dimensions differed from the panel")
    if report.selected not in RULES or report.pbo is None:
        raise RuntimeError("Expected a selected rule and a PBO result")
    serialized = json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False)
    Path("audit.json").write_text(serialized + "\n", encoding="utf-8")
    Path("audit.md").write_text(report.to_markdown().rstrip() + "\n", encoding="utf-8")
    print("Audited 48 synthetic decisions across 3 rules")


if __name__ == "__main__":
    main()
