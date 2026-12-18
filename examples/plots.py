"""Save the synthetic quickstart's CSCV rank-logit histogram."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from quickstart import build_ma_trials

from overfit_audit import pbo


def _plot_logits(result: pbo.PBOResult) -> Figure:
    """Make a headless plot of the rank logits returned by Bailey et al.'s CSCV."""
    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.hist(result.logits, bins=30)
    ax.axvline(0, color="black", linestyle="--", label="Out-of-sample median")
    ax.set_xlabel("Out-of-sample rank logit")
    ax.set_ylabel("Number of splits")
    at_or_below_zero = np.count_nonzero(result.logits <= 0)
    ax.set_title(f"PBO: {result.pbo:.1%} ({at_or_below_zero}/{result.n_splits} splits)")
    ax.legend()
    return figure


def main() -> None:
    """Save the histogram from the synthetic quickstart dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("pbo-logits.png"))
    args = parser.parse_args()

    result = pbo.cscv(build_ma_trials(seed=0))
    _plot_logits(result).savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
