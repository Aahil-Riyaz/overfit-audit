# An offline, point-in-time audit cookbook

This example connects four tools without market data, accounts, or network access at run time. It uses 48 hourly synthetic decision times and three seeded noise series. These are not trading rules; the point is data provenance and reproducibility, not performance.

1. **Rawseal** writes and seals synthetic events with a deterministic clock. The script verifies the manifest chain, file contents, and completeness before replaying the events.
2. **Vintagelog** provides a synthetic revised series. Each replayed event joins only the observation available at that event's UTC decision time, using the observed basis. One toy series is rescaled by that known value; the value is not used as a predictor. The panel includes both the original value, 42, and the later observed revision, 45.
3. **Reprojob** copies the input directory to an isolated working directory, invokes the audit script, and records a manifest, logs, and two output files.
4. **Overfit Audit** validates and audits the panel with a fixed seed and produces JSON and Markdown. Comparing the two reports across identical runs checks the outputs without assuming machine metadata and timings in the two Reprojob manifests are identical.

## Run locally

Use Python 3.11+ on Linux or macOS. The versions below were tested on Linux with Python 3.12. The package install and the fixture checkout need network access once; the example itself runs locally. The fixture is Vintagelog's **Synthetic quickstart series** (CC0-1.0), pinned to its release tag.

From this example's directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install rawseal==0.2.0 vintagelog==0.1.2 reprojob==0.1.0 overfit-audit==0.3.0
FIXTURE_DIR="$(mktemp -d)"
git clone --depth 1 --branch v0.1.2 https://github.com/javadzareei/vintagelog.git "$FIXTURE_DIR/vintagelog"

python generate_input.py "$FIXTURE_DIR/vintagelog/examples/quickstart-store"
python -m reprojob run cookbook --root "$PWD" --jobs-dir "$PWD/jobs" --out "$PWD/out/first"
python -m reprojob run cookbook --root "$PWD" --jobs-dir "$PWD/jobs" --out "$PWD/out/second"
cmp out/first/results/input/audit.json out/second/results/input/audit.json
cmp out/first/results/input/audit.md out/second/results/input/audit.md
```

The generator checks all 48 synthetic rows and verifies that the observed value is 42 at 08:00 UTC and 45 at 09:00 UTC on November 6, 2026. Use fresh output paths when repeating the example. Both runs should report exit code 0. Inspect `out/first/manifest.json` for execution provenance and `out/first/results/input/audit.md` for the human-readable audit. The generated CSV and run outputs are not source fixtures.
