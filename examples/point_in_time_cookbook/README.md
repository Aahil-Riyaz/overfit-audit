# An offline, point-in-time audit cookbook

This example connects four tools without market data, accounts, or network access at run time. It uses 48 hourly synthetic decision times and three seeded noise series. These are not trading rules; the point is data provenance and reproducibility, not performance.

1. **Rawseal** writes and seals synthetic events with a deterministic clock. The script verifies the manifest chain, file contents, and completeness before replaying the events.
2. **Vintagelog** provides a synthetic revised series. Each replayed event joins only the observation available at that event's UTC decision time, using the observed basis. One toy series is rescaled by that known value; the value is not used as a predictor. The panel includes both the original value, 42, and the later observed revision, 45.
3. **Reprojob** copies the input directory to an isolated working directory, invokes the audit script, and records a manifest, logs, and two output files.
4. **Overfit Audit** validates and audits the panel with a fixed seed and produces JSON and Markdown. Comparing the two reports across identical runs checks the outputs without assuming machine metadata and timings in the two Reprojob manifests are identical.

## Run locally

Use Python 3.11+ on Linux or macOS, with the four packages installed in the same environment. Provide the path to Vintagelog's published synthetic `examples/quickstart-store` checkout fixture (Synthetic quickstart series, CC0-1.0; no live provider calls). Use an empty output path for each run.

From this example's directory:

```bash
python generate_input.py /path/to/vintagelog/examples/quickstart-store
python -m reprojob run cookbook --root "$PWD" --jobs-dir "$PWD/jobs" --out "$PWD/out/first"
python -m reprojob run cookbook --root "$PWD" --jobs-dir "$PWD/jobs" --out "$PWD/out/second"
cmp out/first/results/input/audit.json out/second/results/input/audit.json
cmp out/first/results/input/audit.md out/second/results/input/audit.md
```

The first command reports 48 synthetic rows and both observed vintages. Both runs should report exit code 0. Inspect `out/first/manifest.json` for execution provenance and `out/first/results/input/audit.md` for the human-readable audit. The generated CSV and run outputs are not source fixtures.
