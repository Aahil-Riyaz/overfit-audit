"""Create a deterministic offline panel from a verified synthetic event log."""

import csv
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from rawseal import (
    ALL,
    DAY_MS,
    FakeClock,
    RawWriter,
    build_manifest,
    control_payload,
    iter_events,
    seal_pending,
    verify_chain,
    verify_coverage,
    verify_files,
)
from vintagelog import load
from vintagelog.store import Store

FIRST = datetime(2026, 11, 5, 13, tzinfo=UTC)
HOUR_MS = 3_600_000
REVISION_BOUNDARY = {
    datetime(2026, 11, 6, 8, tzinfo=UTC): 42.0,
    datetime(2026, 11, 6, 9, tzinfo=UTC): 45.0,
}


def write_panel(fixture: Path, target: Path) -> None:
    """Pair each synthetic observation with what was known at decision time."""
    vintages = load.rows(Store(fixture), "demo.index")
    rng = Random(17)
    clock = FakeClock(int(FIRST.timestamp() * 1000))
    days = sorted({(FIRST + timedelta(hours=i)).date().isoformat() for i in range(48)})
    with TemporaryDirectory(prefix="audit-demo-") as directory:
        archive = Path(directory)
        raw, state, manifests = (archive / p for p in ("raw", "state", "manifests"))
        with RawWriter(raw, state, clock=clock) as writer:
            for i in range(48):
                writer.append("control", ALL, control_payload("heartbeat"))
                writer.append(
                    "demo",
                    "synthetic",
                    {"noise": [rng.gauss(0, 0.01) for _ in range(3)]},
                )
                if i < 47:
                    clock.advance(HOUR_MS)
            writer.close_all()
        errors = seal_pending(raw, level=3, window_log=20, clock=clock).errors
        if errors:
            raise RuntimeError(f"Sealing failed: {errors}")
        clock.advance(DAY_MS)
        for day in days:
            manifest = build_manifest(
                raw,
                manifests,
                day,
                clock=clock,
                required_streams=["control", "demo"],
                strict=True,
            )
            errors = verify_files(archive, manifest) + verify_coverage(raw, day, manifest)
            if not manifest["completeness"]["complete"] or errors:
                raise RuntimeError(f"Incomplete archive for {day}: {errors}")
        if verify_chain(manifests):
            raise RuntimeError("Archive chain verification failed")
        records = []
        boundary_seen: dict[datetime, float] = {}
        for event in iter_events(raw, start_ms=0):
            if event.stream != "demo":
                continue
            timestamp = datetime.fromtimestamp(event.t / 1000, tz=UTC)
            if timestamp.microsecond:
                raise RuntimeError("Synthetic decisions should be at exact hours")
            known = load.as_of(vintages, timestamp, basis="observed")
            if known is None:
                raise RuntimeError(f"No known observation at {timestamp}")
            value = float(known["value_norm"])
            if timestamp in REVISION_BOUNDARY:
                boundary_seen[timestamp] = value
            noise = event.payload["noise"]
            # An observed value scales the toy series; it has no predictive role.
            records.append([timestamp.isoformat(), noise[0], noise[1] * value / 42.0, noise[2]])
    if len(records) != 48:
        raise RuntimeError(f"Expected 48 event rows, found {len(records)}")
    if boundary_seen != REVISION_BOUNDARY:
        raise RuntimeError(
            "Expected observed values of 42 at 08:00 and 45 at 09:00 UTC on Nov 6; "
            f"found {boundary_seen!r}"
        )
    with target.open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        out.writerow(["decision_time", "rule_a", "rule_b", "rule_c"])
        out.writerows(records)
    print("Verified 48 synthetic rows and the 42-to-45 observed revision boundary")


if __name__ == "__main__":
    write_panel(Path(sys.argv[1]), Path(__file__).parent / "input" / "input.csv")
