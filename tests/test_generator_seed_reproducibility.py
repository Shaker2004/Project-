#!/usr/bin/env python3
"""
test_generator_seed_reproducibility.py -- proves a real, medium-severity
gap found in an independent audit is fixed: gen_http/gen_https/gen_dns
previously used unseeded shell randomness (`shuf` with no seed support,
`awk 'BEGIN{srand(); ...}'` reseeded from wall-clock time on every loop
iteration) to control request timing and path/domain choice, even though
`seed` was threaded in from traffic/scheduler.py's per-run seed and logged
in experiment_log.csv as if it made the run reproducible. It didn't.

Fix: traffic/generators.py's `_write_seeded_sequence()` now pre-generates
the full (choice, sleep_interval) sequence with `random.Random(seed)` --
this test proves that function is actually seed-deterministic (same seed
-> identical file; different seed -> different file) rather than trying to
re-verify shell-level behavior (bash/awk/dig aren't necessarily available
in this sandbox).

Run: python3 tests/test_generator_seed_reproducibility.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "traffic"))
import generators  # noqa: E402


def _read_sequence(path):
    with open(path) as f:
        return f.read()


def test_same_seed_gives_identical_sequence():
    choices = ["index.html", "data.json", "large.jpg"]
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = f"{d}/seq1.txt", f"{d}/seq2.txt"
        generators._write_seeded_sequence(p1, seed=42, choices=choices,
                                           interval_lo=0.5, interval_hi=2.0,
                                           window_sec=90)
        generators._write_seeded_sequence(p2, seed=42, choices=choices,
                                           interval_lo=0.5, interval_hi=2.0,
                                           window_sec=90)
        seq1, seq2 = _read_sequence(p1), _read_sequence(p2)
        assert seq1 == seq2, "same seed must produce byte-identical sequences"
        assert len(seq1) > 0
        print(f"  [PASS] seed=42 reproduced identically across two runs "
              f"({seq1.count(chr(10))} events)")


def test_different_seed_gives_different_sequence():
    choices = ["index.html", "data.json", "large.jpg"]
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = f"{d}/seq1.txt", f"{d}/seq2.txt"
        generators._write_seeded_sequence(p1, seed=1, choices=choices,
                                           interval_lo=0.5, interval_hi=2.0,
                                           window_sec=90)
        generators._write_seeded_sequence(p2, seed=2, choices=choices,
                                           interval_lo=0.5, interval_hi=2.0,
                                           window_sec=90)
        assert _read_sequence(p1) != _read_sequence(p2), (
            "different seeds must produce different sequences")
        print("  [PASS] seed=1 vs seed=2 produce different sequences")


def test_sequence_covers_the_full_window():
    """The event count must be enough that the bash 'while read' loop won't
    exhaust the file (and fall back to restarting it) before window_sec
    elapses, for realistic interval bounds."""
    with tempfile.TemporaryDirectory() as d:
        p = f"{d}/seq.txt"
        window_sec, interval_lo = 90, 0.5
        generators._write_seeded_sequence(p, seed=7, choices=["a", "b"],
                                           interval_lo=interval_lo, interval_hi=2.0,
                                           window_sec=window_sec)
        lines = _read_sequence(p).strip().split("\n")
        total_min_time = len(lines) * interval_lo
        assert total_min_time >= window_sec, (
            f"sequence of {len(lines)} events at minimum interval "
            f"{interval_lo}s only covers {total_min_time}s, less than the "
            f"{window_sec}s window -- loop would exhaust and restart mid-window")
        print(f"  [PASS] {len(lines)} events comfortably covers a {window_sec}s window")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    test_same_seed_gives_identical_sequence()
    test_different_seed_gives_different_sequence()
    test_sequence_covers_the_full_window()
    print("\nAll checks PASS.")
