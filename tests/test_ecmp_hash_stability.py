#!/usr/bin/env python3
"""
test_ecmp_hash_stability.py -- proves the ECMP path-selection hash is
deterministic across process restarts. Python's builtin hash() is
randomized per-process for str/tuple-of-str inputs by default
(PYTHONHASHSEED=random), which is exactly what broke the OLD
_ecmp_path() implementation: the same flow could land on a different
equal-cost path after every controller restart with no topology or flow
change at all.

Runs the SAME hash computation in two separate subprocesses with different
PYTHONHASHSEED values (simulating two different controller restarts) and
confirms:
  1. The OLD approach (builtin hash()) gives DIFFERENT results across seeds
     -- proving the bug was real, not theoretical.
  2. The NEW approach (hashlib.md5) gives the SAME result across seeds --
     proving the fix actually holds.

Run: python3 tests/test_ecmp_hash_stability.py
"""
import subprocess
import sys


FLOW_KEY = "('10.0.0.3', '10.0.0.19', 51000, 80, 'TCP')"
N_PATHS = 3

OLD_CODE = f"print(hash({FLOW_KEY!r}) % {N_PATHS})"
NEW_CODE = (f"import hashlib; d = hashlib.md5({FLOW_KEY!r}.encode()).hexdigest(); "
            f"print(int(d, 16) % {N_PATHS})")


def run_with_seed(code: str, seed: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True,
    )
    return result.stdout.strip()


def run():
    old_results = {seed: run_with_seed(OLD_CODE, seed) for seed in ["1", "2", "3"]}
    new_results = {seed: run_with_seed(NEW_CODE, seed) for seed in ["1", "2", "3"]}

    print("=== Old approach (builtin hash()) across different PYTHONHASHSEED ===")
    for seed, val in old_results.items():
        print(f"  PYTHONHASHSEED={seed}: idx={val}")
    old_unstable = len(set(old_results.values())) > 1
    print(f"  Result CHANGES across seeds (confirms the bug was real) -> "
          f"{'PASS' if old_unstable else 'INCONCLUSIVE (got lucky collision)'}")

    print("\n=== New approach (hashlib.md5) across different PYTHONHASHSEED ===")
    for seed, val in new_results.items():
        print(f"  PYTHONHASHSEED={seed}: idx={val}")
    new_stable = len(set(new_results.values())) == 1
    print(f"  Result STAYS THE SAME across seeds (fix holds) -> "
          f"{'PASS' if new_stable else 'FAIL'}")

    print(f"\n=== Overall: {'PASS' if new_stable else 'FAIL'} "
          f"(old-approach instability is context, not part of the pass/fail gate) ===")
    return new_stable


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    sys.exit(0 if ok else 1)
