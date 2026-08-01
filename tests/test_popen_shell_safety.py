#!/usr/bin/env python3
"""
test_popen_shell_safety.py -- proves a real, execution-blocking bug is
fixed and guards against it recurring: Mininet's Node.popen() splits a
SINGLE STRING argument with plain Python .split() (whitespace-only, NOT
shell-aware) unless shell=True is explicitly passed. Any command relying on
bash -c '...' wrapping, embedded quotes (lftp's -e "...", sshd's -o '...'),
or shell redirects (2>logfile, >file) was silently broken without this --
naive .split() shreds quoted groups into malformed argv tokens and passes
redirect operators as literal positional arguments instead of interpreting
them.

This is a STATIC check (parses generators.py's source, doesn't need
Mininet installed): for every `.popen(` call site, if the command string
contains shell metacharacters that require real shell interpretation
(single/double quotes wrapping multi-word content, $(...), 2>, >, >>), the
same call must also pass shell=True. Catches this exact bug recurring if a
new generator function is added later without it.

Run: python3 tests/test_popen_shell_safety.py
"""
import re
import sys
from pathlib import Path

GENERATORS_PATH = Path(__file__).resolve().parent.parent / "traffic" / "generators.py"

SHELL_SIGNALS = [
    r"bash -c",
    r'-e ["\']',
    r"-o ['\"]",
    r"\$\(",
    r"2>",
    r"(?<!\w)>(?!\w)",
]


def find_popen_calls(source: str):
    calls = []
    for m in re.finditer(r"\.popen\(", source):
        start = m.start()
        depth = 0
        i = m.end() - 1
        while i < len(source):
            if source[i] == "(":
                depth += 1
            elif source[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        call_text = source[m.start():i + 1]
        has_shell_true = "shell=True" in call_text or "shell = True" in call_text
        calls.append((start, call_text, has_shell_true))
    return calls


def needs_shell(call_text: str) -> bool:
    return any(re.search(pattern, call_text) for pattern in SHELL_SIGNALS)


def run():
    source = GENERATORS_PATH.read_text()
    calls = find_popen_calls(source)

    all_ok = True
    n_needs_shell = 0
    n_correctly_flagged = 0

    print(f"=== Scanning {len(calls)} .popen() call sites in generators.py ===\n")
    for start, call_text, has_shell_true in calls:
        line_no = source[:start].count("\n") + 1
        requires_shell = needs_shell(call_text)
        if requires_shell:
            n_needs_shell += 1
            ok = has_shell_true
            n_correctly_flagged += 1 if ok else 0
            all_ok &= ok
            status = "PASS" if ok else "FAIL"
            print(f"  line {line_no}: uses shell syntax, shell=True present: "
                  f"{has_shell_true} -> {status}")
        else:
            print(f"  line {line_no}: plain args, no shell syntax needed "
                  f"(shell=True not required)")

    print(f"\n{n_correctly_flagged}/{n_needs_shell} shell-syntax-requiring "
          f"popen() calls correctly have shell=True")
    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    return all_ok


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    sys.exit(0 if ok else 1)
