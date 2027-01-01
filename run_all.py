#!/usr/bin/env python3
"""
Run all seven mechanism demos in sequence and print a one-line verdict
for each: exit status plus the last lines of its output.

Usage:  python run_all.py
Needs:  numpy (and nothing else).
"""
import subprocess
import sys
import time
from pathlib import Path

MODULES = [
    ("isoperimetric-dialogue", "iso_monitor.py"),
    ("insight-tunneling", "ite.py"),
    ("usd", "usd.py"),
    ("computational-residue", "residue.py"),
    ("isoperimetric-separation", "lgd.py"),
    ("mortal-oracle", "oracle.py"),
    ("kairos", "kairos.py"),
]

ROOT = Path(__file__).resolve().parent


def main() -> int:
    failures = 0
    for dirname, script in MODULES:
        path = ROOT / dirname / script
        print(f"\n===== {dirname} / {script} =====", flush=True)
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True, text=True, timeout=600,
        )
        dt = time.time() - t0
        out = (proc.stdout or "").rstrip()
        tail = "\n".join(out.splitlines()[-6:]) if out else "(no stdout)"
        print(tail)
        if proc.returncode != 0:
            failures += 1
            print(f"--- FAILED (exit {proc.returncode}, {dt:.1f}s)")
            err = (proc.stderr or "").rstrip()
            if err:
                print("\n".join(err.splitlines()[-8:]))
        else:
            print(f"--- OK ({dt:.1f}s)")
    print("\n==================================")
    print(f"done: {len(MODULES) - failures}/{len(MODULES)} modules ran clean")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
