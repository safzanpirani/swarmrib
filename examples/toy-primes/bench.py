"""Correctness check plus timing. Prints `METRIC ms=<best of 3>` or exits 1.

Each timed call runs in a fresh interpreter with a different n, so a version
that caches results between calls gains nothing.
"""

import os
import subprocess
import sys

from primes import count_primes

KNOWN = {0: 0, 1: 0, 2: 0, 3: 1, 10: 4, 100: 25, 1000: 168, 10007: 1229, 100000: 9592, 300000: 25997}

for n, want in KNOWN.items():
    got = count_primes(n)
    if got != want:
        print(f"WRONG count_primes({n}) = {got}, want {want}")
        sys.exit(1)

TIMED = "import time; t0 = time.perf_counter(); from primes import count_primes; count_primes({n}); print(time.perf_counter() - t0)"
HERE = os.path.dirname(os.path.abspath(__file__))  # -c looks for primes.py in the working directory
best = min(float(subprocess.check_output([sys.executable, "-c", TIMED.format(n=300000 + r)], text=True, cwd=HERE)) for r in range(3))
print(f"METRIC ms={best * 1000:.2f}")
