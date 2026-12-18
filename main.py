"""128 big numbers, divisor sums: read every /input/*.in file and write
the matching /output/*.out file.

Each input file holds N followed by N integers (<= 2^62 - 1); each output
file holds sigma(n) for every value, one per line, in input order.

Method: trial division by small primes, deterministic Miller-Rabin for
64-bit integers, and Brent's variant of Pollard's rho for the hard
composite remainder. A cache shared across files makes repeats free.
INPUT_DIR / OUTPUT_DIR environment variables override the default paths
(used for local testing; the harness defaults are /input and /output).
"""

import os
import sys
from math import gcd, isqrt
from pathlib import Path
from random import Random

# Deterministic Miller-Rabin bases, valid for all n < 2^64.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
_RNG = Random(0x5EED)


def _prime_chunks(limit: int = 10000) -> list[tuple[int, list[int]]]:
    """Primes up to `limit`, grouped into primorial chunks.

    One gcd(n, chunk_product) per chunk (a handful of C-level big-int
    ops) tells us whether n has any prime factor in that chunk, which
    beats ~1200 Python-level trial divisions per number.
    """
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    chunks: list[tuple[int, list[int]]] = []
    product, group = 1, []
    for p in (i for i, is_p in enumerate(sieve) if is_p):
        if product.bit_length() > 2048:
            chunks.append((product, group))
            product, group = 1, []
        product *= p
        group.append(p)
    if group:
        chunks.append((product, group))
    return chunks


_PRIME_CHUNKS = _prime_chunks()


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n: int) -> int:
    """Return a non-trivial factor of composite n (Brent's rho)."""
    if n % 2 == 0:
        return 2
    while True:
        y = _RNG.randrange(1, n)
        c = _RNG.randrange(1, n)
        m = 256  # gcd batch size; small factors are already stripped
        g = r = q = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n  # sign is irrelevant to the gcd
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(abs(x - ys), n)
        if g != n:
            return g
        # Degenerate polynomial for this n; retry with fresh constants.


def _factor(n: int, out: dict[int, int]) -> None:
    if n == 1:
        return
    if is_prime(n):
        out[n] = out.get(n, 0) + 1
        return
    root = isqrt(n)
    if root * root == n:
        # Perfect square (e.g. p^2 for a large prime p): factor the root
        # once and double its exponents instead of letting rho grind.
        sub: dict[int, int] = {}
        _factor(root, sub)
        for p, e in sub.items():
            out[p] = out.get(p, 0) + 2 * e
        return
    d = _pollard_brent(n)
    _factor(d, out)
    _factor(n // d, out)


def sigma(n: int) -> int:
    """Sum of positive divisors of n; sigma(0) is reported as 0."""
    if n <= 1:
        return n if n == 1 else 0
    factors: dict[int, int] = {}
    rest = n
    for product, primes in _PRIME_CHUNKS:
        if rest == 1 or primes[0] * primes[0] > rest:
            break
        if gcd(rest, product) == 1:
            continue  # no prime factor from this chunk
        for p in primes:
            if p * p > rest:
                break
            while rest % p == 0:
                factors[p] = factors.get(p, 0) + 1
                rest //= p
    if rest > 1:
        _factor(rest, factors)
    result = 1
    for p, e in factors.items():
        result *= (pow(p, e + 1) - 1) // (p - 1)
    return result


_CACHE: dict[int, int] = {}


def solve_bytes(data: bytes) -> str:
    tokens = data.split()
    if not tokens:
        return ""
    values = list(map(int, tokens))
    # Spec format: first token is N, followed by N integers. If the stream
    # does not fit that shape, treat every token as a value instead.
    if len(values) - 1 >= values[0]:
        values = values[1 : 1 + values[0]]
    lines = []
    for v in values:
        ans = _CACHE.get(v)
        if ans is None:
            ans = _CACHE[v] = sigma(abs(v))
        lines.append(str(ans))
    return "\n".join(lines) + ("\n" if lines else "")


def main() -> int:
    in_dir = Path(os.environ.get("INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = sorted(in_dir.glob("*.in"))
    if not inputs:
        print(f"no .in files found in {in_dir}", file=sys.stderr)
        return 1
    for path in inputs:
        result = solve_bytes(path.read_bytes())
        tmp = out_dir / ("." + path.stem + ".out.tmp")
        tmp.write_text(result, encoding="utf-8")
        tmp.replace(out_dir / (path.stem + ".out"))  # atomic per file
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
