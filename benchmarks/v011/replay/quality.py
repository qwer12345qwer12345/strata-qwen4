"""Compare 2 x 2048 forced positions per arm. Never emit text, IDs or raw logits."""
from pathlib import Path
import sys
import math
from array import array


def read(prefix):
    logits = array("f")
    logits.frombytes(prefix.with_suffix(".first.0").read_bytes())
    if sys.byteorder != "little":
        logits.byteswap()
    assert len(logits) == 248320 and all(map(math.isfinite, logits))
    m = max(logits)
    scale = m + math.log(math.fsum(math.exp(v - m) for v in logits))
    with prefix.with_suffix(".lp").open() as f:
        rows = [list(map(float, line.split()[:4])) for line in f if line.strip()]
    assert len(rows) == 4096
    assert all(math.isfinite(r[2]) and r[2] <= 0 for r in rows)
    assert all(rows[i][:2] == rows[i + 2048][:2] and rows[i][0] == rows[0][0] + i for i in range(2048))
    return [v - scale for v in logits], rows


def kl(a, b):
    return math.fsum(math.exp(x) * (x - y) for x, y in zip(a, b))


def compare(folder):
    x, a = read(folder / "p34-s2")
    y, b = read(folder / "p34-s3")
    assert all(r[:2] == s[:2] for r, s in zip(a, b))
    print("first KL(2||3), KL(3||2)", kl(x, y), kl(y, x))
    for name, rows in [("s2", a), ("s3", b)]:
        print(name, "repeat disagreements", sum(r[3] != s[3] for r, s in zip(rows, rows[2048:])))
        for i in [0, 2048]:
            batch = rows[i:i + 2048]
            print(name, i // 2048, "PPL", math.exp(-math.fsum(r[2] for r in batch) / len(batch)),
                  "top1", sum(r[1] == r[3] for r in batch))
    for i in [0, 2048]:
        print("between arms", i // 2048, sum(r[3] != s[3] for r, s in zip(a[i:i + 2048], b[i:i + 2048])))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
