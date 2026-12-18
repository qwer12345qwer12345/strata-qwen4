"""Small independent examples for the algorithm notes. No engine or GPU calls."""
import math
import random
from itertools import groupby


def check_selection():
    rng = random.Random(9)
    for n in (1, 3, 4, 5, 15, 16, 17, 2048, 2050, 2051, 2052, 4099):
        # Ties are intentional. Compare weighted blocks with explicit cells.
        groups = [(rng.randrange(5), range(i, i + 4)) for i in range(0, n - n % 4, 4)]
        if n % 4:
            groups.append((10**9, range(n - n % 4, n)))
        width = min(n, 2048 + 3)
        ranked = sorted((-score, i) for score, ids in groups for i in ids)
        remaining = width
        chosen = []
        for score, tied in groupby(sorted(groups, key=lambda g: -g[0]), key=lambda g: g[0]):
            cells = [i for _, ids in tied for i in ids]
            chosen.extend(cells[:remaining])
            remaining -= min(len(cells), remaining)
            if not remaining:
                break
        assert sorted(chosen) == sorted(i for _, i in ranked[:width])
    assert divmod(15 + 4, 4) == (4, 3)
    assert divmod(15 + 2, 4) == (4, 1)


def check_attention():
    scores, values = [1000, 998, -20, 1001, 997], [1, 7, -2, 0, 4]

    def partial(s, v):
        m = max(s)
        weights = [math.exp(x - m) for x in s]
        return m, sum(weights), sum(a * b for a, b in zip(weights, v))

    peak, mass, total = partial(scores, values)
    for i in range(1, len(scores)):
        chunks = partial(scores[:i], values[:i]), partial(scores[i:], values[i:])
        numerator = sum(math.exp(m - peak) * a for m, _, a in chunks)
        denominator = sum(math.exp(m - peak) * z for m, z, _ in chunks)
        assert math.isclose(numerator / denominator, total / mass, rel_tol=1e-14)


def check_state():
    # One value column. A unit key and beta=1 replace its prediction.
    k, state, value = (0.6, 0.8), (2, 4), 7
    read = lambda v: sum(x * y for x, y in zip(k, v))
    decayed = [0.5 * x for x in state]
    for beta in (0, 1):
        updated = [d + x * beta * (value - read(decayed)) for d, x in zip(decayed, k)]
        assert math.isclose(read(updated), value if beta else read(decayed))
    # Zero injection is a residual add on every HC stream.
    sigmoid = lambda x: 1 / (1 + math.exp(-x))
    assert [r + 2 * sigmoid(0 / 4) * 3 for r in range(4)] == [3, 4, 5, 6]
    # PLE predicted prefix: equal common rows do not imply full coverage.
    rows = list(range(16 * 3))
    covers = lambda p, a: bool(a) and p[:len(a)] == a
    assert covers(rows, rows[:32]) and not covers(rows[:32], rows)
    assert not covers(rows, rows[:-1] + [-1]) and not covers(rows, [])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    check_selection()
    check_attention()
    check_state()
    print('PASS: cell selection, chunk merge, GDN, HC, PLE')
