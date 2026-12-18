"""Deterministic scalar checks, independent of the GPU implementation."""
import json
import math
import random


def transform(x):
    a = list(x)
    masks = (0xe3a2dcf0, 0x1ec60230, 0x790b8161, 0x016c4a3a)
    for i in range(len(a)):
        if masks[i // 32] & (1 << (i % 32)):
            a[i] = -a[i]
    for level in range(7):
        bit = 1 << level
        for i in range(128):
            if not i & bit:
                u, v = a[i], a[i + bit]
                a[i], a[i + bit] = u + v, u - v
    return [v / math.sqrt(128) for v in a]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def check():
    for b in range(-32639, 32640):
        h = (b + 128) // 256
        low = b - 256 * h
        assert -128 <= h <= 127 and -128 <= low <= 127
        assert 256 * h + low == b
    assert 128 * 127 * 32639 < 2**31
    rng = random.Random(9)
    errors = [0., 0.]
    score_sse = [0.] * 4
    for _ in range(256):
        x, y = ([rng.gauss(0, 1) for _ in range(128)] for _ in range(2))
        a = transform(x)
        assert abs(dot(x, y) - dot(a, transform(y))) < 1e-10
        d = max(map(abs, a)) / 127
        u = [round(v / d) for v in a]
        ls = dot(a, u) / dot(u, u)
        pair = [sum((v - s * q)**2 for v, q in zip(a, u)) for s in (d, ls)]
        assert pair[1] <= pair[0] + 1e-12
        errors = [e + p for e, p in zip(errors, pair)]
        # One factor removed per control, before head reduction and ReLU.
        for i in range(4):
            k, q = (x, y) if i == 1 else (a, transform(y))
            scale = max(map(abs, k)) / 127
            codes = [round(v / scale) for v in k]
            if i != 2:
                scale = dot(k, codes) / dot(codes, codes)
            beta = max(map(abs, q)) / 32639
            bq = [round(v / beta) for v in q]
            if i == 3:
                bq = [256 * ((v + 128) // 256) for v in bq]
            score_sse[i] += (scale * beta * dot(codes, bq) - dot(x, y))**2
    missed = 0
    for groups in range(129):
        for height in range(1, 65):
            visited = [g for y in range(height) for g in range(y, groups, height)]
            assert sorted(visited) == list(range(groups))
            missed += int(groups > height)
    indices = [32 * (j // 4 + offset) + 8 * (j % 4) + i
               for j in range(128) for offset in (0, 32) for i in range(8)]
    assert sorted(indices) == list(range(2048))
    for p in range(4098):
        assert 16 * (p // 16) <= p <= 16 * ((p + 15) // 16)
    prediction, actual = [2, 3, 5], [2, 3, 5, 7]
    assert all(a == b for a, b in zip(prediction, actual))
    assert prediction[:len(actual)] != actual
    # Synthetic MiB. A 12-slot request breaks the reserve. A 4-slot
    # request can exceed its count despite satisfying the byte bound.
    free, reserve, cost = 1024, 384, 80
    capacity = (free - reserve) // cost
    assert min(12, free // cost) * cost > free - reserve
    assert min(4, capacity) == 4 < capacity
    # Gaussian generation uses platform libm. Discard sub-picounit noise
    # when serializing sums, after all checks at full precision.
    score_sse = [round(e, 10) for e in score_sse]
    errors = [round(e, 10) for e in errors]
    return dict(dot_sse=dict(zip(('full', 'no_rotation', 'no_ls', 'no_low_byte'), score_sse)),
                split_values=65279, rotated_pairs=256, key_sse_absmax=errors[0],
                key_sse_ls=errors[1], grids=129 * 64, one_pass_incomplete=missed,
                fixed_k_indices=len(indices), budget_slots=capacity)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable assertions')
    print(json.dumps(check(), indent=2))
