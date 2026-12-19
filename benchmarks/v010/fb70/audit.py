"""Report repeat rates and compare verifier times on common width support."""
import csv
from collections import defaultdict
from pathlib import Path

root = Path(__file__).parent


def read(name):
    with (root / name).open(encoding='utf-8') as src:
        return list(csv.DictReader(src))


def report(name):
    by_run = defaultdict(list)
    for r in read(name + '-width.csv'):
        by_run[r['run']].append(r)
    decode = read('decode-' + name + '.csv')
    assert set(by_run) == {r['run'] for r in decode}
    pooled = defaultdict(int)
    for r in decode:
        seen = set()
        for w in by_run[r['run']]:
            assert w['arm'] == r['variant'] and w['tokens'] == r['tokens']
            assert w['T'] not in seen
            seen.add(w['T'])
            pooled[w['T']] += int(w['windows'])
        assert sum(int(w['windows']) for w in by_run[r['run']]) == int(r['windows'])
    support = set.intersection(*({w['T'] for w in rows} for rows in by_run.values()))
    n = sum(pooled[t] for t in support)
    assert n > 0
    print('widths', sorted(support), 'coverage', n, '/', sum(pooled.values()))
    print('run arm tps repeated16% bypass verify_ms_at_pooled_widths')
    for r in decode:
        rows = by_run[r['run']]
        mean = sum(pooled[w['T']] * float(w['verify_ms']) for w in rows if w['T'] in support) / n
        dup = int(rows[0]['repeated16']) / (int(rows[0]['tokens']) - 15)
        print(r['run'], r['variant'], r['decode_tps'], round(100 * dup, 2), rows[0]['bypass'], round(mean, 3))


if __name__ == '__main__':
    for name in ('audit32', 'audit96', 'context'):
        print(name)
        report(name)
