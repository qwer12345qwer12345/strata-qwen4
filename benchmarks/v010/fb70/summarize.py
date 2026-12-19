"""Check sanitized cold decode samples, then report medians within each arm."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(path):
    with path.open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    assert rows and len({r['job'] for r in rows}) == 1
    assert len({r['sha256'] for r in rows}) == 1
    assert len({r['run'] for r in rows}) == len(rows)
    assert len({r['prompt_sha256'] for r in rows}) == 1
    arms = defaultdict(list)
    for row in rows:
        assert row['passed'] == row['cache_valid'] == 'True'
        assert min(float(row[k]) for k in ('ms_window', 'tokens', 'decode_tps')) > 0
        arms[row['variant']].append(row)
    assert len({len(v) for v in arms.values()}) == 1
    fields = ['decode_tps', 'prefill_tps', 'ms_window', 'tpw', 'T', 'gpu', 'cpu', 'evicted', 'changed']
    print(path.stem, 'n', *fields)
    for arm, samples in arms.items():
        print(arm, len(samples), *(round(median(float(r[k]) for r in samples), 3) for k in fields))


def quality(path):
    with path.open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    assert sorted(r['depths'] for r in rows) == ['[0.1]', '[0.5]', '[0.9]']
    for r in rows:
        assert r['passed'] == r['cache_valid'] == 'True'
        assert r['truncated'] == 'False' and float(r['accuracy']) == 1
    print(path.stem, "96K retrieval: 3/3, no truncation")


if __name__ == '__main__':
    for path in sorted(Path(__file__).parent.glob('decode-*.csv')):
        summarize(path)
    quality(Path(__file__).with_name('quality.csv'))
    quality(Path(__file__).with_name('quality400.csv'))
