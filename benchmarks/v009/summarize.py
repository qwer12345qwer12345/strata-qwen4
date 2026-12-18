"""Rebuild cycle medians from the published, redacted v009 samples (stdlib)."""
import csv
import sys
from pathlib import Path
from statistics import median


def summarize(rows):
    metrics = 'decode_tps prefill_tps ttft_ms wall_ms windows ms_per_window stage_ms'.split()
    for test in dict.fromkeys(r['test'] for r in rows):
        group = [r for r in rows if r['test'] == test]
        if any(r['job'] != 'success' for r in group):
            print(f'{test}: incomplete job excluded ({len(group)} rows retained)', file=sys.stderr)
            continue
        if any(r['passed'] != 'True' for r in group):
            raise ValueError(f'{test}: failed quality gate')
        seq = {'clean': 'ABC', 'ple': 'ABCD'}.get(test, 'AB')
        depths = ['0.1', '0.5', '0.9'] if '-needle' in test else ['']
        if len(group) != 4 * len(seq) * len(depths):
            raise ValueError(f'{test}: incomplete matrix')
        for cycle in ('0', '1'):
            for depth in depths:
                batch = sorted((r for r in group if r['cycle'] == cycle and r['depth'] == depth),
                               key=lambda r: int(r['position']))
                if ''.join(r['arm'] for r in batch) != seq + seq[::-1]:
                    raise ValueError(f'{test}: unexpected order')
                for arm in seq:
                    pair = [r for r in batch if r['arm'] == arm]
                    if depth and any(r['exact_answer'] != 'True' or r['needle_present'] != 'True'
                                     or r['truncated'] != 'False' for r in pair):
                        raise ValueError(f'{test}: retrieval failed')
                    med = {k: median(float(r[k]) for r in pair)
                           for k in metrics if all(r[k] for r in pair)}
                    if arm == 'A':
                        base = med
                    ratios = {k + '_ratio': round(med[k] / base[k], 6) for k in metrics[:4]}
                    proposed = sum(int(r['proposed']) for r in pair) if all(r['proposed'] for r in pair) else 0
                    accepted = sum(int(r['accepted']) for r in pair) if proposed else 0
                    yield dict(test=test, cycle=cycle, depth=depth, arm=arm,
                               **{k: round(v, 4) for k, v in med.items()}, **ratios,
                               draft_share=round(accepted / proposed, 5) if proposed else '',
                               scope='static_slices_both_arms' if test == 'ready' else
                                     'retrieval' if depth else 'end_to_end')


if __name__ == '__main__':
    with Path(__file__).with_name('samples.csv').open(newline='') as source:
        results = list(summarize(list(csv.DictReader(source))))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
