"""Rebuild per-test variant medians and 32K ABBA summary from samples.csv (stdlib)."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

def main():
    p = Path(__file__).with_name('samples.csv')
    with p.open(newline='') as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        k = (r['test'], r['variant'])
        groups.setdefault(k, []).append(r)

    out_rows = []
    for (test, variant), rs in groups.items():
        if 'needle' in test:
            passed = sum(1 for r in rs if r['passed'] == 'True')
            trunc = sum(1 for r in rs if r['truncated'] == 'True')
            out_rows.append(dict(
                test=test, variant=variant, n=len(rs),
                decode_tps_med='', decode_tps_mean='',
                prefill_tps_med='', hit_med='',
                vram_max=max(int(r['peak_vram_mib']) for r in rs if r['peak_vram_mib']),
                passed=f'{passed}/{len(rs)}', truncated=trunc,
            ))
        else:
            decs = [float(r['decode_tps']) for r in rs if r['decode_tps']]
            pfs = [float(r['prefill_tps']) for r in rs if r['prefill_tps']]
            hits = [float(r['expert_cache_hit']) for r in rs if r['expert_cache_hit']]
            vrams = [int(r['peak_vram_mib']) for r in rs if r['peak_vram_mib']]
            passed = sum(1 for r in rs if r['passed'] == 'True')
            out_rows.append(dict(
                test=test, variant=variant, n=len(rs),
                decode_tps_med=round(median(decs), 2) if decs else '',
                decode_tps_mean=round(mean(decs), 2) if decs else '',
                prefill_tps_med=round(median(pfs), 2) if pfs else '',
                hit_med=round(median(hits), 2) if hits else '',
                vram_max=max(vrams) if vrams else '',
                passed=f'{passed}/{len(rs)}', truncated=sum(1 for r in rs if r['truncated'] == 'True'),
            ))
    w = csv.DictWriter(sys.stdout, fieldnames=list(out_rows[0].keys()), lineterminator='\n')
    w.writeheader()
    w.writerows(out_rows)

if __name__ == '__main__':
    main()
