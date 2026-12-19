"""Check the replay contract before reporting any throughput comparison."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def verify(rows):
    targets = {}
    groups = defaultdict(list)
    for r in rows:
        if r['case'] not in ('dump387', 'freemtp2'):
            continue
        if r['passed'] != 'True' or int(r['tokens']) != (2048 if r['case']=='freemtp2' else 256):
            raise ValueError('incomplete capture')
        targets[r['prompt_sha256']] = (r['tokens'], r['output_sha256'])
    if len(targets) != 3:
        raise ValueError('expected short and long anchors')
    for r in rows:
        if r['cache_valid'] != 'True' or r['passed'] != 'True' or targets.get(r['prompt_sha256']) != (r['tokens'], r['output_sha256']):
            raise ValueError('unmatched replay in ' + r['case'])
        if r['case'] not in ('dump387', 'freemtp2') and r['forced'] != r['tokens']:
            raise ValueError('partial replay in ' + r['case'])
        groups['longheat' if r['case'].startswith('ablheat') else r['case']].append(r)
    if [r['case'] for r in groups['longheat']] != ['ablheat0','ablheat1','ablheat2','ablheat3']:
        raise ValueError('missing crossover run or changed order')
    for case in ('fixedcap2', 'longheat'):
        run = groups[case]
        if len(run) != 4 or len({r['prompt_sha256'] for r in run}) != 1:
            raise ValueError('incomplete crossover')
        a, b, c, d = [r['variant'] for r in run]
        if a != d or b != c or a == b:
            raise ValueError('expected ABBA order')
        for arm in (a, b):
            part = [r for r in run if r['variant'] == arm]
            print(case, arm, {key: round(mean(float(r[key]) for r in part), 3)
                              for key in ('decode_tps', 'expert_cache_hit', 'windows', 'cpu', 'swaps')})


def verify_essay(rows):
    if len(rows) != 6 or len({r['case'] for r in rows}) != 6:
        raise ValueError('expected six long-form samples')
    anchors = [r for r in rows if r['case'] == 'freemtp2']
    if len(anchors) != 1:
        raise ValueError('missing anchor')
    for r in rows:
        if (r['passed'] != 'True' or r['cache_valid'] != 'True' or
                r['actual_prompt_tokens'] != '98304' or r['tokens'] != '2048' or
                r['prompt_sha256'] != anchors[0]['prompt_sha256']):
            raise ValueError('invalid long-form run')
        if r['case'].startswith('force'):
            if r['forced'] != r['tokens'] or r['output_sha256'] != anchors[0]['output_sha256']:
                raise ValueError('unmatched essay')
        if int(r['accepted']) + int(r['windows']) != int(r['tokens']):
            raise ValueError('invalid draft accounting')


if __name__ == '__main__':
    with Path(__file__).with_name('essay.csv').open() as stream:
        verify_essay(list(csv.DictReader(stream)))
    with Path(__file__).with_name('samples.csv').open() as stream:
        verify(list(csv.DictReader(stream)))
