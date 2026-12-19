"""Render a single lab plan. Never submits a job or reads any tokens."""
import argparse
import json
from pathlib import Path

design = json.loads(Path(__file__).with_name('design.json').read_text())
parser = argparse.ArgumentParser()
parser.add_argument('case', choices=design['cases'])
parser.add_argument('--candidate', help='digest of a locally built and staged engine')
parser.add_argument('--directory', help='private scratch path inside the lab')
args = parser.parse_args()
spec = design['cases'][args.case]
if args.candidate:
    spec['candidate'] = args.candidate
for arm in spec['variants']:
    params = arm['parameters'] if args.case == 'freemtp2' else {**design['defaults'], **arm['parameters']}
    if args.directory:
        for key, value in params.items():
            if isinstance(value, str) and value.startswith('/run/strata-lab/replay387'):
                params[key] = value.replace('/run/strata-lab/replay387', args.directory, 1)
    arm['parameters'] = params
print(json.dumps(dict(runner='engine', metadata={'name': args.case}, spec=spec), indent=2))
