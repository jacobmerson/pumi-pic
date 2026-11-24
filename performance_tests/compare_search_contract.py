#!/usr/bin/env python3
"""Run the identical black-box probe against two locally compiled searches.

Compile with compare_search.py --source performance_tests/search_contract.cpp
--variants before current --output build/search-contract-comparison --compile-only.
This records differences for review, including endpoints on shared entities;
it does not accept differences merely because both returned cells contain a point.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, choices=['release', 'cuda'])
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--output', type=Path, default=Path('build/search-contract-comparison'))
    args = parser.parse_args()
    output = ROOT / args.output / args.profile
    output.mkdir(parents=True, exist_ok=True)
    baseline = args.baseline or output / 'before/search'
    candidate = args.candidate or output / 'current/search'
    records = {}
    failures = []
    environment = dict(os.environ, OMP_NUM_THREADS='2', OMP_PROC_BIND='false')
    for variant, binary in [('before', baseline), ('current', candidate)]:
        records[variant] = {}
        for dimension in (2, 3):
            for api in (('legacy', 'general') if dimension == 2 else ('legacy', 'general', 'overload')):
                result = subprocess.run([str(binary), str(dimension), api],
                    cwd=ROOT, env=environment, capture_output=True, text=True, timeout=120)
                (output / f'{variant}-{dimension}d-{api}.log').write_text(result.stdout + result.stderr)
                if result.returncode:
                    failures.append(dict(variant=variant, dimension=dimension, api=api,
                                         exit_code=result.returncode))
                for line in result.stdout.splitlines():
                    if not line.startswith('CONTRACT_RESULT '):
                        continue
                    row = json.loads(line[len('CONTRACT_RESULT '):])
                    key = (row['dim'], row['api'], row['case'], row['supplied'])
                    records[variant][key] = row
    differences = []
    for key in sorted(records['before'].keys() | records['current'].keys()):
        a = records['before'].get(key)
        b = records['current'].get(key)
        changed = []
        if a is None or b is None:
            changed.append('missing_record')
        else:
            for field in ('found', 'parent', 'contains', 'face', 'points_size', 'faces_size'):
                if a[field] != b[field]:
                    changed.append(field)
            if any(not math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
                   for x, y in zip(a['point'], b['point'])):
                changed.append('point')
        if changed:
            differences.append(dict(dimension=key[0], api=key[1], case=key[2],
                supplied=key[3], fields=changed, before=a, current=b,
                endpoint_on_entity=key[2] in ('internal_face', 'vertex', 'edge')))
    report = dict(baseline=str(baseline), candidate=str(candidate),
        baseline_records=len(records['before']), candidate_records=len(records['current']),
        execution_failures=failures, differences=differences)
    (output / 'contract.json').write_text(json.dumps(report, indent=2) + '\n')
    for difference in differences:
        print(difference['dimension'], difference['api'], difference['case'],
              'supplied='+str(difference['supplied']), ','.join(difference['fields']))
    print('Records:', len(records['before']), len(records['current']),
          'differences:', len(differences), 'execution failures:', len(failures))
    if differences or failures or len(records['before']) != 80 or len(records['current']) != 80:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
