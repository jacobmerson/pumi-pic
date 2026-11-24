#!/usr/bin/env python3
"""Compare header-defined searches using identical existing Release build settings.

Run from the repository root, inside the appropriate Spack build environment:
  python3 performance_tests/compare_search.py --profile release --compile-only
  python3 performance_tests/compare_search.py --profile release --run-only
Use profile cuda for the CUDA comparison. Results and logs stay under build/.
Only local git reads are used. Build libraries and generated configuration are
shared; each executable compiles the selected revision's complete src headers.

Performance follow-up: compare the separate per-particle tracing workspace arrays
with fields stored in the particle structures. Measure CPU/GPU tracing locality
and throughput together with capacity, sorting/rebuild, and migration costs;
the preferred storage layout has not been established.
Inventory external per-particle fields beyond tracing too. Search examples are
current/next element IDs, last exit, completion, boundary face, and intersection
coordinates. Distinguish state that follows sorting/migration from disposable
scratch; per-element geometry remains mesh-side data.
For a future entity-location representation, measure the dimension tag and ID
layout, classification, and owning-element lookup separately. Include workloads
dominated by facet stops and vary the edge/vertex fraction and warp mixing to
evaluate divergence; compare fused handling with separate uncommon-case kernels.
Entity locations remain primary. Canonical element lookup can use a fixed min/max
adjacent global-element-ID rule, cached per entity where useful, rather than
duplicating an owning-element ID in every particle. Directional trace entry is
a separate operation from this canonical ownership lookup.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['release', 'cuda'], required=True)
    parser.add_argument('--before', default='9df8c04')
    parser.add_argument('--consolidated', default='35cacaf')
    parser.add_argument('--current', default='WORKTREE')
    parser.add_argument('--variants', nargs='+', choices=['before', 'consolidated', 'current'], default=['before', 'consolidated', 'current'])
    parser.add_argument('--apis', nargs='+', choices=['general', 'legacy', 'cached'], default=['general', 'legacy', 'cached'])
    parser.add_argument('--output', type=Path, default=Path('build/search-cached-comparison'))
    parser.add_argument('--source', type=Path, default=Path('performance_tests/search.cpp'))
    parser.add_argument('--particles', nargs='+', type=int, default=[100000, 1000000])
    parser.add_argument('--workloads', nargs='+', choices=['crossing', 'contained'], default=['crossing', 'contained'])
    parser.add_argument('--repetitions', type=int, default=9)
    parser.add_argument('--rounds', type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compile-only', action='store_true')
    mode.add_argument('--run-only', action='store_true')
    args = parser.parse_args()
    build = ROOT / 'build' / args.profile
    output = ROOT / args.output / args.profile
    output.mkdir(parents=True, exist_ok=True)
    target = build / 'performance_tests/CMakeFiles/search_benchmark.dir'
    source = ROOT / args.source
    flags = {}
    for line in (target / 'flags.make').read_text().splitlines():
        if ' = ' in line:
            key, value = line.split(' = ', 1)
            flags[key] = shlex.split(value)
    link = shlex.split((target / 'link.txt').read_text())
    # CUDA uses a Kokkos launcher and nvcc wrapper before mpicxx.
    first_flag = next(i for i, word in enumerate(link) if word.startswith('-'))
    compiler = link[:first_flag]
    working_files = [Path(name) for name in subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', 'src'],
        cwd=ROOT, text=True).splitlines()]
    digest = hashlib.sha256()
    for name in sorted(working_files):
        digest.update(str(name).encode() + b'\0' + (ROOT / name).read_bytes())
    revisions = []
    for label, ref in [('before', args.before), ('consolidated', args.consolidated), ('current', args.current)]:
        if label not in args.variants:
            continue
        revision = 'WORKTREE:' + digest.hexdigest() if ref == 'WORKTREE' else subprocess.check_output(
            ['git', 'rev-parse', ref], cwd=ROOT, text=True).strip()
        revisions.append((label, revision))
    metadata = dict(revisions=dict(revisions), compiler=compiler,
                    defines=flags['CXX_DEFINES'], flags=flags['CXX_FLAGS'],
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if not args.run_only:
        for label, revision in revisions:
            directory = output / label
            directory.mkdir(exist_ok=True)
            if revision.startswith('WORKTREE:'):
                for name in working_files:
                    destination = directory / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ROOT / name, destination)
            else:
                archive = subprocess.check_output(['git', 'archive', revision, 'src'], cwd=ROOT)
                with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                    tar.extractall(directory)
            includes = [word.replace(str(ROOT / 'src'), str(directory / 'src'))
                        for word in flags['CXX_INCLUDES']]
            obj = directory / 'search.o'
            command = compiler + flags['CXX_DEFINES'] + includes + flags['CXX_FLAGS']
            command += ['-c', str(source), '-o', str(obj)]
            linking = [str(obj) if word == 'CMakeFiles/search_benchmark.dir/search.cpp.o'
                       else str(directory / 'search') if word == 'search_benchmark'
                       else word for word in link]
            with (directory / 'build.log').open('w') as log:
                print('Compiling', args.profile, label, revision[:8], flush=True)
                subprocess.run(command, cwd=build / 'performance_tests', stdout=log,
                               stderr=subprocess.STDOUT, check=True)
                subprocess.run(linking, cwd=build / 'performance_tests', stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if args.compile_only:
        return
    recorded = json.loads((output / 'metadata.json').read_text())
    if recorded != metadata:
        raise SystemExit('Source/revision/compiler changed since compilation; compile again')
    environment = dict(os.environ, OMP_NUM_THREADS='2', OMP_PROC_BIND='false')
    (output / 'run.json').write_text(json.dumps(dict(
        particles=args.particles, workloads=args.workloads, repetitions=args.repetitions,
        rounds=args.rounds, apis=args.apis, OMP_NUM_THREADS=environment['OMP_NUM_THREADS'],
        OMP_PROC_BIND=environment['OMP_PROC_BIND']), indent=2) + '\n')
    samples = []
    for dimension in (2, 3):
        for particles in args.particles:
            for workload in args.workloads:
                cases = [('general', 'segment'), ('general', 'no-output'),
                         ('legacy', 'no-output' if dimension == 2 else 'segment'), ('cached', 'segment')]
                cases = [case for case in cases if case[0] in args.apis]
                for api, search_mode in cases:
                    for round_number in range(args.rounds):
                        # Rotate execution order to reduce systematic ordering bias.
                        order = revisions[round_number % len(revisions):] + revisions[:round_number % len(revisions)]
                        for label, revision in order:
                            command = [str(output / label / 'search'), str(dimension),
                                       str(particles), str(args.repetitions), search_mode, api] + (['contained'] if workload == 'contained' else [])
                            result = subprocess.run(command, cwd=ROOT, env=environment,
                                                    capture_output=True, text=True, timeout=120)
                            stem = f'{workload}-{dimension}d-{particles}-{api}-{search_mode}-{round_number}'
                            (output / label / (stem + '.log')).write_text(result.stdout + result.stderr)
                            lines = [line for line in result.stdout.splitlines()
                                     if line.startswith('SEARCH_RESULT ')]
                            row = dict(profile=args.profile, variant=label, revision=revision,
                                       dimension=dimension, particles=particles, api=api, workload=workload,
                                       mode=search_mode, round=round_number, exit_code=result.returncode)
                            if lines:
                                row.update(dict(part.split('=', 1) for part in lines[-1].split()[1:]))
                            samples.append(row)
                            (output / 'samples.json').write_text(json.dumps(samples, indent=2) + '\n')
                            if result.returncode:
                                print('INVALID', label, stem, 'see log', flush=True)
    summaries = []
    for label, revision in revisions:
        groups = {}
        for sample in samples:
            if sample['variant'] == label:
                key = (int(sample['dimension']), int(sample['particles']), sample['api'], sample['mode'], sample['workload'])
                groups.setdefault(key, []).append(sample)
        for (dimension, particles, api, search_mode, workload), group in groups.items():
            valid = all(s['exit_code'] == 0 and s.get('invalid') == '0' for s in group)
            summaries.append(dict(variant=label, revision=revision, dimension=int(dimension),
                particles=int(particles), api=api, mode=search_mode, workload=workload, valid=valid,
                setup_ms=statistics.median(float(s.get('setup_ms', 0)) for s in group) if valid else None,
                median_ms=statistics.median(float(s['median_ms']) for s in group) if valid else None))
    (output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
