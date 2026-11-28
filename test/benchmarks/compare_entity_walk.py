"""Compare built element/entity executables on identical 3D exponential tracks.

Example: python3 compare_entity_walk.py --element ELEMENT_BINARY --entity
ENTITY_BINARY --mesh MESH --oracle BOX_ORACLE --output RESULTS --profile cpu

Setup, input generation, cold placement, reset and observed validation are not
timed. Element entry retains its parent check; entity entry takes an established
association. These are complete API costs with no physics/tally payload.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("element", "entity", "mesh", "oracle", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--profile", default="unspecified")
    parser.add_argument("--counts", default="100000,1000000,5000000")
    parser.add_argument("--ratios", default="0.001,0.83")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    counts = [int(x) for x in args.counts.split(",")]
    ratios = [float(x) for x in args.ratios.split(",")]
    if (not counts or not ratios or min(counts) <= 0 or min(ratios) <= 0
            or min(args.repetitions, args.rounds, args.threads) <= 0):
        parser.error("counts, ratios, repetitions, rounds and threads must be positive")
    for name in ("element", "entity", "mesh", "oracle"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    output = args.output.resolve()
    # Preserve earlier campaigns rather than overwriting their failure inputs.
    output.mkdir(parents=True, exist_ok=False)
    rows, jobs, metadata = [], [], []
    environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
                       OMP_PROC_BIND="false", PUMIPIC_WALK_START="uniform",
                       PUMIPIC_WALK_EVENT_BUDGET="100000")
    environment.pop("PUMIPIC_BARY_ENDPOINT", None)
    expected = len(counts) * len(ratios)
    for repeat in range(args.rounds):
        order = ("element", "entity") if repeat % 2 == 0 else ("entity", "element")
        for method in order:
            work = output / ("round" + str(repeat)) / method
            work.mkdir(parents=True)
            command = [str(getattr(args, method)), str(args.mesh), str(args.oracle),
                       args.counts, args.ratios, str(args.repetitions)]
            command += ["1", "volume"] if method == "element" else ["100000"]
            job = dict(method=method, round=repeat, status="running", command=command)
            jobs.append(job)
            (output / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
            print("WALK_COMPARISON_START", args.profile, repeat, method, flush=True)
            with (work / "run.log").open("w") as log:
                result = subprocess.run(command, cwd=work, env=environment,
                                        stdout=log, stderr=subprocess.STDOUT)
            selected = []
            for line in (work / "run.log").read_text().splitlines():
                kind, _, body = line.partition(" ")
                if kind in ("NATIVE_PERF", "REAL_WALK"):
                    row = json.loads(body)
                    row.update(method=method, outer_round=repeat, profile=args.profile)
                    row["accepted"] = (result.returncode == 0
                        and row.get("invalid", 0) == 0
                        and row.get("unresolved", 0) == 0
                        and row.get("mismatch", 0) == 0
                        and row.get("found", True)
                        and row.get("repetitions", 0) == args.repetitions)
                    selected.append(row)
                elif kind in ("NATIVE_SETUP", "WALK_SETUP", "MFP_MESH",
                              "MFP_CORPUS", "PRECOMPUTED_ENVELOPE", "WALK_SKIP"):
                    metadata.append(dict(method=method, round=repeat, kind=kind,
                                         data=json.loads(body)))
            rows.extend(selected)
            job.update(status="finished", returncode=result.returncode, rows=len(selected))
            for name, data in (("jobs", jobs), ("results", rows), ("metadata", metadata)):
                (output / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
            print("WALK_COMPARISON_DONE", args.profile, repeat, method,
                  result.returncode, len(selected), flush=True)
    summary, failures = [], []
    for count in counts:
        for ratio in ratios:
            part = [r for r in rows if r["particles"] == count and r["ratio"] == ratio]
            fingerprints = {r["ray_fingerprint"] for r in part}
            paired = len(part) == 2 * args.rounds and len(fingerprints) == 1
            entry = dict(particles=count, ratio=ratio, paired=paired, methods={})
            for method in ("element", "entity"):
                values = [r for r in part if r["method"] == method]
                valid = (paired and len(values) == args.rounds
                         and all(r["accepted"] for r in values))
                entry["methods"][method] = dict(valid=valid,
                    median_ms=statistics.median(r["median_ms"] for r in values) if valid else None,
                    round_ms=[r["median_ms"] for r in values])
                if not valid:
                    failures.append(dict(method=method, particles=count, ratio=ratio))
            if all(v["valid"] for v in entry["methods"].values()):
                entry["entity_speedup"] = (entry["methods"]["element"]["median_ms"]
                                            / entry["methods"]["entity"]["median_ms"])
            summary.append(entry)
    passed = (not failures and all(j["returncode"] == 0 and j["rows"] == expected for j in jobs))
    result = dict(profile=args.profile, passed=passed, failures=failures, summary=summary)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("WALK_COMPARISON_FINISHED", json.dumps(result), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
