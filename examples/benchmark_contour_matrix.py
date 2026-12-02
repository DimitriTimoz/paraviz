"""Measure contour-to-mesh on one host. Use a release ParaViz binary and pvbatch."""
import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path


WORKER = Path(__file__).with_name("contour_matrix") / "paraview_rank.py"
WARMUPS = 2


def capture(command, **settings):
    env = os.environ | {key: str(value) for key, value in settings.items()}
    return subprocess.check_output(command, env=env, text=True, timeout=600)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def combine_ranks(rows, threads, repetitions):
    ranks = len(rows)
    for rank, row in enumerate(rows):
        if (row["ranks"], row["rank"], row["thread_backend"], row["threads"]) != (
            ranks, rank, "TBB", threads
        ):
            raise ValueError(f"Incorrect MPI/TBB configuration for rank {rank}: {row}")
        if len(row["samples_ms"]) != repetitions:
            raise ValueError(f"Invalid trial count for rank {rank}")
    pairs = list(itertools.combinations(rows, 2))
    if any(all(max(x[0], y[0]) < min(x[1], y[1])
               for x, y in zip(a["owned_extent"], b["owned_extent"]))
           for a, b in pairs):
        raise ValueError("MPI rank-owned cell extents overlap")
    size = sum(math.prod(hi - lo for lo, hi in row["owned_extent"]) for row in rows)
    bounds = [row["bounds"] for row in rows if row["bounds"] is not None]
    return {
        "samples_ms": [max(trial) for trial in zip(*(r["samples_ms"] for r in rows))],
        "triangles": sum(r["triangles"] for r in rows),
        "area": sum(r["area"] for r in rows),
        "owned_cells": size,
        "bounds": [f(b[i] for b in bounds) for i in range(6)
                   for f in [min if i % 2 == 0 else max]] if bounds else None,
        "ranks": rows,
    }


def comparable(reference, result):
    if reference["triangles"] == 0 or result["triangles"] == 0:
        return reference["triangles"] == result["triangles"] == 0
    bounds = reference["bounds"]
    scale = max(bounds[i + 1] - bounds[i] for i in (0, 2, 4))
    return (
        abs(reference["triangles"] - result["triangles"]) <= 0.01 * reference["triangles"]
        and math.isclose(reference["area"], result["area"], rel_tol=0.005)
        and all(abs(x - y) <= 1e-5 * max(1.0, scale)
                for x, y in zip(bounds, result["bounds"], strict=True))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paraviz", type=Path, required=True, help="release benchmark_gpu_contour")
    parser.add_argument("--pvbatch", type=Path, required=True)
    parser.add_argument("--mpiexec", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--case", nargs=4, action="append", required=True,
                        metavar=("LABEL", "VTI", "FIELD", "ISO"))
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    budgets = sorted(set(args.budgets))
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if not available or min(budgets) < 1 or max(budgets) > available:
        parser.error("budgets must fit the host's available logical CPUs")
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    cases = []
    for name, path, field, iso in args.case:
        path = Path(path).resolve()
        cases.append(dict(name=name, path=str(path), field=field, iso=float(iso), sha256=sha256(path)))
    if len({case["name"] for case in cases}) != len(cases):
        parser.error("case labels must be unique")

    pvb = args.pvbatch.resolve()
    mpi = args.mpiexec.resolve()
    pv_version = capture([pvb, "--version"]).strip()
    candidates = [("rayon", 1, n) for n in budgets] + [("gpu", 1, 0)]
    candidates += [
        ("paraview", ranks, n // ranks)
        for n in budgets
        for ranks in range(1, n + 1)
        if n % ranks == 0
    ]
    report = {
        "machine": dict(system=platform.platform(), cpu_count=available, architecture=platform.machine()),
        "paraview_version": pv_version,
        "paraviz_revision": capture(["git", "rev-parse", "HEAD"]).strip(),
        "paraviz_binary_sha256": sha256(args.paraviz),
        "repetitions_per_process": args.repetitions,
        "warmups_per_process": WARMUPS,
        "geometry_tolerance": {"triangles_relative": 0.01, "area_relative": 0.005, "bounds_relative": 1e-5},
        "cases": {case["name"]: {**case, "results": {}} for case in cases},
    }
    settings = dict(OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="paraviz-contour-") as directory:
        root = Path(directory)
        spec = root / "cases.json"
        for reverse in (False, True):
            order = cases[::-1] if reverse else cases
            spec.write_text(json.dumps(order))
            for backend, ranks, threads in (candidates[::-1] if reverse else candidates):
                label = f"{backend}/{ranks}x{threads}" if backend != "gpu" else "gpu"
                print(f"pass {2 if reverse else 1}: {label}", flush=True)
                if backend == "paraview":
                    prefix = root / "rank"
                    for previous in root.glob("rank.*.json"):
                        previous.unlink()
                    launch = [mpi, "-np", str(ranks), pvb] if ranks > 1 else [pvb, "--no-mpi"]
                    capture(launch + [
                        "--symmetric", "--force-offscreen-rendering", WORKER, spec,
                        str(args.repetitions), str(WARMUPS), prefix,
                    ], VTK_SMP_BACKEND_IN_USE="TBB", VTK_SMP_MAX_THREADS=threads, **settings)
                    outputs = [json.loads((root / f"rank.{rank}.json").read_text()) for rank in range(ranks)]
                    runs = {c["name"]: combine_ranks([o[c["name"]] for o in outputs], threads,
                                                    args.repetitions) for c in order}
                else:
                    runs = {}
                    for case in order:
                        raw = capture([
                            args.paraviz.resolve(), case["path"], case["field"], str(case["iso"]),
                            str(args.repetitions), "gpu" if backend == "gpu" else "cpu",
                        ], RAYON_NUM_THREADS=threads or 1, **settings)
                        run = json.loads(raw)
                        if backend == "rayon" and run["rayon_threads"] != threads:
                            raise ValueError(f"Incorrect Rayon worker count: {run['rayon_threads']}")
                        if len(run["samples_ms"]) != args.repetitions:
                            raise ValueError(f"Incorrect ParaViz trial count: {case['name']}")
                        runs[case["name"]] = run
                for case, run in runs.items():
                    result = report["cases"][case]["results"].setdefault(
                        label, dict(engine=backend, ranks=ranks, threads_per_rank=threads, runs=[])
                    )
                    result["runs"].append(run)
                args.output.write_text(json.dumps(report, indent=2) + "\n")

    for case in report["cases"].values():
        results = case["results"]
        reference = results[f"paraview/1x{max(budgets)}"]["runs"][0]
        expected_cells = reference["owned_cells"]
        for result in results.values():
            runs = result["runs"]
            result["median_ms"] = statistics.median(v for run in runs for v in run["samples_ms"])
            result["geometry_comparable"] = all(comparable(reference, run) for run in runs)
            if result["engine"] == "paraview":
                result["geometry_comparable"] &= all(
                    run["owned_cells"] == expected_cells
                    and run["triangles"] == reference["triangles"]
                    and math.isclose(run["area"], reference["area"], rel_tol=1e-6)
                    for run in runs
                )
        for side, engines in [("paraviz", {"rayon", "gpu"}), ("paraview", {"paraview"})]:
            choices = [(r["median_ms"], label) for label, r in results.items()
                       if r["engine"] in engines and r["geometry_comparable"]]
            case[f"fastest_{side}"] = min(choices)[1] if choices else None
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
