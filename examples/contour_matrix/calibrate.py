"""Write a local ParaViz CPU/GPU profile from a completed contour matrix."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("paraviz", type=Path, help="release benchmark_gpu_contour")
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    measured = json.loads(args.matrix.read_text())
    machine = measured["machine"]
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if (machine["system"], machine["cpu_count"], machine["architecture"]) != (
        platform.platform(), available, platform.machine()
    ):
        parser.error("generate the profile on the machine used for the measurements")

    profile = {
        "schema": 1,
        "os": {"Darwin": "macos", "Windows": "windows"}.get(platform.system(), platform.system().lower()),
        "arch": {"arm64": "aarch64", "AMD64": "x86_64"}.get(platform.machine(), platform.machine()),
        "logical_cpus": available,
        "cases": [],
    }
    for case in measured["cases"].values():
        results = case["results"]
        if any(len(config["runs"]) != 2 or "median_ms" not in config for config in results.values()):
            parser.error("matrix must contain both completed passes and geometry checks")
        with Path(case["path"]).open("rb") as fixture:
            if hashlib.file_digest(fixture, "sha256").hexdigest() != case["sha256"]:
                parser.error(f"fixture changed since measurement: {case['path']}")
        workload = json.loads(subprocess.check_output([
            args.paraviz.resolve(), case["path"], case["field"], str(case["iso"]), "1", "describe"
        ], text=True, timeout=120))
        if workload is None:
            continue
        cpu = [
            {"threads": result["threads_per_rank"], "median_ms": result["median_ms"]}
            for result in results.values()
            if result["engine"] == "rayon" and result["geometry_comparable"]
        ]
        if not cpu:
            continue
        gpu = results["gpu"]
        # Use the slower batch median for GPU so a single favorable run does
        # not flip backend. Geometry must pass independently in both batches.
        gpu_ms = (
            max(statistics.median(run["samples_ms"]) for run in gpu["runs"])
            if gpu["geometry_comparable"] else None
        )
        profile["cases"].append({"workload": workload, "cpu": cpu, "gpu_ms": gpu_ms})
    if not profile["cases"]:
        parser.error("matrix has no geometry-verified calibration cases")
    args.profile.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(profile, indent=2) + "\n"
    if len(contents.encode()) > 256 * 1024:
        parser.error("profile exceeds 256 KiB")
    with tempfile.NamedTemporaryFile(mode="w", dir=args.profile.parent, delete=False) as pending:
        pending.write(contents)
    Path(pending.name).replace(args.profile)


if __name__ == "__main__":
    main()
