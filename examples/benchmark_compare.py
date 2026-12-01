"""Benchmark the shared paraview.simple API with identical VTI fixtures."""

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import statistics
import struct
import time

import numpy as np


def fixtures(directory, sizes):
    directory.mkdir(parents=True, exist_ok=True)
    for n in sizes:
        axis = np.linspace(-1, 1, n, dtype=np.float64)
        xx, yy = np.ix_(axis, axis)
        # Reuse the horizontal terms and cap temporary storage for larger grids.
        sphere_xy = xx**2 + yy**2
        wave_xy = 0.50 + 0.22 * np.sin(12 * xx) * np.cos(14 * yy)
        modulation = np.cos(9 * xx + 8 * yy)
        for kind in ("sphere", "waves"):
            output = directory / f"{kind}-{n}.vti"
            extent = " ".join(["0", str(n - 1)] * 3)
            spacing = " ".join([str(2 / (n - 1))] * 3)
            with output.open("wb") as stream:
                stream.write(f"""<?xml version="1.0"?>
<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt32">
<ImageData WholeExtent="{extent}" Origin="-1 -1 -1" Spacing="{spacing}">
<Piece Extent="{extent}"><PointData Scalars="scalar">
<DataArray Name="scalar" type="Float32" format="appended" offset="0"/>
</PointData><CellData/></Piece></ImageData>
<AppendedData encoding="raw">_""".encode())
                stream.write(struct.pack("<I", 4 * n**3))
                for start in range(0, n, 8):
                    zz = axis[None, None, start:start + 8]
                    if kind == "sphere":
                        field = sphere_xy[:, :, None] + zz**2
                    else:
                        field = wave_xy[:, :, None] + 0.18 * np.sin(16 * zz) * modulation[:, :, None]
                    stream.write(field.astype("<f4").tobytes(order="F"))
                stream.write(b"</AppendedData></VTKFile>\n")


def fetch_data(proxy, engine):
    if engine == "paraview":
        from paraview.servermanager import Fetch
    else:
        from paraview.simple import Fetch
    return Fetch(proxy)


def signature(proxy, engine, surface):
    from vtk.util.numpy_support import vtk_to_numpy

    data = fetch_data(proxy, engine)
    fields = data.GetPointData()
    names = {fields.GetArrayName(i) for i in range(fields.GetNumberOfArrays())}
    scalars = vtk_to_numpy(fields.GetArray("scalar")) if "scalar" in names else np.empty(0)
    result = {
        "points": data.GetNumberOfPoints(),
        "cells": data.GetNumberOfCells(),
        "bounds": list(data.GetBounds()),
        "scalar_range": [float(np.min(scalars)), float(np.max(scalars))] if scalars.size else None,
        "scalar_mean": float(np.mean(scalars, dtype=np.float64)) if scalars.size else None,
        "scalar_hash": array_hash(scalars, "<f4"),
    }
    if "vtkValidPointMask" in names:
        mask = vtk_to_numpy(fields.GetArray("vtkValidPointMask"))
        result["valid_points"] = int(np.count_nonzero(mask))
    if surface and result["points"]:
        result["point_hash"] = array_hash(vtk_to_numpy(data.GetPoints().GetData()), "<f4")
        if engine == "paraview":
            polys = data.GetPolys()
            connectivity = vtk_to_numpy(polys.GetConnectivityArray())
            offsets = vtk_to_numpy(polys.GetOffsetsArray())
        else:
            cells = data.GetCells()
            connectivity = cells.connectivity
            offsets = cells.offsets
        result["polygon_hash"] = array_hash(connectivity, "<i8")
        result["polygon_offset_hash"] = array_hash(offsets, "<i8")
        if "Normals" in names:
            result["normal_hash"] = array_hash(vtk_to_numpy(fields.GetArray("Normals")), "<f4")
    return result


def array_hash(values, dtype):
    return sha256(np.ascontiguousarray(values, dtype=dtype).view(np.uint8)).hexdigest()


def run(args):
    import paraview.simple as pv
    engine = args.engine
    info = {
        "engine": engine,
        "host": platform.platform(),
        "python": platform.python_version(),
        "revision": args.revision,
        "warmups": args.warmup,
        "repetitions": args.repeats,
        "bounds": args.bounds,
        "threads_env": {
            name: os.getenv(name)
            for name in ("RAYON_NUM_THREADS", "VTK_SMP_MAX_THREADS")
        },
    }
    if engine == "paraview":
        from vtkmodules.vtkCommonCore import vtkSMPTools, vtkVersion
        info.update(version=pv.GetParaViewSourceVersion(), vtk=vtkVersion.GetVTKVersion(),
                    vtk_smp=vtkSMPTools.GetBackend(), vtk_threads=vtkSMPTools.GetEstimatedNumberOfThreads())
    else:
        from importlib.metadata import version
        info["version"] = version("paraviz")

    output = {"metadata": info, "cases": {}}

    def measured(key, factory, action, dispose, verify=None):
        samples = []
        proof = None
        for i in range(args.warmup + args.repeats):
            item = factory()
            start = time.perf_counter_ns()
            action(item)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= args.warmup:
                samples.append(elapsed)
            if verify is not None and i + 1 == args.warmup + args.repeats:
                proof = verify(item)
            dispose(item)
        output["cases"][key] = {
            "samples_ms": samples, "median_ms": statistics.median(samples),
            "min_ms": min(samples), "max_ms": max(samples), "signature": proof,
        }
        print(f"{key} {statistics.median(samples):.3f} ms", flush=True)

    def pipeline_case(key, factory):
        surface = key.startswith(("contour-", "slice-"))
        measured(
            key, factory, lambda proxy: proxy.UpdatePipeline(), pv.Delete,
            lambda proxy: signature(proxy, engine, surface),
        )

    for size in args.sizes:
        for kind, iso in (("sphere", 0.5), ("waves", 0.52)):
            path = args.directory / f"{kind}-{size}.vti"
            def reader():
                return pv.XMLImageDataReader(FileName=[str(path)])
            if kind == "sphere":
                pipeline_case(f"read/{size}", reader)
            source = reader()
            source.UpdatePipeline()

            def contour():
                item = pv.Contour(Input=source)
                item.ContourBy = ["POINTS", "scalar"]
                item.Isosurfaces = [iso]
                item.ComputeNormals = 1
                item.ComputeScalars = 1
                return item

            pipeline_case(f"contour-{kind}/{size}", contour)
            if kind == "sphere":
                def slice_plane():
                    item = pv.Slice(Input=source)
                    item.SliceType = "Plane"
                    item.SliceType.Origin = [0.0, 0.0, 0.0]
                    item.SliceType.Normal = [0.0, 0.0, 1.0]
                    return item

                def resample(count):
                    item = pv.ResampleToImage(Input=source)
                    if args.bounds == "input":
                        item.UseInputBounds = 1
                    elif engine == "paraview":
                        item.UseInputBounds = 0
                        item.SamplingBounds = [-1.0, 1.0] * 3
                    else:
                        item.CustomBounds = [-1.0, 1.0] * 3
                    item.SamplingDimensions = [count] * 3
                    return item

                pipeline_case(f"slice-axis/{size}", slice_plane)
                pipeline_case(f"resample-aligned/{size}", lambda: resample(size))
                pipeline_case(f"resample-up/{size}", lambda: resample(size + size // 4))
            if kind == "waves" and size == max(args.sizes) and not args.skip_render:
                surface = contour()
                surface.UpdatePipeline()
                view = pv.GetActiveViewOrCreate("RenderView")
                view.ViewSize = [1280, 720]
                if engine == "paraview":
                    view.UseFXAA = 0
                    view.OrientationAxesVisibility = 0
                rep = pv.Show(surface, view)
                pv.ColorBy(rep, None)
                pv.ResetCamera(view)
                view.CameraPosition = [4.1, 3.2, 4.3]
                view.CameraFocalPoint = [0.0, 0.0, 0.0]
                view.CameraViewUp = [0.0, 0.0, 1.0]
                pv.Render(view)
                png = args.directory / f"{engine}-screenshot.png"
                measured(f"png-720p/{size}", lambda: view,
                         lambda v: pv.SaveScreenshot(str(png), v, ImageResolution=[1280, 720]),
                         lambda _: None, lambda _: {"bytes": png.stat().st_size})
                pv.Delete(surface)
            pv.Delete(source)
            gc.collect()
    args.output.write_text(json.dumps(output, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Compare installed ParaView and ParaViz.")
    parser.add_argument("engine", choices=["fixtures", "paraview", "paraviz"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[97, 193])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision", help="Record a build or commit identifier in the result")
    parser.add_argument("--bounds", choices=["input", "explicit"], default="input")
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()
    if any(size < 2 or size > 1023 for size in args.sizes):
        parser.error("--sizes must be between 2 and 1023 (32-bit VTI block header)")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be nonnegative and --repeats must be positive")
    if args.engine == "fixtures":
        fixtures(args.directory, args.sizes)
    else:
        if args.output is None:
            parser.error("--output is required when measuring an engine")
        run(args)


if __name__ == "__main__":
    main()
