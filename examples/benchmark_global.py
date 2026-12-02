"""Global cross-engine benchmark suite (ParaView vs ParaViz) across Sources, Filters, I/O, Render, and Memory."""

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def run_workloads(args):
    import paraview.simple as pv

    engine = args.engine
    info = {
        "engine": engine,
        "host": platform.platform(),
        "python": platform.python_version(),
        "threads_env": {
            name: os.getenv(name)
            for name in ("RAYON_NUM_THREADS", "VTK_SMP_MAX_THREADS", "VTK_SMP_BACKEND_IN_USE")
        },
    }
    rank = 0
    num_ranks = 1
    controller = None
    if engine == "paraview":
        from vtkmodules.vtkCommonCore import vtkSMPTools, vtkVersion
        from vtkmodules.vtkParallelCore import vtkMultiProcessController

        controller = vtkMultiProcessController.GetGlobalController()
        if controller is not None:
            rank = controller.GetLocalProcessId()
            num_ranks = controller.GetNumberOfProcesses()

        info.update(
            version=pv.GetParaViewSourceVersion(),
            vtk=vtkVersion.GetVTKVersion(),
            vtk_smp=vtkSMPTools.GetBackend(),
            vtk_threads=vtkSMPTools.GetEstimatedNumberOfThreads(),
            mpi_ranks=num_ranks,
        )
    else:
        from importlib.metadata import version

        info["version"] = version("paraviz")

    output = {"metadata": info, "cases": {}}

    def measured(key, factory, action, dispose):
        samples = []
        for i in range(args.warmup + args.repeats):
            item = factory()
            if controller is not None and num_ranks > 1:
                controller.Barrier()
            start = time.perf_counter_ns()
            action(item)
            if controller is not None and num_ranks > 1:
                controller.Barrier()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= args.warmup:
                samples.append(elapsed)
            dispose(item)
        output["cases"][key] = {
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
            "min_ms": min(samples),
            "max_ms": max(samples),
        }
        if rank == 0:
            print(f"{key:<36} {statistics.median(samples):>9.3f} ms", flush=True)

    def pipeline_case(key, factory):
        measured(key, factory, lambda p: p.UpdatePipeline(), pv.Delete)

    # 1. Procedural Sources
    def make_wavelet_128():
        w = pv.Wavelet()
        w.WholeExtent = [-63, 64, -63, 64, -63, 64]
        return w

    def make_sphere_256():
        s = pv.Sphere()
        s.ThetaResolution = 256
        s.PhiResolution = 256
        return s

    pipeline_case("source/wavelet-128", make_wavelet_128)
    pipeline_case("source/sphere-256x256", make_sphere_256)

    # Load shared VTI fixtures
    sphere_193_path = args.directory / "sphere-193.vti"
    waves_97_path = args.directory / "waves-97.vti"
    waves_193_path = args.directory / "waves-193.vti"

    sphere_193 = pv.XMLImageDataReader(FileName=[str(sphere_193_path)])
    sphere_193.UpdatePipeline()
    waves_97 = pv.XMLImageDataReader(FileName=[str(waves_97_path)])
    waves_97.UpdatePipeline()
    waves_193 = pv.XMLImageDataReader(FileName=[str(waves_193_path)])
    waves_193.UpdatePipeline()

    # Prepare contour surfaces for PolyData benchmarks
    def make_contour(src, iso):
        c = pv.Contour(Input=src)
        c.ContourBy = ["POINTS", "scalar"]
        c.Isosurfaces = [iso]
        c.ComputeNormals = 1
        c.ComputeScalars = 1
        c.UpdatePipeline()
        return c

    waves_97_iso = make_contour(waves_97, 0.52)
    waves_193_iso = make_contour(waves_193, 0.52)

    # 64^3 Wavelet for Threshold / Clip / ExtractSurface
    wavelet_64 = pv.Wavelet()
    wavelet_64.WholeExtent = [-31, 32, -31, 32, -31, 32]
    wavelet_64.UpdatePipeline()

    ug_64 = pv.Threshold(Input=wavelet_64)
    ug_64.Scalars = ["POINTS", "RTData"]
    if engine == "paraview":
        ug_64.ThresholdMethod = "Between"
        ug_64.LowerThreshold = 50.0
        ug_64.UpperThreshold = 200.0
    else:
        ug_64.ThresholdRange = [50.0, 200.0]
    ug_64.UpdatePipeline()

    # 2. Filters
    def slice_oblique_193():
        s = pv.Slice(Input=sphere_193)
        s.SliceType = "Plane"
        s.SliceType.Origin = [0.0, 0.0, 0.0]
        s.SliceType.Normal = [1.0, 1.0, 1.0]
        return s

    def slice_poly_193():
        s = pv.Slice(Input=waves_193_iso)
        s.SliceType = "Plane"
        s.SliceType.Origin = [0.0, 0.0, 0.0]
        s.SliceType.Normal = [0.3, 0.7, 0.5]
        return s

    def clip_image_64():
        c = pv.Clip(Input=wavelet_64)
        c.ClipType = "Plane"
        c.ClipType.Origin = [0.0, 0.0, 0.0]
        c.ClipType.Normal = [1.0, 0.5, 0.2]
        return c

    def clip_poly_97():
        c = pv.Clip(Input=waves_97_iso)
        c.ClipType = "Plane"
        c.ClipType.Origin = [0.0, 0.0, 0.0]
        c.ClipType.Normal = [1.0, 0.5, 0.2]
        return c

    def threshold_64():
        t = pv.Threshold(Input=wavelet_64)
        t.Scalars = ["POINTS", "RTData"]
        if engine == "paraview":
            t.ThresholdMethod = "Between"
            t.LowerThreshold = 50.0
            t.UpperThreshold = 200.0
        else:
            t.ThresholdRange = [50.0, 200.0]
        return t

    def extract_surface_64():
        return pv.ExtractSurface(Input=ug_64)

    def calculator_193():
        c = pv.Calculator(Input=sphere_193)
        c.ResultArrayName = "Calc"
        c.Function = "coordsX*coordsX + coordsY*coordsY + sin(scalar)"
        return c

    def decimate_97():
        fn = getattr(pv, "Decimate", None) or pv.DecimatePro
        d = fn(Input=waves_97_iso)
        d.TargetReduction = 0.5
        return d

    def smooth_97():
        s = pv.Smooth(Input=waves_97_iso)
        if hasattr(s, "NumberofIterations"):
            s.NumberofIterations = 10
        elif hasattr(s, "NumberOfIterations"):
            s.NumberOfIterations = 10
        return s

    def gradient_97():
        g = pv.Gradient(Input=waves_97)
        if hasattr(g, "ScalarArray"):
            g.ScalarArray = ["POINTS", "scalar"]
        return g

    def warp_97():
        w = pv.WarpByScalar(Input=waves_97_iso)
        w.Scalars = ["POINTS", "scalar"]
        w.ScaleFactor = 0.2
        return w

    pipeline_case("filter/slice-oblique-193", slice_oblique_193)
    pipeline_case("filter/slice-poly-waves-193", slice_poly_193)
    pipeline_case("filter/threshold-image-64", threshold_64)
    pipeline_case("filter/clip-plane-image-64", clip_image_64)
    pipeline_case("filter/clip-plane-poly-waves-97", clip_poly_97)
    pipeline_case("filter/extract-surface-ug-64", extract_surface_64)
    pipeline_case("filter/calculator-193", calculator_193)
    pipeline_case("filter/decimate-waves-97", decimate_97)
    pipeline_case("filter/smooth-waves-97-10iter", smooth_97)
    pipeline_case("filter/gradient-97", gradient_97)
    pipeline_case("filter/warp-scalar-waves-97", warp_97)

    # 3. I/O Write & Read
    io_dir = args.directory / f"io_{engine}"
    io_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_io:
        vtp_path = io_dir / "waves97.vtp"
        stl_path = io_dir / "waves97.stl"
        vtk_path = io_dir / "waves97.vtk"
        vti_out_path = io_dir / "sphere193_out.vti"

        measured("io/write-vtp-waves-97", lambda: waves_97_iso, lambda p: pv.SaveData(str(vtp_path), proxy=p), lambda _: None)
        pipeline_case("io/read-vtp-waves-97", lambda: pv.XMLPolyDataReader(FileName=[str(vtp_path)]))

        measured("io/write-stl-waves-97", lambda: waves_97_iso, lambda p: pv.SaveData(str(stl_path), proxy=p), lambda _: None)
        pipeline_case("io/read-stl-waves-97", lambda: pv.STLReader(FileNames=[str(stl_path)]) if engine == "paraview" else pv.STLReader(FileName=str(stl_path)))

        measured("io/write-vtk-legacy-waves-97", lambda: waves_97_iso, lambda p: pv.SaveData(str(vtk_path), proxy=p), lambda _: None)
        pipeline_case("io/read-vtk-legacy-waves-97", lambda: pv.LegacyVTKReader(FileNames=[str(vtk_path)]))

        measured("io/write-vti-193", lambda: sphere_193, lambda p: pv.SaveData(str(vti_out_path), proxy=p), lambda _: None)
        pipeline_case("io/read-vti-out-193", lambda: pv.XMLImageDataReader(FileName=[str(vti_out_path)]))

    # 4. Cold First-Frame Render + Warm Render (720p)
    if not args.skip_render:
        view = pv.GetActiveViewOrCreate("RenderView")
        view.ViewSize = [1280, 720]
        if engine == "paraview":
            view.UseFXAA = 0
            view.OrientationAxesVisibility = 0
        rep = pv.Show(waves_193_iso, view)
        pv.ColorBy(rep, ("POINTS", "scalar"))
        pv.ResetCamera(view)
        view.CameraPosition = [4.1, 3.2, 4.3]
        view.CameraFocalPoint = [0.0, 0.0, 0.0]
        view.CameraViewUp = [0.0, 0.0, 1.0]

        png = io_dir / "screenshot.png"
        if controller is not None and num_ranks > 1:
            controller.Barrier()
        t0 = time.perf_counter_ns()
        pv.Render(view)
        pv.SaveScreenshot(str(png), view, ImageResolution=[1280, 720])
        if controller is not None and num_ranks > 1:
            controller.Barrier()
        cold_ms = (time.perf_counter_ns() - t0) / 1e6
        output["cases"]["render/cold-first-frame-720p"] = {"median_ms": cold_ms, "samples_ms": [cold_ms]}
        if rank == 0:
            print(f"{'render/cold-first-frame-720p':<36} {cold_ms:>9.3f} ms", flush=True)

        measured(
            "render/warm-png-720p",
            lambda: view,
            lambda v: pv.SaveScreenshot(str(png), v, ImageResolution=[1280, 720]),
            lambda _: None,
        )

    pv.Delete(ug_64)
    pv.Delete(wavelet_64)
    pv.Delete(waves_193_iso)
    pv.Delete(waves_97_iso)
    pv.Delete(waves_193)
    pv.Delete(waves_97)
    pv.Delete(sphere_193)
    gc.collect()

    if rank == 0:
        args.output.write_text(json.dumps(output, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Global ParaView vs ParaViz benchmark.")
    parser.add_argument("engine", choices=["paraview", "paraviz"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--skip-io", action="store_true")
    args = parser.parse_args()
    run_workloads(args)


if __name__ == "__main__":
    main()
