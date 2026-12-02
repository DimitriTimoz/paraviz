"""Run inside pvbatch. One JSON file per rank, after the timed contour."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from paraview import simple
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkSMPTools, vtkVersion
from vtkmodules.vtkCommonDataModel import vtkDataSetAttributes
from vtkmodules.vtkParallelCore import vtkMultiProcessController


def geometry(image, mesh, mpi):
    extent = np.asarray(image.GetExtent()).reshape(3, 2)
    owned = extent.copy()
    ghosts = image.GetCellData().GetGhostArray()
    if mpi and ghosts:
        shape = extent[:, 1] - extent[:, 0]
        real = ((vtk_to_numpy(ghosts) & vtkDataSetAttributes.DUPLICATECELL) == 0).reshape(
            tuple(shape), order="F"
        )
        for axis in range(3):
            valid = np.flatnonzero(real.any(axis=tuple(i for i in range(3) if i != axis)))
            if not len(valid):
                raise ValueError(f"No owned cells along axis {axis} in {extent.tolist()}")
            owned[axis] = extent[axis, 0] + np.array([valid[0], valid[-1] + 1])
        if int(real.sum()) != int(np.prod(owned[:, 1] - owned[:, 0])):
            raise ValueError("Nonrectangular MPI ownership")
    origin = np.asarray(image.GetOrigin())
    spacing = np.asarray(image.GetSpacing())
    bounds = None
    area = 0.0
    triangles = 0
    raw_triangles = mesh.GetNumberOfCells()
    if raw_triangles:
        ids = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        if len(ids) != raw_triangles:
            raise ValueError("Expected triangle-only output")
        points = vtk_to_numpy(mesh.GetPoints().GetData())
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for start in range(0, len(ids), 160_000):
            xyz = points[ids[start : start + 160_000]].astype("f8")
            if mpi:
                centers = ((xyz[:, 0] + xyz[:, 1] + xyz[:, 2]) / 3 - origin) / spacing
                xyz = xyz[((centers >= owned[:, 0]) & (centers < owned[:, 1])).all(axis=1)]
            if len(xyz):
                triangles += len(xyz)
                low = np.minimum(low, xyz.min(axis=(0, 1)))
                high = np.maximum(high, xyz.max(axis=(0, 1)))
                area += float(np.linalg.norm(
                    np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1
                ).sum() * 0.5)
        if triangles:
            bounds = np.column_stack((low, high)).ravel().tolist()
    return {
        "input_extent": extent.tolist(),
        "owned_extent": owned.tolist(),
        "raw_triangles": raw_triangles,
        "triangles": triangles,
        "vertices": mesh.GetNumberOfPoints(),
        "area": area,
        "bounds": bounds,
    }


def benchmark(path, field, iso, repetitions, warmups, controller, rank, ranks):
    source = simple.XMLImageDataReader(FileName=[path])
    source.PointArrayStatus = [field]
    source.UpdatePipeline()
    samples = []
    for trial in range(int(warmups) + int(repetitions)):
        contour = simple.Contour(Input=source)
        contour.ContourBy = ["POINTS", field]
        contour.Isosurfaces = [float(iso)]
        contour.ComputeNormals = 1
        contour.ComputeScalars = 1
        if controller:
            controller.Barrier()
        start = time.perf_counter()
        contour.UpdatePipeline()
        elapsed = (time.perf_counter() - start) * 1000
        if trial >= int(warmups):
            samples.append(elapsed)
        if len(samples) == int(repetitions):
            result = geometry(
                source.GetClientSideObject().GetOutputDataObject(0),
                contour.GetClientSideObject().GetOutputDataObject(0),
                ranks > 1,
            )
            result.update(
                rank=rank, ranks=ranks, vtk=vtkVersion.GetVTKVersion(),
                pv=str(simple.GetParaViewVersion()),
                threads=vtkSMPTools.GetEstimatedNumberOfThreads(),
                thread_backend=vtkSMPTools.GetBackend(), samples_ms=samples,
            )
            output = result
        simple.Delete(contour)
    simple.Delete(source)
    return output


spec, repetitions, warmups, prefix = sys.argv[1:]
controller = vtkMultiProcessController.GetGlobalController()
rank = controller.GetLocalProcessId() if controller else 0
ranks = controller.GetNumberOfProcesses() if controller else 1
cases = json.loads(Path(spec).read_text())
results = {
    case["name"]: benchmark(case["path"], case["field"], case["iso"], repetitions, warmups,
                            controller, rank, ranks)
    for case in cases
}
Path(f"{prefix}.{rank}.json").write_text(json.dumps(results) + "\n")
