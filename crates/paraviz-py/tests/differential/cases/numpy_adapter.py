"""Differential case: vtk.numpy_interface.dataset_adapter + view.Set() + _DisableFirstRenderCameraReset."""

import os
import sys

import numpy as np
import vtk.numpy_interface.dataset_adapter as dsa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import trace as T
from paraview.servermanager import Fetch
from paraview.simple import *

IGNORE = ["render.size"]
TOL = {
    "fetches.wavelet.num_points": 0.0,
    "fetches.wavelet.num_cells": 0.0,
    "fetches.wavelet.bounds": 1e-4,
    "fetches.wavelet.arrays.POINTS:RTData.range": 1e-2,
    "fetches.wavelet.arrays.POINTS:RTData.mean": 1e-2,
    "misc.rtdata_mean": 1e-2,
    "misc.rtdata_max": 1e-2,
    "misc.points_norm_mean": 1e-2,
}


def main(out_path):
    t = T.begin()
    _DisableFirstRenderCameraReset()

    w = Wavelet()
    w.Set(WholeExtent=[-3, 3, -3, 3, -3, 3])
    w.UpdatePipeline()
    T.trace_fetch(t, "wavelet", w)

    wrapped_w = dsa.WrapDataObject(Fetch(w))
    arr = wrapped_w.PointData["RTData"]

    c = Contour(Input=w)
    c.ContourBy = ["POINTS", "RTData"]
    c.Isosurfaces = [150.0]
    c.UpdatePipeline()
    wrapped_c = dsa.WrapDataObject(Fetch(c))
    pts = wrapped_c.Points
    t["misc"] = {
        "keys": list(wrapped_w.PointData.keys()),
        "is_ndarray": bool(isinstance(arr, np.ndarray)),
        "shape": list(arr.shape),
        "points_is_ndarray": bool(isinstance(pts, np.ndarray)),
        "points_ndim": int(pts.ndim),
        "points_cols": int(pts.shape[1]),
        "rtdata_mean": float(np.mean(arr)),
        "rtdata_max": float(np.max(arr)),
        "points_norm_mean": float(np.mean(np.linalg.norm(pts, axis=1))),
    }

    rep = Show(c)
    ColorBy(rep, ("POINTS", "RTData"))
    view = GetRenderView()
    view.Set(ViewSize=[320, 240])
    Render(view)
    T.trace_pipeline(t)
    T.finish(t, out_path)
