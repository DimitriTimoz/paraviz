"""Differential case: real ParaView 6 trace workflow (CreateLayout, Set, SetActiveSource, LUT/OTF/ScalarBar)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import trace as T
from paraview.simple import *

IGNORE = ["render.size"]
TOL = {
    "fetches.slice.num_points": 0.5,
    "fetches.slice.num_cells": 0.5,
    "fetches.slice.bounds": 0.05,
    "fetches.slice.arrays.POINTS:RTData.range": 0.1,
    "fetches.slice.arrays.POINTS:RTData.mean": 0.1,
}


def main(out_path):
    t = T.begin()
    _DisableFirstRenderCameraReset()

    view = CreateRenderView()
    layout = CreateLayout(name="Layout #1")
    layout.AssignView(0, view)
    layout.SetSize(320, 240)
    SetActiveView(view)

    w = Wavelet(registrationName="Wavelet1")
    w.Set(WholeExtent=[-4, 4, -4, 4, -4, 4])
    UpdatePipeline(proxy=w)

    sl = Slice(registrationName="Slice1", Input=w)
    sl.Set(SliceType="Plane")
    SetActiveSource(sl)
    UpdatePipeline(proxy=sl)
    T.trace_fetch(t, "slice", sl)

    rep = Show(sl, view)
    ColorBy(rep, ("POINTS", "RTData"))
    rep.RescaleTransferFunctionToDataRange(True, False)
    rep.SetScalarBarVisibility(view, True)
    lut = GetColorTransferFunction("RTData")
    otf = GetOpacityTransferFunction("RTData")
    sb = GetScalarBar(lut, view)
    t["misc"] = {
        "has_layout": layout is not None,
        "active_is_slice": GetActiveSource() is sl,
        "found_wavelet": FindSource("Wavelet1") is w,
        "has_otf": otf is not None,
        "has_sb": sb is not None,
    }
    Render(view)
    T.trace_pipeline(t)
    T.finish(t, out_path)
