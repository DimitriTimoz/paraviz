"""Compatibility tests: classic `paraview.simple` scripts running unmodified on ParaViz.

Run with:  python -m pytest tests/ -q   (inside the maturin venv)
"""

import json
import os

import pytest

import paraviz
from paraview.simple import *  # noqa: F401,F403 — exactly like a ParaView script
import paraview.simple as pvs


@pytest.fixture(autouse=True)
def fresh_session():
    Disconnect()
    yield
    Disconnect()


def _sess():
    return pvs._get_session()


# ---------------------------------------------------------------------------
# Classic ParaView script, end to end
# ---------------------------------------------------------------------------


def test_classic_paraview_script(tmp_path):
    # 1. produce a dataset file through the compat API itself
    w = Wavelet()
    vti = str(tmp_path / "wavelet.vti")
    SaveData(vti, proxy=w)
    assert os.path.getsize(vti) > 0

    # 2. the classic reader -> filter -> show -> render script, unmodified
    reader = XMLImageDataReader(FileName=[vti])
    reader.UpdatePipeline()

    info = reader.GetDataInformation()
    assert info.GetNumberOfPoints() > 0
    arr = info.PointData.GetArray("RTData")
    assert arr is not None and arr.GetNumberOfComponents() == 1
    rmin, rmax = arr.GetRange()
    assert rmin < rmax

    contour = Contour(Input=reader)
    contour.SelectInputScalars = ["POINTS", "RTData"]
    contour.ContourValue = [0.5 * (rmin + rmax)]
    contour.ComputeNormals = True
    contour.UpdatePipeline()

    Show(contour, representation="Surface With Edges")
    Hide(reader)
    ColorBy(contour, ("POINTS", "RTData"))

    lut = GetColorTransferFunction("RTData")
    lut.ApplyPreset("Viridis (matplotlib)", True)

    view = GetRenderView()
    view.ViewSize = [320, 240]
    Render()

    png = str(tmp_path / "out.png")
    SaveScreenshot(png)
    assert os.path.getsize(png) > 1000

    # pipeline introspection
    sources = GetSources()
    filters = GetFilters()
    assert any("wavelet" in k.lower() for k in sources)
    assert any("Contour" in k for k in filters)

    # config round-trip check: iso value landed in the Rust FilterConfig
    cfg = json.loads(_sess().filter_cfg_json(contour._node_id))
    assert cfg["Contour"]["iso_values"] == [0.5 * (rmin + rmax)]
    assert cfg["Contour"]["field_name"] == "RTData"
    assert cfg["Contour"]["compute_normals"] is True

    # display properties reflect Show/ColorBy
    dp = GetDisplayProperties(contour)
    assert dp.Visibility is True
    assert dp.Representation == "Surface With Edges"
    assert dp.ColorArrayName == ["POINTS", "RTData"]

    # reader hidden
    style = json.loads(_sess().style_json(reader._node_id))
    assert style["visible"] is False


def test_gpu_render_available():
    assert paraviz.Session.gpu_available() is True
    w = Wavelet()
    Show(w)
    Render()
    rgba = _sess().render_rgba(64, 64)
    assert len(rgba) == 64 * 64 * 4


# ---------------------------------------------------------------------------
# Property mapping details
# ---------------------------------------------------------------------------


def test_source_properties():
    s = Sphere()
    s.Center = [1.0, 2.0, 3.0]
    s.Radius = 2.5
    s.ThetaResolution = 64
    cfg = json.loads(_sess().source_cfg_json(s._node_id))
    assert cfg["Sphere"]["center"] == [1.0, 2.0, 3.0]
    assert cfg["Sphere"]["radius"] == 2.5
    assert cfg["Sphere"]["theta_resolution"] == 64
    # read-back through the ParaView attribute
    assert s.Radius == 2.5


def test_clip_plane_properties():
    s = Sphere()
    clip = Clip(Input=s)
    clip.ClipType = "Plane"
    clip.Origin = [0.0, 0.0, 0.1]
    clip.Normal = [0.0, 0.0, 1.0]
    clip.InsideOut = True
    cfg = json.loads(_sess().filter_cfg_json(clip._node_id))
    assert cfg["Clip"]["function"] == {"Plane": {"origin": [0.0, 0.0, 0.1], "normal": [0.0, 0.0, 1.0]}}
    assert cfg["Clip"]["invert"] is True


def test_clip_sphere_properties():
    s = Sphere()
    clip = Clip(Input=s)
    clip.ClipType = "Sphere"
    clip.Center = [0.0, 0.0, 0.0]
    clip.Radius = 0.3
    cfg = json.loads(_sess().filter_cfg_json(clip._node_id))
    assert cfg["Clip"]["function"] == {"Sphere": {"center": [0.0, 0.0, 0.0], "radius": 0.3}}


def test_threshold_properties():
    w = Wavelet()
    t = Threshold(Input=w)
    t.SelectInputScalars = ["CELLS", "RTData"]
    t.ThresholdRange = [0.1, 0.9]
    cfg = json.loads(_sess().filter_cfg_json(t._node_id))
    assert cfg["Threshold"]["field_name"] == "RTData"
    assert cfg["Threshold"]["association"] == "Cell"
    assert cfg["Threshold"]["min"] == 0.1
    assert cfg["Threshold"]["max"] == 0.9


def test_stream_tracer_properties():
    w = Wavelet()
    st = StreamTracer(Input=w)
    st.SeedType = "Line"
    st.Point1 = [-1.0, 0.0, 0.0]
    st.Point2 = [1.0, 0.0, 0.0]
    st.Resolution = 20
    st.IntegrationDirection = "FORWARD"
    st.IntegratorType = "RK45"
    st.MaximumSteps = 1000
    cfg = json.loads(_sess().filter_cfg_json(st._node_id))
    assert cfg["StreamTracer"]["seeds"] == {"Line": {"p1": [-1.0, 0.0, 0.0], "p2": [1.0, 0.0, 0.0], "count": 20}}
    assert cfg["StreamTracer"]["direction"] == "Forward"
    assert cfg["StreamTracer"]["integrator"] == "Rk45"
    assert cfg["StreamTracer"]["max_steps"] == 1000


def test_calculator_and_glyph_properties():
    w = Wavelet()
    calc = Calculator(Input=w)
    calc.Function = "RTData*2"
    calc.ResultArrayName = "double"
    calc.AttributeType = "Point Data"
    cfg = json.loads(_sess().filter_cfg_json(calc._node_id))
    assert cfg["Calculator"] == {
        "expression": "RTData*2",
        "result_name": "double",
        "association": "Point",
    }

    g = Glyph(Input=w)
    g.GlyphType = "Arrow"
    g.ScaleMode = "Data Scaling Off"
    g.ScaleFactor = 0.1
    cfg = json.loads(_sess().filter_cfg_json(g._node_id))
    assert cfg["Glyph"]["shape"] == "Arrow"
    assert cfg["Glyph"]["scale_mode"] == "Constant"
    assert cfg["Glyph"]["scale_factor"] == 0.1


def test_unknown_reader_fallback(tmp_path):
    w = Wavelet()
    vti = str(tmp_path / "w.vti")
    SaveData(vti, proxy=w)
    # a reader class name paraview.simple would not know -> auto file reader
    r = pvs.SomeExoticReader(FileName=[vti])
    r.UpdatePipeline()
    info = r.GetDataInformation()
    assert info.PointData.GetArray("RTData") is not None


def test_append_geometry():
    a = Sphere()
    b = Cone()
    app = AppendGeometry(Input=[a, b])
    app.UpdatePipeline()
    info = app.GetDataInformation()
    assert info.GetNumberOfPoints() > 0


def test_delete_and_rename():
    s = Sphere()
    RenameSource("MySphere", s)
    names = [n[1] for n in _sess().nodes()]
    assert "MySphere" in names
    Delete(s)
    assert all(n[0] != s._node_id for n in _sess().nodes())


def test_animation_scene_time():
    w = Wavelet()
    scene = GetAnimationScene()
    scene.AnimationTime = 0.0
    scene.GoToLast()
    steps = _sess().time_steps()
    assert isinstance(steps, list)


def test_lut_rgb_points():
    w = Wavelet()
    Show(w)
    lut = GetColorTransferFunction("RTData")
    lut.RGBPoints = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    style = json.loads(_sess().style_json(w._node_id))
    stops = style["colormap"]["stops"]
    assert stops[0]["t"] == 0.0 and stops[-1]["t"] == 1.0
    assert lut.RGBPoints[0] == 0.0 and lut.RGBPoints[-1] == 1.0


def test_state_json_contains_pipeline():
    w = Wavelet()
    c = Contour(Input=w)
    c.ContourValue = [123.0]
    state = _sess().save_state_json()
    assert "Contour" in state and "123.0" in state


def test_import_star_exports():
    for name in ("XMLUnstructuredGridReader", "Sphere", "Contour", "Clip", "Render",
                 "Show", "Hide", "ColorBy", "SaveScreenshot", "GetRenderView", "Fetch"):
        assert name in pvs.__all__


# ---------------------------------------------------------------------------
# Fetch: client-side data access (paraview.servermanager-style)
# ---------------------------------------------------------------------------


def test_fetch_source_arrays_and_points():
    import numpy as np
    from vtk.util.numpy_support import vtk_to_numpy

    w = Wavelet()
    data = Fetch(w)
    assert data.GetNumberOfPoints() > 0

    rt = data.PointData["RTData"]
    assert rt.GetName() == "RTData"
    assert rt.GetNumberOfComponents() == 1
    a = vtk_to_numpy(rt)
    assert isinstance(a, np.ndarray)
    assert a.ndim == 1 and a.shape[0] == data.GetNumberOfPoints()
    rmin, rmax = rt.GetRange()
    assert rmin <= float(a.min()) and float(a.max()) <= rmax

    pts = vtk_to_numpy(data.GetPoints().GetData())
    assert pts.shape == (data.GetNumberOfPoints(), 3)
    b = data.GetBounds()
    assert pts[:, 0].min() >= b[0] - 1e-4 and pts[:, 0].max() <= b[3] + 1e-4

    # np.asarray works directly on the array view
    assert np.asarray(rt).shape == a.shape


def test_fetch_from_file_reader(tmp_path):
    import numpy as np
    from vtkmodules.util.numpy_support import vtk_to_numpy  # VTK 9.x import path

    w = Wavelet()
    vti = str(tmp_path / "w.vti")
    SaveData(vti, proxy=w)

    r = XMLImageDataReader(FileName=[vti])
    data = Fetch(r)
    assert data.GetNumberOfPoints() > 0
    a = vtk_to_numpy(data.PointData["RTData"])
    assert a.shape[0] == data.GetNumberOfPoints()
    # image data exposes its implicit geometry through extent/origin/spacing
    assert len(data.GetDimensions()) == 3
    assert len(data.GetOrigin()) == 3
    assert len(data.GetSpacing()) == 3


def test_fetch_filter_output_and_cells():
    import numpy as np
    from vtk.util.numpy_support import vtk_to_numpy

    s = Sphere()
    s.Radius = 1.0
    surf = ExtractSurface(Input=s)
    data = Fetch(surf)
    cells = data.GetCells()
    assert cells.GetNumberOfCells() > 0
    conn = cells.connectivity
    types = cells.types
    assert len(conn) > 0 and len(types) == cells.GetNumberOfCells()
    pts = vtk_to_numpy(data.GetPoints().GetData())
    assert pts.max() <= 1.0 + 1e-4  # sphere radius 1


def test_fetch_time_step():
    w = Wavelet()
    scene = GetAnimationScene()
    scene.AnimationTime = 0.0
    data = Fetch(w, time=0.0)
    assert data.GetNumberOfPoints() > 0


def test_servermanager_module():
    from paraview.servermanager import Fetch as SMFetch

    w = Wavelet()
    data = SMFetch(w)
    assert data.PointData.GetArray("RTData").GetNumberOfTuples() == data.GetNumberOfPoints()


def test_numpy_to_vtk_roundtrip():
    import numpy as np
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    a = np.arange(12, dtype=np.float32).reshape(4, 3)
    arr = numpy_to_vtk(a, deep=True)
    assert arr.GetNumberOfComponents() == 3
    assert arr.GetNumberOfTuples() == 4
    back = vtk_to_numpy(arr)
    assert np.array_equal(back, a)


def test_export_html_ab_single_file(tmp_path):
    """A/B compare export: one self-contained .html with slider + common legend."""
    w = Wavelet()
    w.WholeExtent = [-4, 4, -4, 4, -4, 4]
    a = Contour(Input=w)
    a.ContourValue = [120.0]
    b = Contour(Input=w)
    b.ContourValue = [200.0]
    a.UpdatePipeline()
    b.UpdatePipeline()

    out = tmp_path / "ab.html"
    _sess().export_html_ab(a._node_id, b._node_id, str(out), True)
    html = out.read_text()
    assert html.count("<canvas") == 1
    assert 'id="abSlider"' in html
    assert 'id="legendBar"' in html
    assert '"labelA":"Contour"' in html
    assert '"array":"RTData"' in html


def test_vtk_numpy_interface_dataset_adapter():
    import numpy as np
    import vtk.numpy_interface.dataset_adapter as dsa
    import vtkmodules.numpy_interface.dataset_adapter as dsa_v9

    assert dsa.WrapDataObject is dsa_v9.WrapDataObject

    w = Wavelet()
    w.WholeExtent = [-3, 3, -3, 3, -3, 3]
    w.UpdatePipeline()
    raw = Fetch(w)
    wrapped = dsa.WrapDataObject(raw)

    assert isinstance(wrapped, dsa.DataSet)
    assert isinstance(wrapped, dsa.DataObject)
    assert wrapped.HasAttributes(0)
    assert "RTData" in wrapped.PointData.keys()

    arr = wrapped.PointData["RTData"]
    assert isinstance(arr, dsa.VTKArray)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (raw.GetNumberOfPoints(),)
    assert hasattr(arr, "VTKObject")
    assert hasattr(arr, "DataSet")
    assert arr.VTKObject.GetName() == "RTData"
    assert wrapped.PointData.GetArray(0).shape == arr.shape

    pts = wrapped.Points
    assert isinstance(pts, dsa.VTKArray)
    assert isinstance(pts, np.ndarray)
    assert pts.shape == (raw.GetNumberOfPoints(), 3)

    with pytest.raises(TypeError):
        len(wrapped.PointData)
    with pytest.raises(Exception):
        dsa.WrapDataObject(w)


def test_paraview6_trace_set_and_disable_first_render_camera_reset():
    _DisableFirstRenderCameraReset()
    view = GetRenderView()
    ret = view.Set(
        ViewSize=[640, 480],
        Background=[0.1, 0.2, 0.3],
        CameraPosition=[0.0, 0.0, 10.0],
    )
    assert ret is view
    assert view.ViewSize == [640, 480]
    assert view.Background == [0.1, 0.2, 0.3]

    w = Wavelet()
    w.Set(WholeExtent=[-2, 2, -2, 2, -2, 2])
    assert w.WholeExtent == [-2, 2, -2, 2, -2, 2]
    rep = Show(w)
    rep.Set(Representation="Wireframe")
    assert rep.Representation == "Wireframe"


def test_paraview_full_trace_layout_and_helpers(tmp_path):
    """End-to-end ParaView 6 trace pattern: CreateLayout, registrationName, LUT, OTF, ScalarBar."""
    _DisableFirstRenderCameraReset()
    renderView1 = CreateRenderView()
    renderView1.Set(ViewSize=[400, 300], Background=[0.2, 0.2, 0.2])

    layout1 = CreateLayout(name="Layout #1")
    layout1.AssignView(0, renderView1)
    layout1.SetSize(400, 300)
    assert GetLayout(renderView1) is layout1
    assert "Layout #1" in GetLayouts()
    assert FindViewOrCreate("RenderView", viewtype="RenderView") is renderView1

    w = Wavelet(registrationName="Wavelet1")
    w.Set(WholeExtent=[-3, 3, -3, 3, -3, 3])
    assert GetActiveSource() is w
    assert FindSource("Wavelet1") is w

    sl = Slice(registrationName="Slice1", Input=w)
    sl.Set(SliceType="Plane")
    SetActiveSource(sl)
    assert GetActiveSource() is sl
    UpdatePipeline(proxy=sl)

    rep = Show(sl, renderView1, representationType="Surface")
    assert GetRepresentation(sl, renderView1).Representation == "Surface"
    ColorBy(rep, ("POINTS", "RTData"), separate=False)
    rep.RescaleTransferFunctionToDataRange(True, False)
    assert rep.SetScalarBarVisibility(renderView1, True) is True

    lut = GetColorTransferFunction("RTData")
    otf = GetOpacityTransferFunction("RTData")
    otf.Set(Points=[0.0, 0.0, 0.5, 0.0, 255.0, 1.0, 0.5, 0.0])
    sb = GetScalarBar(lut, renderView1)
    sb.Set(Title="RTData", ComponentTitle="Value")
    assert sb.Title == "RTData"

    tk = GetTimeKeeper()
    assert isinstance(tk.TimestepValues, list)

    png = str(tmp_path / "trace_out.png")
    SaveScreenshot(png, renderView1)
    assert os.path.getsize(png) > 1000


def test_servermanager_star_import_and_slice_type():
    ns = {}
    exec("from paraview.simple import *", ns)
    assert "servermanager" in ns

    w = ns["Wavelet"]()
    sl = ns["Slice"](Input=w)
    sl.SliceType.Normal = [-1.0, 0.0, 0.0]
    sl.SliceType.Origin = [0.5, 0.0, 0.0]
    assert sl.Normal == pytest.approx([-1.0, 0.0, 0.0])
    assert sl.Origin == pytest.approx([0.5, 0.0, 0.0])

    fetched = ns["servermanager"].Fetch(sl)
    assert fetched.GetNumberOfPoints() > 0

    cl = ns["Clip"](Input=w)
    cl.ClipType.Normal = [0.0, 1.0, 0.0]
    cl.ClipType = "Sphere"
    cl.ClipType.Radius = 2.0
    assert cl.ClipType == "Sphere"
    assert cl.ClipType.Radius == pytest.approx(2.0)


def test_xdmf_slice_trace_with_offsets_and_visibility(tmp_path):
    path = tmp_path / "volume.xdmf"
    path.write_text("""<Xdmf Version="3.0"><Domain><Grid GridType="Uniform">
      <Topology TopologyType="Tetrahedron" NumberOfElements="1">
        <DataItem Dimensions="1 4" Format="XML">0 1 2 3</DataItem>
      </Topology>
      <Geometry GeometryType="XYZ">
        <DataItem Dimensions="4 3" Format="XML">
          -1 0 7.5  1 0 7.5  0 1 7.5  0 0 8.5
        </DataItem>
      </Geometry>
      <Attribute Name="Velocity" Center="Node" AttributeType="Scalar">
        <DataItem Dimensions="4" Format="XML">1 3 2 2</DataItem>
      </Attribute>
    </Grid></Domain></Xdmf>""")
    source = XDMFReader(FileNames=[str(path)])
    cut = Slice(registrationName="Slice1", Input=source)
    cut.SliceType.Normal = [-1.0, 0.0, 0.0]
    cut.SliceOffsetValues = [0.0]
    cut.SliceType.Origin = [0.0, 0.0, 7.500000000000001]

    assert not GetDisplayProperties(cut).Visibility
    Show(cut)
    assert not GetDisplayProperties(source).Visibility
    data = Fetch(cut)
    assert data.GetNumberOfCells() > 0
    assert data.GetBounds()[:2] == pytest.approx([0.0, 0.0])
    assert data.PointData["Velocity"].GetRange() == pytest.approx([2.0, 2.0])

    cut.SliceOffsetValues = [0.25, 0.5]
    data = Fetch(cut)
    assert data.GetBounds()[:2] == pytest.approx([-0.5, -0.25])
    assert data.PointData["Velocity"].GetRange() == pytest.approx([1.5, 1.75])
    cut.SliceOffsetValues = []
    assert Fetch(cut).GetNumberOfCells() == 0


def test_screenshot_honors_view_use_light(tmp_path):
    sphere = Sphere()
    Show(sphere)
    view = GetRenderView()
    view.ViewSize = [120, 120]
    ResetCamera(view)

    path = tmp_path / "light.png"
    SaveScreenshot(path, view)
    lit = path.read_bytes()
    view.UseLight = 0
    SaveScreenshot(path, view)
    assert path.read_bytes() != lit
    view.UseLight = 1
    SaveScreenshot(path, view)
    assert path.read_bytes() == lit


def test_view_camera_and_pre_show_lut_colors(tmp_path):
    view = CreateView("RenderView")
    view.Set(
        ViewSize=[640, 128],
        InteractionMode="2D",
        CenterOfRotation=[0.0, 0.0, 8.1],
        CameraPosition=[-30.0, 0.0, 8.1],
        CameraFocalPoint=[0.0, 0.0, 8.1],
        CameraViewUp=[0.0, 1.0, 0.0],
        CameraParallelScale=1.1,
    )
    assert view.CameraParallelProjection == 1

    w = Wavelet()
    lut = GetColorTransferFunction("RTData")
    lut.ApplyPreset("Viridis", False)
    lut.RGBPoints = [50.0, 0.0, 0.0, 1.0, 200.0, 1.0, 0.0, 0.0]
    lut.RescaleTransferFunction(50.0, 200.0)

    rep = Show(w, view)
    ColorBy(rep, ("POINTS", "RTData"))

    import json
    sess = GetActiveView()
    assert sess is view
    from paraview.simple import _get_session
    style = json.loads(_get_session().style_json(w._node_id))
    assert style["scalar_range"] == pytest.approx([50.0, 200.0])
    stops = style["colormap"]["stops"]
    assert len(stops) == 2
    assert stops[0]["t"] == pytest.approx(0.0)
    assert stops[1]["t"] == pytest.approx(1.0)

    png = str(tmp_path / "cam_2d.png")
    SaveScreenshot(png, view)
    assert os.path.getsize(png) > 500


def test_display_set_color_array_and_scalar_bar(tmp_path):
    view = CreateView("RenderView")
    w = Wavelet()
    display = Show(w, view)
    display.Set(
        Representation="Surface",
        ColorArrayName=["POINTS", "RTData"],
    )
    color = GetColorTransferFunction("RTData")
    color.ApplyPreset("Viridis (matplotlib)", True)
    display.RescaleTransferFunctionToDataRange(True, True)

    colorBar = GetScalarBar(color, view)
    colorBar.Set(
        AutoOrient=0,
        WindowLocation="Any Location",
        Position=[0.93, 0.1],
        Title="RTData",
        ComponentTitle="Magnitude",
        TitleBold=1,
        ScalarBarLength=0.8,
    )

    from paraview.simple import _get_session
    state = json.loads(_get_session().save_state_json())
    assert state["settings"]["show_scalar_bar"] is True
    assert state["settings"]["scalar_bar"]["custom_title"] == "RTData (Magnitude)"
    assert state["settings"]["scalar_bar"]["pos"] == pytest.approx([0.93, 0.1], abs=1e-4)

    png = str(tmp_path / "scalar_bar.png")
    SaveScreenshot(png, view)
    assert os.path.getsize(png) > 1000


def test_plot_over_line_creates_arc_length():
    from paraview.simple import Wavelet, PlotOverLine
    import paraview.servermanager as sm

    w = Wavelet()
    line = PlotOverLine(Input=w)
    line.Point1 = [-5.0, 0.0, 0.0]
    line.Point2 = [5.0, 0.0, 0.0]
    line.Resolution = 20

    from vtkmodules.util.numpy_support import vtk_to_numpy

    data = sm.Fetch(line)
    assert "arc_length" in data.PointData
    arc = vtk_to_numpy(data.PointData["arc_length"])
    assert len(arc) == 21
    assert arc[0] == pytest.approx(0.0, abs=1e-5)
    assert arc[-1] == pytest.approx(10.0, abs=1e-5)


def test_fetched_numpy_arrays_are_writable():
    import numpy as np
    import vtk.numpy_interface.dataset_adapter as dsa
    from paraview.simple import Wavelet, Fetch

    w = Wavelet()
    wrapped = dsa.WrapDataObject(Fetch(w))
    arr = wrapped.PointData["RTData"]
    assert arr.flags.writeable
    out = np.nan_to_num(arr[:], 0.0)
    assert out.shape == arr.shape


def test_fetch_snapshot_survives_pipeline_change_and_writable_range_is_fresh():
    import numpy as np
    from paraview.simple import Fetch, Wavelet

    source = Wavelet(WholeExtent=[0, 2, 0, 2, 0, 2])
    old = Fetch(source)
    source.WholeExtent = [0, 3, 0, 3, 0, 3]
    assert Fetch(source).GetNumberOfPoints() == 64
    array = old.PointData["RTData"]
    pixels = np.array(array, copy=False)
    assert pixels.shape == (27,)
    pixels[:] = 42
    assert array.GetRange() == [42, 42]
    assert old.GetPoints().GetData().GetNumberOfTuples() == 27


def test_strict_compatibility_rejects_ignored_and_unknown_properties():
    from paraview.simple import LoadPlugin, SetStrictCompatibility, Sphere, Threshold

    proxy = Threshold(Input=Sphere())
    SetStrictCompatibility(True)
    try:
        with pytest.raises(NotImplementedError, match="SelectedComponent"):
            proxy.SelectedComponent = 2
        with pytest.raises(AttributeError, match="Typo"):
            proxy.Typo = 10
        with pytest.raises(NotImplementedError, match="plugins"):
            LoadPlugin("example")
        proxy.LowerThreshold = 0.125
        assert proxy.LowerThreshold == 0.125
    finally:
        SetStrictCompatibility(False)


def test_paraviz_version_matches_package_metadata():
    import importlib.metadata
    import paraviz

    assert paraviz.__version__ == importlib.metadata.version("paraviz")


def test_display_properties_color_by_method_and_component():
    from paraview.simple import GetDisplayProperties, Show, Sphere

    sphere = Sphere()
    display = Show(sphere)
    assert isinstance(display, type(GetDisplayProperties(sphere)))
    display.ColorBy(["POINTS", "Normals", "X"])
    style = display._style()
    assert style["color_by"]["PointScalar"]["array"] == "Normals"
    assert style["color_by"]["PointScalar"]["component"] == 0
    display.ColorBy(["POINTS", "Normals", "Magnitude"])
    assert display._style()["color_by"]["PointScalar"]["component"] is None
    display.ColorBy(None)
    assert "Solid" in display._style()["color_by"]


def test_color_scaling_uses_selected_vector_component():
    sphere = Sphere()
    display = Show(sphere)
    display.ColorBy(("POINTS", "Normals", "Z"))
    display.RescaleTransferFunctionToDataRange()
    assert display._style()["scalar_range"] == pytest.approx([-1.0, 1.0])

    lut = GetColorTransferFunction("Normals")
    lut.VectorMode = "Component"
    lut.VectorComponent = 2
    display.ColorArrayName = ["POINTS", "Normals"]
    lut.ApplyPreset("Inferno (matplotlib)", True)
    assert display._style()["color_by"]["PointScalar"]["component"] == 2
    assert display._style()["scalar_range"] == pytest.approx([-1.0, 1.0])
    Hide(sphere)
    display.ColorBy(("POINTS", "Normals", "Z"))
    display.RescaleTransferFunctionToDataRange()
    assert not display.Visibility


def test_screenshot_scalar_bar_uses_requested_representation(tmp_path):
    other = Sphere(Center=[10.0, 0.0, 0.0])
    other_display = Show(other)
    other_display.ColorBy(("POINTS", "Normals", "Z"))
    other_display.RescaleTransferFunctionToDataRange(custom_range=[0, 0.00124])

    sphere = Sphere()
    display = Show(sphere)
    display.ColorBy(("POINTS", "Normals", "Z"))
    display.RescaleTransferFunctionToDataRange(custom_range=[0, 1.7])
    view = GetRenderView()
    view.Set(
        ViewSize=[480, 360],
        CameraPosition=[0.0, 0.0, 4.0],
        CameraFocalPoint=[0.0, 0.0, 0.0],
        OrientationAxesVisibility=0,
    )
    display.SetScalarBarVisibility(view, True)

    path = tmp_path / "legend.png"
    SaveScreenshot(path, view)
    with_other = path.read_bytes()
    Hide(other, view)
    SaveScreenshot(path, view)
    assert path.read_bytes() == with_other


def test_screenshot_background_palette_is_temporary(tmp_path):
    view = GetRenderView()
    view.Set(ViewSize=[96, 64], OrientationAxesVisibility=0)
    path = tmp_path / "background.png"
    SaveScreenshot(path, view)
    default = path.read_bytes()

    SaveScreenshot(path, view, OverrideColorPalette="WhiteBackground")
    white = path.read_bytes()
    assert white != default
    SaveScreenshot(path, view)
    assert path.read_bytes() == default
    view.Background = [1.0, 1.0, 1.0]
    SaveScreenshot(path, view)
    assert path.read_bytes() == white
