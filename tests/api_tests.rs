use paraviz::prelude::*;
use std::fs;

#[test]
fn fluent_pipeline_render_and_state_roundtrip() {
    let mut pv = ParaViz::new();
    let wav = pv
        .add_source_cfg("Wavelet", SourceConfig::Wavelet(WaveletSource::with_extent(8)))
        .unwrap();
    pv.hide(wav);

    let iso = pv
        .add_filter_cfg(
            "Iso",
            wav,
            FilterConfig::Contour(ContourFilter::new("RTData", vec![120.0, 180.0])),
        )
        .unwrap();
    pv.show(iso)
        .representation(Representation::SurfaceWithEdges)
        .colormap(ColorMapPreset::Viridis)
        .color_by_point("RTData");

    pv.camera_preset(CameraPreset::Isometric).unwrap();

    let rgba = pv.render_rgba(256, 192).unwrap();
    assert_eq!(rgba.len(), 256 * 192 * 4);
    // Ensure rendered image is not uniform solid color
    let first = &rgba[0..4];
    let differs = rgba.as_chunks::<4>().0.iter().any(|px| px != first);
    assert!(differs, "Rendered image should contain shaded geometry");

    // Save/load JSON state
    let json = pv.save_state_json().unwrap();
    let mut restored = ParaViz::load_state_json(&json).unwrap();
    assert_eq!(restored.nodes().len(), 2);
    let rgba2 = restored.render_rgba(128, 96).unwrap();
    assert_eq!(rgba2.len(), 128 * 96 * 4);

    // Rust Trace generation
    let trace = pv.to_rust_trace();
    assert!(trace.contains("add_source_cfg"));
    assert!(trace.contains("add_filter_cfg"));
    assert!(trace.contains("SourceConfig::from_json"));
    assert!(trace.contains("FilterConfig::from_json"));
    assert!(trace.contains("ColorMapPreset::Viridis"));
    assert!(trace.contains("color_by_point(\"RTData\")"));
}

#[test]
fn rust_trace_preserves_background_settings() {
    let mut pv = ParaViz::new();
    pv.settings.bg_top = [1.0, 0.125, 0.25];
    pv.settings.bg_bottom = [0.0, 0.5, 0.875];
    pv.settings.transparent_background = true;

    let trace = pv.to_rust_trace();
    assert!(trace.contains("pv.settings.bg_top = [1.0, 0.125, 0.25];"));
    assert!(trace.contains("pv.settings.bg_bottom = [0.0, 0.5, 0.875];"));
    assert!(trace.contains("pv.settings.transparent_background = true;"));
}

#[test]
fn all_demo_presets_render_cleanly() {
    for preset in DemoPreset::ALL {
        let mut pv = preset.build().expect("demo preset build");
        let tmp = std::env::temp_dir().join(format!("paraviz_test_{}.png", preset.slug()));
        pv.render_png(&tmp, 160, 120).expect("demo preset render_png");
        let meta = fs::metadata(&tmp).unwrap();
        assert!(meta.len() > 200, "PNG for {} too small", preset.slug());
        let _ = fs::remove_file(&tmp);
    }
}

#[test]
fn time_stepping_and_io_export() {
    let mut pv = ParaViz::new();
    let wav = pv
        .add_source_cfg("Wavelet", SourceConfig::Wavelet(WaveletSource::with_extent(4)))
        .unwrap();
    let steps = pv.all_time_steps();
    assert!(!steps.is_empty());

    let ds0 = pv.evaluate(wav).unwrap();
    pv.set_time(0.5);
    let ds1 = pv.evaluate(wav).unwrap();
    let s0 = ds0.point_data().unwrap().get("RTData").unwrap().get_scalar(0);
    let s1 = ds1.point_data().unwrap().get("RTData").unwrap().get_scalar(0);
    // vtkRTAnalyticSource is time-invariant (verified against ParaView 6.0.1)
    assert_eq!(s0, s1);

    let out_vti = std::env::temp_dir().join("paraviz_api_export.vti");
    pv.export_dataset(wav, &out_vti).unwrap();
    let reloaded = ParaViz::read_file(&out_vti).unwrap();
    assert_eq!(reloaded.num_points(), ds1.num_points());
    let _ = fs::remove_file(&out_vti);
}

#[test]
fn gpu_compute_contour_picking_and_glb_export() {
    let mut pv = ParaViz::new();
    let wav = pv
        .add_source_cfg("Wavelet", SourceConfig::Wavelet(WaveletSource::with_extent(8)))
        .unwrap();
    pv.hide(wav);

    let gpu_iso = pv
        .gpu_contour("GPU Iso", wav, Some("RTData"), 140.0)
        .unwrap();
    pv.show(gpu_iso)
        .representation(Representation::Surface)
        .colormap(ColorMapPreset::Viridis)
        .color_by_point("RTData");
    pv.settings.msaa_samples = 4;
    pv.settings.edl_enabled = true;
    pv.camera_preset(CameraPreset::Isometric).unwrap();

    let hit = pv.pick(160.0, 120.0, 320, 240).unwrap();
    assert!(hit.is_some(), "Center pick should hit GPU-contoured isosurface");

    let out_glb = std::env::temp_dir().join("paraviz_gpu_iso.glb");
    pv.export_glb(gpu_iso, &out_glb, true).unwrap();
    assert!(fs::metadata(&out_glb).unwrap().len() > 100);
    let _ = fs::remove_file(&out_glb);

    // State JSON roundtrip should also preserve custom/in-memory nodes (like gpu_iso)
    let state_json = pv.save_state_json().unwrap();
    let restored = ParaViz::load_state_json(&state_json).unwrap();
    assert_eq!(restored.nodes().len(), 2);
}

#[test]
fn multiblock_block_controls_time_annotation_and_preloaded_seed() {
    let mut mb = MultiBlockDataSet::new();
    let sphere = SphereSource {
        radius: 1.0,
        theta_resolution: 12,
        phi_resolution: 12,
        ..Default::default()
    }
    .execute(0.0)
    .unwrap();
    let cube = CubeSource {
        center: [3.0, 0.0, 0.0],
        ..Default::default()
    }
    .execute(0.0)
    .unwrap();
    mb.add_block("inlet", sphere);
    mb.add_block("wall", cube);

    let mut pv = ParaViz::new();
    let id = pv.add_dataset("Assembly", DataSet::MultiBlock(mb));
    pv.show(id)
        .hide_block("wall")
        .block_color("inlet", [0.9, 0.2, 0.2, 1.0]);
    pv.set_time(2.5);
    pv.settings.show_time_annotation = true;
    pv.settings.show_scalar_bar = true;
    pv.settings.scalar_bar.horizontal = true;
    pv.settings.annotations.push(ViewportAnnotation {
        id: 1,
        text: "CFD Case".into(),
        pos: [0.05, 0.08],
        font_size: 16.0,
        color: [1.0, 1.0, 1.0, 1.0],
        visible: true,
    });
    pv.camera_preset(CameraPreset::Isometric).unwrap();

    let scene = pv.build_scene().unwrap();
    assert_eq!(scene.settings.time_label.as_deref(), Some("Time: 2.5000"));
    assert!(scene.actors[0].style.hidden_blocks.contains("wall"));

    let rgba = pv.render_rgba(320, 240).unwrap();
    assert_eq!(rgba.len(), 320 * 240 * 4);
}

#[test]
fn state_roundtrip_preserves_live_inputs_and_unevaluated_datasets() {
    use paraviz::core::ArrayData;

    let mut session = ParaViz::new();
    let mut mesh = PolyData::new();
    mesh.points.push([0.0, 0.0, 0.0]);
    mesh.point_data.add_array(DataArray::new(
        "temperature", 1, ArrayData::F64(vec![f64::NAN]),
    ));
    session.add_dataset("Unmeasured temperature", DataSet::PolyData(mesh));
    let left = session.add_source_cfg("Left", SourceConfig::Cube(CubeSource::default())).unwrap();
    let right = session.add_source_cfg("Right", SourceConfig::Cube(CubeSource::default())).unwrap();
    session.append_nodes(vec![left, right]).unwrap();

    let json = session.save_state_json().unwrap();
    for json in [json.clone(), json.replace("\"NaN\"", "null")] {
        let mut restored = ParaViz::load_state_json(&json).unwrap();
        assert_eq!(restored.nodes().len(), 4);
        let data_id = restored.nodes()[0].id;
        let data = restored.evaluate(data_id).unwrap();
        assert!(data.point_data().unwrap().get("temperature").unwrap().get_scalar(0).is_nan());

        let right = restored.nodes()[2].id;
        let append = restored.nodes()[3].id;
        assert!(restored.evaluate(append).unwrap().bounds().max.x < 10.0);
        restored.update_source_cfg(right, SourceConfig::Cube(CubeSource {
            center: [10.0, 0.0, 0.0],
            ..Default::default()
        })).unwrap();
        assert!(restored.node(append).unwrap().dataset().is_none());
        assert!(restored.evaluate(append).unwrap().bounds().max.x > 10.0);
    }
}

#[test]
fn temporal_probe_samples_the_selected_pipeline_and_keeps_gaps() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("series.pvd");
    let frames = [(0.0, Some(-10.0)), (1.0, None), (2.0, Some(30.0))].map(|(time, value)| {
        let mut grid = ImageData::new([2, 2, 2], [0.0; 3], [1.0; 3]);
        if let Some(value) = value {
            grid.point_data.set_scalars(DataArray::scalars_f32("Pressure", vec![value; 8]));
        }
        (time, DataSet::ImageData(grid))
    });
    write_pvd_series(&path, &frames).unwrap();

    let mut session = ParaViz::new();
    let node = session.open(path).unwrap();
    session.set_time(2.0);
    let before = session.evaluate(node).unwrap();
    let isolated = session.add_source_cfg("Other times", SourceConfig::Wavelet(WaveletSource::default())).unwrap();
    assert!(!session.node(isolated).unwrap().time_steps.is_empty());

    let result = session.prepare_temporal_probe(node, TemporalProbeRequest {
        position: [0.5; 3],
        field: "Pressure".into(),
        component: 0,
    }).unwrap().run().unwrap();
    assert_eq!(result.samples.iter().map(|step| step.value).collect::<Vec<_>>(), vec![Some(-10.0), None, Some(30.0)]);
    assert!(result.to_csv().contains("1,,missing,\"Pressure\",0,0.5,0.5,0.5"));
    session.temporal_probe = Some((node, result.request.clone()));
    let restored = ParaViz::load_state_json(session.save_state_json().unwrap()).unwrap();
    let (restored_node, request) = restored.temporal_probe.clone().unwrap();
    assert_eq!(restored.prepare_temporal_probe(restored_node, request).unwrap().run().unwrap(), result);
    assert_eq!(session.time, 2.0);
    assert!(std::sync::Arc::ptr_eq(&before, &session.evaluate(node).unwrap()));

    let steps: Vec<_> = frames.iter().map(|(_, dataset)| dataset).collect();
    let statistics = TemporalStatisticsFilter::default().compute_over_steps(&steps).unwrap();
    let fields = statistics.point_data().unwrap();
    assert_eq!(fields.get("Pressure_average").unwrap().get_scalar(0), 10.0);
    assert_eq!(fields.get("Pressure_stddev").unwrap().get_scalar(0), 20.0);
}

#[test]
fn projects_survive_moves_relocation_and_offline_reopen() {
    let directory = tempfile::tempdir().unwrap();
    let original = directory.path().join("original");
    fs::create_dir_all(original.join("data")).unwrap();
    let series = original.join("data").join("run.pvd");
    let frames = [0.0, 1.0].map(|time| {
        let mut grid = ImageData::new([2, 2, 2], [0.0; 3], [1.0; 3]);
        grid.point_data.set_scalars(DataArray::scalars_f32("Pressure", vec![time as f32; 8]));
        (time, DataSet::ImageData(grid))
    });
    write_pvd_series(&series, &frames).unwrap();

    let mut session = ParaViz::new();
    let source = session.open(&series).unwrap();
    let join = session.append_nodes(vec![source]).unwrap();
    let request = TemporalProbeRequest {
        position: [0.5; 3],
        field: "Pressure".into(),
        component: 0,
    };
    session.temporal_probe = Some((source, request));
    session.set_time(1.0);
    session.show(join);

    let referenced = original.join("project.json");
    let portable = directory.path().join("portable.json");
    session.save_project(&referenced, ProjectSaveMode::Referenced).unwrap();
    session.save_project(&portable, ProjectSaveMode::Embedded).unwrap();
    let before = fs::read_to_string(&referenced).unwrap();
    assert!(before.contains("\"data/run.pvd\""));
    assert!(ParaViz::load_state_json(&before).is_err());
    let portable_contents = fs::read(&portable).unwrap();

    let moved = directory.path().join("moved");
    fs::rename(&original, &moved).unwrap();
    let moved_project = moved.join("project.json");
    let mut restored = ParaViz::load_project(&moved_project).unwrap();
    assert_eq!(restored.time, 1.0);
    assert_eq!(restored.all_time_steps(), vec![0.0, 1.0]);
    assert!(restored.update_visible().is_ok());

    let new_data_dir = directory.path().join("relocated_data");
    fs::rename(moved.join("data"), &new_data_dir).unwrap();
    assert!(ParaViz::load_project(&moved_project).is_err());
    let restored = ParaViz::load_project_with_relocation(&moved_project, |missing| {
        assert_eq!(missing, moved.join("data/run.pvd"));
        Some(new_data_dir.join("run.pvd"))
    }).unwrap();
    assert_eq!(fs::read_to_string(&moved_project).unwrap(), before);
    let (node, request) = restored.temporal_probe.clone().unwrap();
    let expected = restored.prepare_temporal_probe(node, request).unwrap().run().unwrap();

    fs::remove_dir_all(&new_data_dir).unwrap();
    let offline = ParaViz::load_project(&portable).unwrap();
    let (node, request) = offline.temporal_probe.clone().unwrap();
    assert_eq!(offline.prepare_temporal_probe(node, request).unwrap().run().unwrap(), expected);
    assert!(ParaViz::load_state_json(std::str::from_utf8(&portable_contents).unwrap()).is_ok());

    assert!(session.save_project(&portable, ProjectSaveMode::Embedded).is_err());
    assert_eq!(fs::read(&portable).unwrap(), portable_contents);
}

#[test]
fn export_html_ab_single_file_with_slider_and_common_legend() {
    let mut pv = ParaViz::new();
    let wav = pv
        .add_source_cfg("Wavelet", SourceConfig::Wavelet(WaveletSource::with_extent(6)))
        .unwrap();
    let iso_a = pv
        .add_filter_cfg(
            "IsoA",
            wav,
            FilterConfig::Contour(ContourFilter::new("RTData", vec![120.0])),
        )
        .unwrap();
    let iso_b = pv
        .add_filter_cfg(
            "IsoB",
            wav,
            FilterConfig::Contour(ContourFilter::new("RTData", vec![200.0])),
        )
        .unwrap();
    pv.show(iso_a).color_by_point("RTData");
    pv.show(iso_b).color_by_point("RTData");

    let out = std::env::temp_dir().join("paraviz_ab_test.html");
    pv.export_html_ab(iso_a, iso_b, &out, true).unwrap();
    let html = fs::read_to_string(&out).unwrap();
    let _ = fs::remove_file(&out);

    assert_eq!(html.matches("<canvas").count(), 1, "single canvas/file");
    assert!(html.contains(r#"id="abSlider""#), "A/B wipe slider missing");
    assert!(html.contains(r#"id="legendBar""#), "common legend missing");
    assert!(html.contains(r#""labelA":"IsoA""#));
    assert!(html.contains(r#""labelB":"IsoB""#));
    // common legend over the union of both RTData ranges
    assert!(html.contains(r#""array":"RTData""#));
    assert!(html.contains(r#""a":{"#), "side A payload missing");
    assert!(html.contains(r#""b":{"#), "side B payload missing");
}

#[test]
fn string_arguments_accept_str_string_and_ref() {
    // The public API takes `impl Into<String>` / `impl AsRef<str>`, so &str,
    // String and &String all work without manual conversion.
    let mut pv = ParaViz::new();
    let s = pv.add_source_cfg("Wavelet", SourceConfig::Wavelet(WaveletSource::with_extent(4))).unwrap();
    let owned: String = "Iso".to_string();
    let iso = pv
        .add_filter_cfg(&owned, s, FilterConfig::Contour(ContourFilter::new(String::from("RTData"), vec![150.0])))
        .unwrap();

    // FieldData lookups accept all string flavors
    let ds = pv.evaluate(iso).unwrap();
    let pd = paraviz::filters::extract_surface(ds.as_ref()).unwrap();
    let name_owned = "RTData".to_string();
    assert!(pd.point_data.get("RTData").is_some());
    assert!(pd.point_data.get(name_owned.clone()).is_some());
    assert!(pd.point_data.get(&name_owned).is_some());

    // from_name / from_slug / load_state_json accept String too
    assert!(paraviz::io::DatasetReader::from_name(String::from("STL")).is_some());
    assert!(paraviz::demos::DemoPreset::from_slug(String::from("wavelet")).is_some());
    let json = pv.save_state_json().unwrap();
    let _ = ParaViz::load_state_json(json.clone()).unwrap();

    // html viewer titles/labels accept String
    let out = std::env::temp_dir().join("paraviz_str_api.html");
    pv.export_html(iso, &out, false).unwrap();
    let html = fs::read_to_string(&out).unwrap();
    let _ = fs::remove_file(&out);
    assert!(html.contains("Iso"));
}

#[test]
fn temporal_statistics_follow_pvd_frames_without_collapsing_spatial_parts() {
    let dir = tempfile::tempdir().unwrap();
    let mut xml = String::from(r#"<VTKFile type="Collection"><Collection>"#);
    for (time, values) in [(0, [2.0, 10.0]), (1, [6.0, 14.0])] {
        for (part, value) in values.into_iter().enumerate().rev() {
            let name = format!("t{time}-{part}.vti");
            let mut image = ImageData::new([2; 3], [0.0; 3], [1.0; 3]);
            image
                .point_data
                .set_scalars(DataArray::scalars_f32("p", vec![value; 8]));
            image
                .cell_data
                .set_scalars(DataArray::scalars_f32("c", vec![2.0 * value]));
            write_dataset(dir.path().join(&name), &DataSet::ImageData(image)).unwrap();
            xml.push_str(&format!(
                r#"<DataSet timestep="{time}" group="mesh" part="{part}" file="{name}"/>"#
            ));
        }
    }
    xml.push_str("</Collection></VTKFile>");
    let pvd = dir.path().join("series.pvd");
    fs::write(&pvd, xml).unwrap();

    let mut session = ParaViz::new();
    let source = session.open(&pvd).unwrap();
    assert_eq!(session.all_time_steps(), [0.0, 1.0]);
    let stats = session
        .add_filter_cfg(
            "Statistics",
            source,
            FilterConfig::TemporalStatistics(TemporalStatisticsFilter::default()),
        )
        .unwrap();
    for time in [0.0, 1.0] {
        session.set_time(time);
        let result = session.evaluate(stats).unwrap();
        let DataSet::MultiBlock(result) = result.as_ref() else {
            panic!("expected both spatial blocks")
        };
        assert_eq!(result.blocks.len(), 2);
        for (part, (name, data)) in result.blocks.iter().enumerate() {
            assert_eq!(name, &format!("mesh/part_{part}"));
            let expected = [4.0, 12.0][part];
            assert_eq!(
                data.point_data()
                    .unwrap()
                    .get("p_average")
                    .unwrap()
                    .get_scalar(0),
                expected
            );
            assert_eq!(
                data.cell_data()
                    .unwrap()
                    .get("c_average")
                    .unwrap()
                    .get_scalar(0),
                expected * 2.0
            );
        }
    }
    let frames = paraviz::io::read_pvd_series(&pvd).unwrap();
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].1.num_points(), 16);
    assert_eq!(read_dataset(&pvd).unwrap().num_points(), 32);
}

#[test]
fn integrates_flat_images_and_weights_polyline_segments() {
    let mut image = ImageData::new([2, 2, 1], [0.0; 3], [1.0; 3]);
    image
        .point_data
        .set_scalars(DataArray::scalars_f32("one", vec![1.0; 4]));
    let filter = IntegrateVariablesFilter::default();
    let area = filter.apply(&DataSet::ImageData(image)).unwrap();
    assert_eq!(
        area.cell_data().unwrap().get("Area").unwrap().get_scalar(0),
        1.0
    );
    assert_eq!(
        area.point_data().unwrap().get("one").unwrap().get_scalar(0),
        1.0
    );

    let mut line = PolyData {
        points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        lines: vec![vec![0, 1, 2]],
        ..Default::default()
    };
    line.point_data
        .set_scalars(DataArray::scalars_f32("x", vec![0.0, 1.0, 3.0]));
    let integral = filter.apply(&DataSet::PolyData(line)).unwrap();
    assert_eq!(
        integral
            .point_data()
            .unwrap()
            .get("x")
            .unwrap()
            .get_scalar(0),
        4.5
    );
}

#[test]
fn gif_failure_restores_time_and_keeps_existing_destination() {
    let dir = tempfile::tempdir().unwrap();
    let dataset = WaveletSource::with_extent(2).execute(0.0).unwrap();
    write_dataset(dir.path().join("available.vti"), &dataset).unwrap();
    let pvd = dir.path().join("sequence.pvd");
    fs::write(
        &pvd,
        r#"<VTKFile type="Collection"><Collection>
        <DataSet timestep="0" file="available.vti"/>
        <DataSet timestep="1" file="missing.vti"/>
        </Collection></VTKFile>"#,
    )
    .unwrap();

    let mut session = ParaViz::new();
    let source = session.open(pvd).unwrap();
    session.show(source);
    session.set_time(0.125);
    let gif = dir.path().join("animation.gif");
    fs::write(&gif, b"existing").unwrap();
    assert!(session.render_timeseries_gif(&gif, 32, 32, 25).is_err());
    assert_eq!(session.time, 0.125);
    assert_eq!(fs::read(gif).unwrap(), b"existing");
}
