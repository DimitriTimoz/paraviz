//! Comprehensive ParaViz benchmark suite across sources, I/O, filters, core, and rendering.

use paraviz::core::AttributeAssociation;
use paraviz::prelude::*;
use std::hint::black_box;
use std::time::Instant;

fn bench<T>(name: &str, warmup: usize, repeats: usize, mut f: impl FnMut() -> T) -> T {
    let mut last = None;
    for _ in 0..warmup {
        last = Some(black_box(f()));
    }
    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        let out = f();
        let dt = t0.elapsed();
        black_box(&out);
        last = Some(out);
        samples.push(dt);
    }
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let min = samples[0];
    let max = samples[samples.len() - 1];
    println!(
        "{:<42} {:>8.3} ms  (min {:>7.3}, max {:>7.3})",
        name,
        median.as_secs_f64() * 1e3,
        min.as_secs_f64() * 1e3,
        max.as_secs_f64() * 1e3
    );
    last.unwrap()
}

fn make_sphere_image(n: usize) -> DataSet {
    let spacing = 2.0 / (n - 1) as f64;
    let mut img = ImageData::new([n, n, n], [-1.0, -1.0, -1.0], [spacing, spacing, spacing]);
    let mut values = vec![0.0f32; n * n * n];
    let coords: Vec<f32> = (0..n).map(|i| (-1.0 + i as f64 * spacing) as f32).collect();
    for k in 0..n {
        let z2 = coords[k] * coords[k];
        for j in 0..n {
            let yz2 = coords[j] * coords[j] + z2;
            let base = (k * n + j) * n;
            for i in 0..n {
                values[base + i] = coords[i] * coords[i] + yz2;
            }
        }
    }
    img.point_data.set_scalars(DataArray::scalars_f32("scalar", values));
    DataSet::ImageData(img)
}

fn make_waves_image(n: usize) -> DataSet {
    let spacing = 2.0 / (n - 1) as f64;
    let mut img = ImageData::new([n, n, n], [-1.0, -1.0, -1.0], [spacing, spacing, spacing]);
    let mut values = vec![0.0f32; n * n * n];
    let coords: Vec<f64> = (0..n).map(|i| -1.0 + i as f64 * spacing).collect();
    for k in 0..n {
        let sz = 0.18 * (16.0 * coords[k]).sin();
        for j in 0..n {
            let cy = (14.0 * coords[j]).cos();
            let base = (k * n + j) * n;
            for i in 0..n {
                let x = coords[i];
                let y = coords[j];
                let wave = 0.50 + 0.22 * (12.0 * x).sin() * cy;
                let mod_xy = (9.0 * x + 8.0 * y).cos();
                values[base + i] = (wave + sz * mod_xy) as f32;
            }
        }
    }
    img.point_data.set_scalars(DataArray::scalars_f32("scalar", values));
    DataSet::ImageData(img)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== ParaViz Comprehensive Benchmark Suite ===");

    // 1. Sources
    let _ = bench("source/wavelet-128", 1, 5, || {
        WaveletSource {
            whole_extent: [-63, 64, -63, 64, -63, 64],
            ..Default::default()
        }
        .execute(0.0)
        .unwrap()
    });
    let vec_ds = bench("source/vector-field-64", 1, 5, || {
        VectorFieldSource {
            dimensions: [64, 64, 64],
            ..Default::default()
        }
        .execute(0.0)
        .unwrap()
    });
    let _ = bench("source/sphere-256x256", 1, 5, || {
        SphereSource {
            theta_resolution: 256,
            phi_resolution: 256,
            ..Default::default()
        }
        .execute(0.0)
        .unwrap()
    });

    // 2. Contours & Normals
    let sphere_193 = make_sphere_image(193);
    let waves_97 = make_waves_image(97);
    let waves_193 = make_waves_image(193);

    let _ = bench("filter/contour-sphere-193", 1, 7, || {
        ContourFilter::new("scalar", vec![0.5])
            .apply(&sphere_193)
            .unwrap()
    });
    let waves_97_iso = bench("filter/contour-waves-97", 1, 7, || {
        ContourFilter::new("scalar", vec![0.52])
            .apply(&waves_97)
            .unwrap()
    });
    let waves_193_iso = bench("filter/contour-waves-193", 1, 5, || {
        ContourFilter::new("scalar", vec![0.52])
            .apply(&waves_193)
            .unwrap()
    });

    let mut waves_193_pd = waves_193_iso.as_poly_data().unwrap().clone();
    bench("core/compute-normals-waves-193", 1, 5, || {
        waves_193_pd.compute_normals();
    });

    // 3. Slice, Clip, Threshold, Resample, Calculator, ExtractSurface, Streamlines, Decimate, Smooth
    bench("filter/slice-axis-193", 1, 7, || {
        SliceFilter::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
            .apply(&sphere_193)
            .unwrap()
    });
    bench("filter/slice-oblique-193", 1, 5, || {
        SliceFilter::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
            .apply(&sphere_193)
            .unwrap()
    });
    bench("filter/slice-poly-waves-193", 1, 5, || {
        SliceFilter::new([0.0, 0.0, 0.0], [0.3, 0.7, 0.5])
            .apply(&waves_193_iso)
            .unwrap()
    });

    let sphere_64 = make_sphere_image(64);
    let ug_64 = bench("filter/threshold-image-64", 1, 5, || {
        ThresholdFilter::new("scalar", 0.0, 0.5)
            .apply(&sphere_64)
            .unwrap()
    });
    bench("filter/clip-plane-image-64", 1, 5, || {
        ClipFilter::new(ImplicitFunction::Plane {
            origin: [0.0, 0.0, 0.0],
            normal: [1.0, 0.5, 0.2],
        })
        .apply(&sphere_64)
        .unwrap()
    });
    bench("filter/clip-plane-poly-waves-97", 1, 5, || {
        ClipFilter::new(ImplicitFunction::Plane {
            origin: [0.0, 0.0, 0.0],
            normal: [1.0, 0.5, 0.2],
        })
        .apply(&waves_97_iso)
        .unwrap()
    });
    bench("filter/extract-surface-ug-64", 1, 5, || {
        ExtractSurface::default().apply(&ug_64).unwrap()
    });

    bench("filter/resample-193-to-193", 1, 7, || {
        ResampleToImageFilter::new([193; 3])
            .apply(&sphere_193)
            .unwrap()
    });
    bench("filter/resample-193-to-241", 1, 5, || {
        ResampleToImageFilter::new([241; 3])
            .apply(&sphere_193)
            .unwrap()
    });
    bench("filter/calculator-193", 1, 5, || {
        CalculatorFilter::new(
            "coordsX*coordsX + coordsY*coordsY + sin(scalar)",
            "Calc",
            AttributeAssociation::Point,
        )
        .apply(&sphere_193)
        .unwrap()
    });

    bench("filter/stream-tracer-64-200seeds", 1, 5, || {
        let mut st = StreamTracerFilter::new(
            "Velocity",
            SeedSource::Sphere {
                center: [0.0, 0.0, 0.0],
                radius: 1.0,
                count: 200,
            },
        );
        st.max_steps = 500;
        st.apply(&vec_ds).unwrap()
    });

    bench("filter/decimate-waves-97", 1, 3, || {
        DecimateFilter::new(0.5).apply(&waves_97_iso).unwrap()
    });
    bench("filter/smooth-waves-97-10iter", 1, 3, || {
        SmoothFilter::new(SmoothingMethod::Laplacian, 10)
            .apply(&waves_97_iso)
            .unwrap()
    });

    // 4. IO roundtrip
    let tmp = tempfile::tempdir()?;
    let vti_path = tmp.path().join("sphere193.vti");
    let vtp_path = tmp.path().join("waves97.vtp");
    let vtu_path = tmp.path().join("ug64.vtu");
    let stl_path = tmp.path().join("waves97.stl");
    let vtk_path = tmp.path().join("waves97.vtk");

    bench("io/write-vti-193", 1, 3, || {
        paraviz::io::write_dataset(&vti_path, &sphere_193).unwrap();
    });
    bench("io/read-vti-193", 1, 5, || {
        paraviz::io::read_dataset(&vti_path).unwrap()
    });
    bench("io/write-vtp-waves-97", 1, 3, || {
        paraviz::io::write_dataset(&vtp_path, &waves_97_iso).unwrap();
    });
    bench("io/read-vtp-waves-97", 1, 5, || {
        paraviz::io::read_dataset(&vtp_path).unwrap()
    });
    bench("io/write-vtu-ug-64", 1, 3, || {
        paraviz::io::write_dataset(&vtu_path, &ug_64).unwrap();
    });
    bench("io/read-vtu-ug-64", 1, 5, || {
        paraviz::io::read_dataset(&vtu_path).unwrap()
    });
    bench("io/write-stl-waves-97", 1, 3, || {
        paraviz::io::write_dataset(&stl_path, &waves_97_iso).unwrap();
    });
    bench("io/read-stl-waves-97", 1, 5, || {
        paraviz::io::read_dataset(&stl_path).unwrap()
    });
    bench("io/write-vtk-legacy-waves-97", 1, 3, || {
        paraviz::io::write_dataset(&vtk_path, &waves_97_iso).unwrap();
    });
    bench("io/read-vtk-legacy-waves-97", 1, 5, || {
        paraviz::io::read_dataset(&vtk_path).unwrap()
    });

    // 5. Render
    let mut renderer = WebGpuRenderer::new_headless()?;
    let mut scene = RenderScene::new();
    let mut actor = SceneActor::new(1, "Waves193", std::sync::Arc::new(waves_193_iso));
    actor.style.representation = Representation::Surface;
    actor.style.colormap = ColorMap::from_preset(ColorMapPreset::Viridis);
    actor.style.color_by = ColorBy::PointScalar {
        array: "scalar".into(),
        component: None,
    };
    scene.add_actor(actor);
    scene.settings.msaa_samples = 4;
    scene.settings.edl_enabled = true;
    scene.camera.apply_preset(CameraPreset::Isometric, &scene.bounds());

    let _ = renderer.render_to_rgba(&scene, 1280, 720)?;
    bench("render/cached-waves-193-1280x720", 1, 5, || {
        renderer.render_to_rgba(&scene, 1280, 720).unwrap()
    });
    let png_path = tmp.path().join("out.png");
    bench("render/export-png-waves-193-720p", 1, 5, || {
        renderer.render_to_png(&scene, 1280, 720, &png_path).unwrap()
    });

    Ok(())
}
