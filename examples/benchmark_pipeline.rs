use paraviz::core::{MultiInputFilter, PipelineError, PipelineGraph};
use paraviz::prelude::*;
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().skip(1).any(|arg| arg == "--scaling") {
        return scaling();
    }

    // 128^3 = 2,097,152 voxels (~127^3 = 2,048,383 hexahedral cells)
    let wavelet = WaveletSource {
        whole_extent: [-63, 64, -63, 64, -63, 64],
        ..Default::default()
    };

    let t0 = Instant::now();
    let ds = wavelet.execute(0.0)?;
    let t_src = t0.elapsed();
    let img = ds.as_image_data().unwrap();
    println!(
        "1. WaveletSource 128^3 ({} pts, {} cells): {:.2} ms",
        img.num_points(),
        img.num_cells(),
        t_src.as_secs_f64() * 1000.0
    );

    let t1 = Instant::now();
    let cpu_iso = ContourFilter::new("RTData", vec![140.0]).apply(&ds)?;
    let t_cpu_mc = t1.elapsed();
    println!(
        "2. CPU Parallel Rayon Marching Cubes: {} pts, {} tris in {:.2} ms",
        cpu_iso.num_points(),
        cpu_iso.num_cells(),
        t_cpu_mc.as_secs_f64() * 1000.0
    );

    let mut renderer = WebGpuRenderer::new_headless()?;
    let gpu_mc = GpuContourEngine::from_device(
        std::sync::Arc::new(renderer.device().clone()),
        std::sync::Arc::new(renderer.queue().clone()),
    );
    let t2 = Instant::now();
    let gpu_iso = gpu_mc.contour_imagedata(img, "RTData", 140.0)?;
    let t_gpu_mc = t2.elapsed();
    println!(
        "3. WebGPU Compute Marching Cubes: {} pts, {} tris in {:.2} ms",
        gpu_iso.num_points(),
        gpu_iso.num_cells(),
        t_gpu_mc.as_secs_f64() * 1000.0
    );

    let mut scene = RenderScene::new();
    let mut actor = SceneActor::new(1, "GPU Iso", std::sync::Arc::new(DataSet::PolyData(gpu_iso)));
    actor.style.representation = Representation::SurfaceWithEdges;
    actor.style.colormap = ColorMap::from_preset(ColorMapPreset::Viridis);
    actor.style.color_by = ColorBy::PointScalar {
        array: "RTData".into(),
        component: None,
    };
    scene.add_actor(actor);
    scene.settings.msaa_samples = 4;
    scene.settings.edl_enabled = true;
    scene.camera.apply_preset(CameraPreset::Isometric, &scene.bounds());

    // Warmup GPU upload + pipeline compilation
    let _ = renderer.render_to_rgba(&scene, 1280, 720)?;

    let t3 = Instant::now();
    let _ = renderer.render_to_rgba(&scene, 1280, 720)?;
    let t_render = t3.elapsed();
    println!(
        "4. WebGPU Cached Render (1280x720, 4x MSAA + EDL + SurfaceWithEdges): {:.2} ms",
        t_render.as_secs_f64() * 1000.0
    );

    Ok(())
}

fn scaling() -> Result<(), Box<dyn std::error::Error>> {
    let source = WaveletSource::default().execute(0.0)?;
    let _ = ResampleToImageFilter::new([32; 3]).apply(&source)?;
    for size in [64, 128, 192] {
        let filter = ResampleToImageFilter::new([size; 3]);
        let ms = median_ms(|| filter.apply(black_box(&source)))?;
        println!("Resample {size}³: {ms:.3} ms");
    }

    for count in [25_000, 50_000, 100_000, 200_000] {
        let points = (0..count)
            .flat_map(|i| {
                [
                    [i as f32, 0.0, 0.0],
                    [i as f32, 1.0, 0.0],
                    [i as f32, 0.0, 1.0],
                ]
            })
            .collect();
        let triangles = (0..count).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let mut mesh = PolyData::from_triangles(points, triangles);
        let ms = median_ms(|| {
            mesh.compute_normals();
            Ok(())
        })?;
        println!("Normals {count} triangles: {ms:.3} ms");
    }

    struct Merge;
    impl MultiInputFilter for Merge {
        fn name(&self) -> &str {
            "Benchmark merge"
        }
        fn apply_multi(&self, inputs: &[&DataSet]) -> Result<DataSet, PipelineError> {
            Ok(inputs[0].clone())
        }
    }

    for levels in [5, 10, 15, 20] {
        let mut graph = PipelineGraph::new();
        let mut root = graph.add_source("Line", Box::new(LineSource::default()));
        for _ in 0..levels {
            let a = graph.add_filter("Left", root, Box::new(TransformFilter::default()))?;
            let b = graph.add_filter("Right", root, Box::new(TransformFilter::default()))?;
            root = graph.add_multi_filter("Merge", vec![a, b], Box::new(Merge))?;
        }
        let _ = graph.update(root, 0.0)?;
        let ms = median_ms(|| {
            for _ in 0..1000 {
                black_box(graph.update(root, 0.0)?);
            }
            Ok(())
        })? / 1000.0;
        println!(
            "Warm graph {:2} nodes: {:.3} µs",
            1 + 3 * levels,
            ms * 1000.0
        );
    }
    Ok(())
}

fn median_ms<T>(mut run: impl FnMut() -> Result<T, PipelineError>) -> Result<f64, PipelineError> {
    let mut samples = [0.0; 5];
    for sample in &mut samples {
        let start = Instant::now();
        let result = run()?;
        *sample = start.elapsed().as_secs_f64() * 1000.0;
        black_box(result);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[2])
}
