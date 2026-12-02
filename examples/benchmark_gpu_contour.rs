//! Measures contour computation after the volume and GPU pipelines are ready.

use paraviz::auto_contour::ContourWorkload;
use paraviz::prelude::*;
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn surface_area(poly: &PolyData) -> f64 {
    poly.polys
        .iter()
        .map(|tri| {
            let point = |index: u32| poly.points[index as usize].map(f64::from);
            let [a, b, c] = [point(tri[0]), point(tri[1]), point(tri[2])];
            let u: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
            let v: [f64; 3] = std::array::from_fn(|i| c[i] - a[i]);
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            cross.iter().map(|x| x * x).sum::<f64>().sqrt() * 0.5
        })
        .sum()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, name, iso, repetitions, mode] = args.as_slice() else {
        return Err(
            "usage: benchmark_gpu_contour INPUT FIELD ISO REPETITIONS gpu|cpu|auto|describe".into(),
        );
    };
    let iso: f64 = iso.parse()?;
    let reps: usize = repetitions.parse()?;
    let runs = reps
        .checked_add(2)
        .filter(|&runs| runs > 2)
        .ok_or("repetitions must be positive and leave room for warm-ups")?;
    if !matches!(mode.as_str(), "gpu" | "cpu" | "auto" | "describe") {
        return Err("mode must be gpu, cpu, auto, or describe".into());
    }
    let input = paraviz::io::read_dataset(path)?;
    let image = input.as_image_data().ok_or("expected vtk image data")?;
    let contour = ContourFilter::new(name, vec![iso]);
    let workload = ContourWorkload::from_input(image, &contour);
    if mode == "describe" {
        println!("{}", json!(workload));
        return Ok(());
    }
    let prepare_start = Instant::now();
    let gpu = if mode == "gpu" {
        Some(GpuContourEngine::new_headless()?)
    } else {
        None
    };
    let setup_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;
    let filter = if mode == "auto" {
        FilterConfig::ContourAuto(contour).build_filter()
    } else {
        FilterConfig::Contour(contour).build_filter()
    };
    let mut warmups_ms = Vec::new();
    let mut samples = Vec::new();
    for i in 0..runs {
        let start = Instant::now();
        let poly = if let Some(gpu) = &gpu {
            gpu.contour_imagedata(image, name, iso)?
        } else {
            match filter.apply(&input)? {
                DataSet::PolyData(poly) => poly,
                _ => return Err("expected polydata".into()),
            }
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        if i >= 2 {
            samples.push(elapsed);
        } else {
            warmups_ms.push(elapsed);
        }
        if i + 1 == runs {
            let bounds = (!poly.points.is_empty()).then(|| {
                let b = poly.bounds();
                [b.min.x, b.max.x, b.min.y, b.max.y, b.min.z, b.max.z]
            });
            let normal_l1 = poly.point_data.active_normals_array().map(|normals| {
                (0..normals.num_tuples())
                    .flat_map(|i| normals.get_vec3(i))
                    .map(|component| f64::from(component).abs())
                    .sum::<f64>()
            });
            let result = json!({
                "backend": mode,
                "workload": workload,
                "gpu_setup_ms": setup_ms,
                "warmups_ms": warmups_ms,
                "grid": image.dimensions,
                "triangles": poly.polys.len(),
                "vertices": poly.points.len(),
                "area": surface_area(&poly),
                "bounds": bounds,
                "normal_l1": normal_l1,
                "samples_ms": samples,
            });
            #[cfg(not(target_arch = "wasm32"))]
            let result = {
                let mut result = result;
                result["rayon_threads"] = json!(rayon::current_num_threads());
                result
            };
            println!("{result}");
        }
        black_box(poly);
    }
    Ok(())
}
