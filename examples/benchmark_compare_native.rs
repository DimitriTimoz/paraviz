//! Times ParaViz kernels on the VTI fixtures from benchmark_compare.py.

use paraviz::prelude::*;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [operation, path, parameter @ ..] = args.as_slice() else {
        return Err(
            "Usage: benchmark_compare_native read|contour|resample INPUT.vti [ISO|SIZE]".into(),
        );
    };
    let filter: Option<Box<dyn Filter>> = match (operation.as_str(), parameter) {
        ("read", []) => None,
        ("contour", [iso]) => Some(Box::new(ContourFilter::new("scalar", vec![iso.parse()?]))),
        ("resample", [size]) => Some(Box::new(ResampleToImageFilter::new([size.parse()?; 3]))),
        _ => {
            return Err(
                "Use read INPUT.vti, contour INPUT.vti ISO, or resample INPUT.vti SIZE".into(),
            );
        }
    };

    let input = paraviz::io::read_dataset(path)?;
    let measure = || {
        let start = Instant::now();
        let data = match &filter {
            Some(filter) => filter.apply(black_box(&input))?,
            None => paraviz::io::read_dataset(path)?,
        };
        let duration = start.elapsed();
        black_box(data);
        Ok::<Duration, Box<dyn std::error::Error>>(duration)
    };

    measure()?;
    let mut samples = (0..15).map(|_| measure()).collect::<Result<Vec<_>, _>>()?;
    samples.sort_unstable();
    let ms = |duration: Duration| duration.as_secs_f64() * 1e3;
    println!(
        "{:.3} ms median, {:.3} ms min, {:.3} ms max",
        ms(samples[samples.len() / 2]),
        ms(samples[0]),
        ms(samples[samples.len() - 1]),
    );
    Ok(())
}
