//! Locally calibrated backend selection for the adaptive Contour filter.

use crate::core::{ArrayData, ImageData};
#[cfg(not(target_arch = "wasm32"))]
use crate::core::{DataSet, Filter, PipelineError};
use crate::filters::ContourFilter;
use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

/// Cheap workload features shared by calibration and runtime selection.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct ContourWorkload {
    pub dimensions: [usize; 3],
    pub active_fraction: f64,
}

impl ContourWorkload {
    /// Samples cells that intersect the isovalue for the supported GPU input contract.
    pub fn from_input(image: &ImageData, filter: &ContourFilter) -> Option<Self> {
        let &[iso] = filter.iso_values.as_slice() else {
            return None;
        };
        let [nx, ny, nz] = image.dimensions;
        if !filter.compute_normals
            || !filter.merge_vertices
            || image.point_data.arrays().len() != 1
            || [nx, ny, nz].into_iter().any(|n| n < 2)
            || !(iso as f32).is_finite()
            || image.origin.iter().any(|&v| !(v as f32).is_finite())
            || image
                .spacing
                .iter()
                .any(|&v| !(v as f32).is_finite() || v <= 0.0)
        {
            return None;
        }
        let field = if filter.field_name.is_empty() {
            image.point_data.active_scalars_array()?
        } else {
            image.point_data.get(&filter.field_name)?
        };
        let ArrayData::F32(values) = &field.data else {
            return None;
        };
        let plane = nx.checked_mul(ny)?;
        if field.num_components != 1 || values.len() != plane.checked_mul(nz)? {
            return None;
        }

        let width = nx - 1;
        let height = ny - 1;
        let cells = width * height * (nz - 1);
        let samples = cells.min(4096);
        let bin = cells / samples;
        let offsets = [1, nx, nx + 1, plane, plane + 1, plane + nx, plane + nx + 1];
        let mut active = 0;
        for sample in 0..samples {
            // Jitter one sample per bin to avoid aliasing with periodic fields.
            let jitter = (sample as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 32;
            let index = sample * bin + jitter as usize % bin;
            let x = index % width;
            let y = index / width % height;
            let z = index / width / height;
            let point = x + nx * y + plane * z;
            let first = values[point];
            if !first.is_finite() {
                return None;
            }
            let mut crossing = false;
            for offset in offsets {
                let v = values[point + offset];
                if !v.is_finite() {
                    return None;
                }
                crossing |= (f64::from(first) < iso) != (f64::from(v) < iso);
            }
            active += usize::from(crossing);
        }
        Some(Self {
            dimensions: image.dimensions,
            active_fraction: active as f64 / samples as f64,
        })
    }
}

/// Calibrated strategy for a Contour workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ContourBackend {
    Cpu { threads: usize },
    Gpu,
}

#[derive(Deserialize)]
struct CpuTiming {
    threads: usize,
    median_ms: f64,
}

#[derive(Deserialize)]
struct Timing {
    workload: ContourWorkload,
    cpu: Vec<CpuTiming>,
    gpu_ms: Option<f64>,
}

/// Performance measurements collected by the local Contour matrix runner.
#[derive(Deserialize)]
pub struct ContourProfile {
    schema: u32,
    os: String,
    arch: String,
    logical_cpus: usize,
    cases: Vec<Timing>,
}

impl ContourProfile {
    /// Load a profile recorded on this host. Invalid or incompatible profiles
    /// return no calibration and the filter uses its normal CPU implementation.
    pub fn read(path: &std::path::Path) -> Option<Self> {
        use std::{fs::File, io::Read};
        let file = File::open(path).ok()?;
        let mut bytes = Vec::new();
        file.take(256 * 1024 + 1).read_to_end(&mut bytes).ok()?;
        if bytes.len() > 256 * 1024 {
            return None;
        }
        let profile: Self = serde_json::from_slice(&bytes).ok()?;
        let available = std::thread::available_parallelism().ok()?.get();
        (profile.schema == 1
            && profile.os == std::env::consts::OS
            && profile.arch == std::env::consts::ARCH
            && profile.logical_cpus == available)
            .then_some(profile)
    }

    /// Predicts the best measured strategy within the supplied CPU worker budget.
    pub fn choose(&self, workload: ContourWorkload, budget: usize) -> ContourBackend {
        let (threads, gpu_preferred) = self.plan(workload, budget);
        if gpu_preferred {
            ContourBackend::Gpu
        } else {
            ContourBackend::Cpu { threads }
        }
    }

    fn plan(&self, workload: ContourWorkload, budget: usize) -> (usize, bool) {
        let Some((_, timing)) = self
            .cases
            .iter()
            .filter_map(|timing| {
                let score = workload_distance(workload, timing.workload)?;
                Some((score, timing))
            })
            .min_by(|(a, _), (b, _)| a.total_cmp(b))
        else {
            return (budget, false);
        };
        let mut cpu = timing.cpu.iter().filter(|cpu| {
            (1..=budget).contains(&cpu.threads) && cpu.median_ms.is_finite() && cpu.median_ms > 0.0
        });
        let Some(best_cpu) = cpu
            .clone()
            .min_by(|a, b| a.median_ms.total_cmp(&b.median_ms))
        else {
            return (budget, false);
        };
        let cpu = cpu
            .find(|cpu| cpu.threads == budget)
            .filter(|default| !materially_faster(best_cpu.median_ms, default.median_ms))
            .unwrap_or(best_cpu);
        let gpu_preferred = timing.gpu_ms.is_some_and(|gpu| {
            gpu.is_finite() && gpu > 0.0 && materially_faster(gpu, best_cpu.median_ms)
        });
        (cpu.threads, gpu_preferred)
    }
}

fn materially_faster(candidate_ms: f64, current_ms: f64) -> bool {
    current_ms - candidate_ms > (current_ms * 0.05).max(0.1)
}

#[cfg(not(target_arch = "wasm32"))]
fn gpu_threshold(iso: f64) -> f64 {
    let rounded = iso as f32;
    // The shader compares Float32 samples with a strict less-than. Rounding
    // upward preserves which side of the original Float64 threshold they fall on.
    if f64::from(rounded) < iso {
        f64::from(rounded.next_up())
    } else {
        f64::from(rounded)
    }
}

fn workload_distance(a: ContourWorkload, b: ContourWorkload) -> Option<f64> {
    let mut distance = 0.0;
    for (a, b) in a.dimensions.into_iter().zip(b.dimensions) {
        let ratio = a.max(b) as f64 / a.min(b) as f64;
        if !ratio.is_finite() || ratio > 1.25 {
            return None;
        }
        distance += ratio.ln();
    }
    // One active sample is the smallest reliable nonzero density in this model.
    let a = a.active_fraction.max(1.0 / 4096.0);
    let b = b.active_fraction.max(1.0 / 4096.0);
    let ratio = a.max(b) / a.min(b);
    (ratio <= 2.0).then(|| distance + ratio.ln())
}

/// Path for a per-machine profile. The environment variable overrides the default.
pub fn local_profile_path() -> Option<std::path::PathBuf> {
    std::env::var_os("PARAVIZ_CONTOUR_PROFILE")
        .map(Into::into)
        .or_else(|| Some(std::env::home_dir()?.join(".config/paraviz/contour-profile.json")))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct AutoContourFilter {
    contour: ContourFilter,
}

#[cfg(not(target_arch = "wasm32"))]
impl AutoContourFilter {
    pub(crate) fn new(contour: ContourFilter) -> Self {
        Self { contour }
    }

    fn execute(
        &self,
        input: &DataSet,
        cancel: Option<&AtomicBool>,
    ) -> Result<DataSet, PipelineError> {
        static PROFILE: OnceLock<Option<ContourProfile>> = OnceLock::new();
        static GPU: OnceLock<Option<crate::render::GpuContourEngine>> = OnceLock::new();
        static GPU_WARMUP: OnceLock<()> = OnceLock::new();
        static CPU_POOL: std::sync::Mutex<Option<std::sync::Arc<rayon::ThreadPool>>> =
            std::sync::Mutex::new(None);

        let check_cancel = || {
            if cancel.is_some_and(|token| token.load(Ordering::Relaxed)) {
                Err(PipelineError::Cancelled)
            } else {
                Ok(())
            }
        };
        check_cancel()?;
        let cpu = || match cancel {
            Some(cancel) => self.contour.apply_cancellable(input, cancel),
            None => self.contour.apply(input),
        };
        let Some(profile) = PROFILE.get_or_init(|| ContourProfile::read(&local_profile_path()?))
        else {
            return cpu();
        };
        let Some(image) = input.as_image_data() else {
            return cpu();
        };
        let Some(workload) = ContourWorkload::from_input(image, &self.contour) else {
            return cpu();
        };
        let budget = rayon::current_num_threads();
        let (threads, gpu_preferred) = profile.plan(workload, budget);
        if gpu_preferred && let Some(Some(engine)) = GPU.get() {
            if let Ok(poly) = engine.contour_imagedata(
                image,
                &self.contour.field_name,
                gpu_threshold(self.contour.iso_values[0]),
            ) {
                check_cancel()?;
                return Ok(DataSet::PolyData(poly));
            }
            check_cancel()?;
        }
        let result = if threads == budget {
            cpu()
        } else {
            let pool = CPU_POOL.lock().ok().and_then(|mut slot| {
                if let Some(pool) = slot.as_ref()
                    && pool.current_num_threads() == threads
                {
                    return Some(pool.clone());
                }
                let pool = std::sync::Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .ok()?,
                );
                *slot = Some(pool.clone());
                Some(pool)
            });
            match pool {
                Some(pool) => pool.install(cpu),
                None => cpu(),
            }
        };
        if gpu_preferred && result.is_ok() {
            // A one-shot contour returns without paying synchronous GPU startup.
            // Repeated contours use the GPU once its pipeline is ready.
            GPU_WARMUP.get_or_init(|| {
                let _ = std::thread::Builder::new()
                    .name("paraviz-contour-gpu".into())
                    .spawn(|| {
                        GPU.get_or_init(|| crate::render::GpuContourEngine::new_headless().ok());
                    });
            });
        }
        result
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Filter for AutoContourFilter {
    fn name(&self) -> &str {
        "AutoContour"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        self.execute(input, None)
    }

    fn apply_cancellable(
        &self,
        input: &DataSet,
        cancel: &AtomicBool,
    ) -> Result<DataSet, PipelineError> {
        self.execute(input, Some(cancel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::DataArray;

    #[test]
    fn profile_chooses_within_budget_or_keeps_default_when_unmatched() {
        let profile: ContourProfile = serde_json::from_value(serde_json::json!({
            "schema": 1, "os": "test", "arch": "test", "logical_cpus": 8,
            "cases": [{
                "workload": { "dimensions": [100, 100, 100], "active_fraction": 0.1 },
                "cpu": [{ "threads": 2, "median_ms": 24.0 }, { "threads": 8, "median_ms": 15.0 }],
                "gpu_ms": 14.5
            }]
        }))
        .unwrap();
        let workload = ContourWorkload {
            dimensions: [100; 3],
            active_fraction: 0.1,
        };
        assert_eq!(profile.choose(workload, 4), ContourBackend::Gpu);
        assert_eq!(
            profile.choose(workload, 8),
            ContourBackend::Cpu { threads: 8 }
        );
        assert_eq!(
            profile.choose(workload, 1),
            ContourBackend::Cpu { threads: 1 }
        );
        let unfamiliar = ContourWorkload {
            dimensions: [100, 100, 500],
            ..workload
        };
        assert_eq!(
            profile.choose(unfamiliar, 4),
            ContourBackend::Cpu { threads: 4 }
        );
    }

    #[test]
    fn workload_requires_a_single_scalar_and_compatible_settings() {
        let mut image = ImageData::new([2; 3], [0.0; 3], [1.0; 3]);
        image.point_data.set_scalars(DataArray::scalars_f32(
            "s",
            vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        ));
        let mut filter = ContourFilter::new("s", vec![0.5]);
        assert_eq!(
            ContourWorkload::from_input(&image, &filter)
                .unwrap()
                .active_fraction,
            1.0
        );
        filter.iso_values.push(0.75);
        assert!(ContourWorkload::from_input(&image, &filter).is_none());
        filter.iso_values.pop();
        image
            .point_data
            .add_array(DataArray::scalars_f32("auxiliary", vec![1.0; 8]));
        assert!(ContourWorkload::from_input(&image, &filter).is_none());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_threshold_retains_samples_rounded_down_to_the_threshold() {
        let sample = 0.5_f32;
        let threshold = f64::from(sample) + 1e-10;
        assert_eq!(threshold as f32, sample);
        assert_eq!(gpu_threshold(threshold) as f32, sample.next_up());
        assert_eq!(gpu_threshold(f64::from(sample)) as f32, sample);
    }
}
