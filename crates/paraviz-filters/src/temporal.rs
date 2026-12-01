//! Temporal statistics and interpolation filters (`TemporalStatisticsFilter`, `interpolate_datasets`).
//!
//! Operates on multi-timestep [`paraviz_core::MultiBlockDataSet`] collections (such as those loaded from `.pvd`
//! time series) or slices of datasets.

use paraviz_core::{ArrayData, DataArray, DataSet, Filter, MultiBlockDataSet, PipelineError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Generates synthetic time steps (`[start_time .. end_time]`) over a static dataset,
/// producing a [`MultiBlockDataSet`] with `num_steps` blocks (`step_0`, `step_1`, ...).
///
/// Mirrors ParaView's requested `AddTimeSteps` filter (GitLab issue `#20241`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddTimeStepsFilter {
    pub num_steps: usize,
    pub start_time: f64,
    pub end_time: f64,
}

impl Default for AddTimeStepsFilter {
    fn default() -> Self {
        Self {
            num_steps: 10,
            start_time: 0.0,
            end_time: 1.0,
        }
    }
}

impl AddTimeStepsFilter {
    pub fn new(num_steps: usize, start_time: f64, end_time: f64) -> Self {
        Self {
            num_steps: num_steps.max(1),
            start_time,
            end_time,
        }
    }

    /// Returns the generated time step values.
    pub fn time_values(&self) -> Vec<f64> {
        let n = self.num_steps.max(1);
        if n == 1 {
            return vec![self.start_time];
        }
        (0..n)
            .map(|i| {
                let u = i as f64 / (n - 1) as f64;
                self.start_time + u * (self.end_time - self.start_time)
            })
            .collect()
    }
}

impl Filter for AddTimeStepsFilter {
    fn name(&self) -> &str {
        "AddTimeStepsFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        let times = self.time_values();
        let mut mb = MultiBlockDataSet::new();
        for (idx, t) in times.into_iter().enumerate() {
            let mut step_ds = input.clone();
            if let Some(fd) = step_ds.field_data_mut() {
                fd.add_array(DataArray::new(
                    "TimeValue",
                    1,
                    ArrayData::F64(vec![t]),
                ));
            }
            mb.add_block(format!("step_{idx}"), step_ds);
        }
        Ok(DataSet::MultiBlock(mb))
    }
}

/// Computes point-wise `min`, `max`, `average`, and `stddev` across all timesteps of a
/// [`paraviz_core::MultiBlockDataSet`] time series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalStatisticsFilter {
    pub compute_average: bool,
    pub compute_minimum: bool,
    pub compute_maximum: bool,
    pub compute_stddev: bool,
}

impl Default for TemporalStatisticsFilter {
    fn default() -> Self {
        Self {
            compute_average: true,
            compute_minimum: true,
            compute_maximum: true,
            compute_stddev: true,
        }
    }
}

impl Filter for TemporalStatisticsFilter {
    fn name(&self) -> &str {
        "TemporalStatisticsFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        let DataSet::MultiBlock(mb) = input else {
            return Ok(input.clone());
        };
        if mb.blocks.is_empty() {
            return Err(PipelineError::ExecutionFailed(
                "TemporalStatisticsFilter received an empty MultiBlockDataSet".into(),
            ));
        }
        let steps: Vec<&DataSet> = mb.blocks.iter().map(|(_, d)| d).collect();
        self.compute_over_steps(&steps)
    }

    fn uses_time_series(&self) -> bool {
        true
    }

    fn apply_time_series(
        &self,
        frames: &mut dyn Iterator<Item = Result<Arc<DataSet>, PipelineError>>,
    ) -> Result<DataSet, PipelineError> {
        let first = frames.next().transpose()?.ok_or_else(no_frames)?;
        let mut stats = DatasetStatistics::default();
        for frame in std::iter::once(Ok(Arc::clone(&first))).chain(frames) {
            stats.add(&first, frame?.as_ref())?;
        }
        let mut result = (*first).clone();
        stats.write(self, &mut result);
        Ok(result)
    }
}

impl TemporalStatisticsFilter {
    /// Computes temporal statistics over an explicit slice of same-topology datasets.
    pub fn compute_over_steps(&self, steps: &[&DataSet]) -> Result<DataSet, PipelineError> {
        let first = steps.first().ok_or_else(no_frames)?;
        let mut stats = DatasetStatistics::default();
        for step in steps {
            stats.add(first, step)?;
        }
        let mut result = (*first).clone();
        stats.write(self, &mut result);
        Ok(result)
    }
}

fn no_frames() -> PipelineError {
    PipelineError::ExecutionFailed("No time steps provided".into())
}

fn incompatible_frames() -> PipelineError {
    PipelineError::ExecutionFailed(
        "Temporal statistics require matching topology and block identities".into(),
    )
}

#[derive(Default)]
struct DatasetStatistics {
    points: FieldStatistics,
    cells: FieldStatistics,
    blocks: Vec<Self>,
}

impl DatasetStatistics {
    fn add(&mut self, reference: &DataSet, frame: &DataSet) -> Result<(), PipelineError> {
        let same_topology = match (reference, frame) {
            (DataSet::ImageData(a), DataSet::ImageData(b)) => {
                a.dimensions == b.dimensions && a.origin == b.origin && a.spacing == b.spacing
            }
            (DataSet::RectilinearGrid(a), DataSet::RectilinearGrid(b)) => {
                a.x_coords == b.x_coords && a.y_coords == b.y_coords && a.z_coords == b.z_coords
            }
            (DataSet::StructuredGrid(a), DataSet::StructuredGrid(b)) => {
                a.dimensions == b.dimensions && a.points.len() == b.points.len()
            }
            (DataSet::PolyData(a), DataSet::PolyData(b)) => {
                a.points.len() == b.points.len()
                    && a.verts == b.verts
                    && a.lines == b.lines
                    && a.polys == b.polys
                    && a.strips == b.strips
            }
            (DataSet::UnstructuredGrid(a), DataSet::UnstructuredGrid(b)) => {
                a.points.len() == b.points.len()
                    && a.offsets == b.offsets
                    && a.connectivity == b.connectivity
                    && a.cell_types == b.cell_types
            }
            (DataSet::MultiBlock(a), DataSet::MultiBlock(b)) => {
                if a.blocks.len() != b.blocks.len() {
                    return Err(incompatible_frames());
                }
                self.blocks.resize_with(a.blocks.len(), Self::default);
                if a.blocks
                    .iter()
                    .zip(&b.blocks)
                    .all(|((a, _), (b, _))| a == b)
                {
                    for ((stats, (_, reference)), (_, frame)) in
                        self.blocks.iter_mut().zip(&a.blocks).zip(&b.blocks)
                    {
                        stats.add(reference, frame)?;
                    }
                } else {
                    let by_name: BTreeMap<_, _> =
                        b.blocks.iter().map(|(name, block)| (name, block)).collect();
                    if by_name.len() != b.blocks.len() {
                        return Err(incompatible_frames());
                    }
                    let mut seen = std::collections::HashSet::new();
                    for (stats, (name, reference)) in self.blocks.iter_mut().zip(&a.blocks) {
                        if !seen.insert(name) {
                            return Err(incompatible_frames());
                        }
                        stats.add(
                            reference,
                            by_name.get(name).ok_or_else(incompatible_frames)?,
                        )?;
                    }
                }
                return Ok(());
            }
            _ => false,
        };
        if !same_topology {
            return Err(incompatible_frames());
        }
        if let Some(fields) = frame.point_data() {
            self.points.add(fields, frame.num_points())?;
        }
        if let Some(fields) = frame.cell_data() {
            self.cells.add(fields, frame.num_cells())?;
        }
        Ok(())
    }

    fn write(self, filter: &TemporalStatisticsFilter, output: &mut DataSet) {
        if let DataSet::MultiBlock(blocks) = output {
            for (stats, (_, block)) in self.blocks.into_iter().zip(&mut blocks.blocks) {
                stats.write(filter, block);
            }
        } else {
            if let Some(fields) = output.point_data_mut() {
                self.points.write(filter, fields);
            }
            if let Some(fields) = output.cell_data_mut() {
                self.cells.write(filter, fields);
            }
        }
    }
}

#[derive(Default)]
struct FieldStatistics {
    arrays: BTreeMap<String, (usize, Vec<RunningStatistics>)>,
}

impl FieldStatistics {
    fn add(
        &mut self,
        fields: &paraviz_core::FieldData,
        tuples: usize,
    ) -> Result<(), PipelineError> {
        for array in fields.arrays() {
            if array.num_tuples() != tuples {
                return Err(PipelineError::ExecutionFailed(format!(
                    "Invalid tuple count for temporal array '{}'",
                    array.name
                )));
            }
            let (components, stats) = self.arrays.entry(array.name.clone()).or_insert_with(|| {
                (
                    array.num_components,
                    vec![RunningStatistics::default(); array.data.len()],
                )
            });
            if *components != array.num_components {
                return Err(PipelineError::ExecutionFailed(format!(
                    "Component count changed for temporal array '{}'",
                    array.name
                )));
            }
            for (i, stats) in stats.iter_mut().enumerate() {
                stats.add(array.data.get_f64(i));
            }
        }
        Ok(())
    }

    fn write(self, filter: &TemporalStatisticsFilter, fields: &mut paraviz_core::FieldData) {
        let outputs: [(bool, &str, StatisticValue); 4] = [
            (filter.compute_average, "average", |stat| stat.mean),
            (filter.compute_minimum, "minimum", |stat| stat.min),
            (filter.compute_maximum, "maximum", |stat| stat.max),
            (filter.compute_stddev, "stddev", |stat| {
                (stat.m2 / stat.count as f64).max(0.0).sqrt()
            }),
        ];
        for (name, (components, stats)) in self.arrays {
            for (enabled, suffix, value) in outputs {
                if enabled {
                    let values = stats
                        .iter()
                        .map(|stat| {
                            if stat.count == 0 {
                                f32::NAN
                            } else {
                                value(stat) as f32
                            }
                        })
                        .collect();
                    fields.add_array(DataArray::new(
                        format!("{name}_{suffix}"),
                        components,
                        ArrayData::F32(values),
                    ));
                }
            }
        }
    }
}

type StatisticValue = fn(&RunningStatistics) -> f64;

#[derive(Clone)]
struct RunningStatistics {
    count: usize,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl Default for RunningStatistics {
    fn default() -> Self {
        Self { count: 0, mean: 0.0, m2: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY }
    }
}

impl RunningStatistics {
    fn add(&mut self, value: f64) {
        if value.is_finite() {
            self.count += 1;
            let delta = value - self.mean;
            self.mean += delta / self.count as f64;
            self.m2 += delta * (value - self.mean);
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        }
    }
}

/// Linearly interpolates point coordinates and point/cell arrays between two same-topology
/// datasets `a` (at `t = 0.0`) and `b` (at `t = 1.0`).
pub fn interpolate_datasets(a: &DataSet, b: &DataSet, t: f64) -> Result<DataSet, PipelineError> {
    let t = t.clamp(0.0, 1.0);
    let tf = t as f32;
    let mut out = a.clone();

    match (&mut out, b) {
        (DataSet::PolyData(pa), DataSet::PolyData(pb)) if pa.points.len() == pb.points.len() => {
            for (p, q) in pa.points.iter_mut().zip(&pb.points) {
                p[0] += (q[0] - p[0]) * tf;
                p[1] += (q[1] - p[1]) * tf;
                p[2] += (q[2] - p[2]) * tf;
            }
        }
        (DataSet::UnstructuredGrid(ua), DataSet::UnstructuredGrid(ub))
            if ua.points.len() == ub.points.len() =>
        {
            for (p, q) in ua.points.iter_mut().zip(&ub.points) {
                p[0] += (q[0] - p[0]) * tf;
                p[1] += (q[1] - p[1]) * tf;
                p[2] += (q[2] - p[2]) * tf;
            }
        }
        _ => {}
    }

    if let (Some(out_pd), Some(b_pd)) = (out.point_data_mut(), b.point_data()) {
        for arr in out_pd.arrays_mut() {
            if let Some(other) = b_pd.get(&arr.name)
                && other.data.len() == arr.data.len() {
                    let vals: Vec<f32> = (0..arr.data.len())
                        .map(|i| {
                            let va = arr.data.get_f64(i);
                            let vb = other.data.get_f64(i);
                            (va + (vb - va) * t) as f32
                        })
                        .collect();
                    arr.data = ArrayData::F32(vals);
                }
        }
    }

    Ok(out)
}
