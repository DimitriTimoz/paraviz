//! Samples dataset fields at regular-grid points or on another dataset's geometry.

use crate::util::{GridPoints, SpatialSampler};
use glam::Vec3;
use paraviz_core::{
    ArrayData, DataArray, DataSet, FieldData, Filter, ImageData, MultiInputFilter, PipelineError,
};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

const TILE_POINTS: usize = 8192;
const MAX_OUTPUT_BYTES: usize = 1024 * 1024 * 1024;

/// Resamples a volumetric dataset onto a uniform image grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResampleToImageFilter {
    pub dimensions: [usize; 3],
    /// Optional explicit bounds [xmin, xmax, ymin, ymax, zmin, zmax].
    pub custom_bounds: Option<[f64; 6]>,
}

impl Default for ResampleToImageFilter {
    fn default() -> Self {
        Self::new([64; 3])
    }
}

impl ResampleToImageFilter {
    pub fn new(dimensions: [usize; 3]) -> Self {
        Self {
            dimensions: dimensions.map(|size| size.max(1)),
            custom_bounds: None,
        }
    }

    fn resample(
        &self,
        input: &DataSet,
        cancel: Option<&AtomicBool>,
    ) -> Result<DataSet, PipelineError> {
        let bounds = input.bounds();
        let [xmin, xmax, ymin, ymax, zmin, zmax] = self.custom_bounds.unwrap_or([
            bounds.min.x as f64,
            bounds.max.x as f64,
            bounds.min.y as f64,
            bounds.max.y as f64,
            bounds.min.z as f64,
            bounds.max.z as f64,
        ]);
        let min = [xmin, ymin, zmin];
        let max = [xmax, ymax, zmax];
        if (0..3)
            .any(|axis| !min[axis].is_finite() || !max[axis].is_finite() || min[axis] > max[axis])
        {
            return Err(PipelineError::ExecutionFailed(
                "Invalid resampling bounds".into(),
            ));
        }
        let dimensions = std::array::from_fn(|axis| {
            if min[axis] == max[axis] {
                1
            } else {
                self.dimensions[axis].max(1)
            }
        });
        let origin = std::array::from_fn(|axis| {
            if dimensions[axis] == 1 {
                min[axis] * 0.5 + max[axis] * 0.5
            } else {
                min[axis]
            }
        });
        let spacing = std::array::from_fn(|axis| {
            if dimensions[axis] == 1 {
                1.0
            } else {
                (max[axis] - min[axis]) / (dimensions[axis] - 1) as f64
            }
        });
        let count = dimensions
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(output_too_large)?;
        let mut output = ImageData::new(dimensions, origin, spacing);
        let source = SpatialSampler::new(input)?;
        let geometry = GridPoints::Image(&output);
        let sampled = sample_fields(&source, count, |index| geometry.at_linear(index), cancel)?;
        install_fields(&source, sampled, &mut output.point_data);
        Ok(DataSet::ImageData(output))
    }
}

impl Filter for ResampleToImageFilter {
    fn name(&self) -> &str {
        "ResampleToImageFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        self.resample(input, None)
    }

    fn apply_cancellable(
        &self,
        input: &DataSet,
        cancel: &AtomicBool,
    ) -> Result<DataSet, PipelineError> {
        self.resample(input, Some(cancel))
    }
}

/// Samples the first input at the points of the second input.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResampleWithDatasetFilter;

impl MultiInputFilter for ResampleWithDatasetFilter {
    fn name(&self) -> &str {
        "ResampleWithDatasetFilter"
    }

    fn apply_multi(&self, inputs: &[&DataSet]) -> Result<DataSet, PipelineError> {
        let [source, destination, ..] = inputs else {
            return Err(PipelineError::ExecutionFailed(
                "ResampleWithDatasetFilter requires 2 inputs: [source_data, destination_mesh]"
                    .into(),
            ));
        };
        let sampler = SpatialSampler::new(source)?;
        let points = GridPoints::from_dataset(destination)?;
        let sampled = sample_fields(
            &sampler,
            points.len(),
            |index| points.at_linear(index),
            None,
        )?;
        let mut output = (*destination).clone();
        install_fields(&sampler, sampled, output.point_data_mut().unwrap());
        Ok(output)
    }
}

fn output_too_large() -> PipelineError {
    PipelineError::ExecutionFailed("Resampled fields exceed the 1 GiB output budget".into())
}

fn zeroed<T: Copy>(count: usize, zero: T) -> Result<Vec<T>, PipelineError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(count)
        .map_err(|_| output_too_large())?;
    buffer.resize(count, zero);
    Ok(buffer)
}

struct Samples {
    mask: Vec<u8>,
    fields: Vec<Vec<f32>>,
}

fn sample_fields(
    source: &SpatialSampler<'_>,
    count: usize,
    point: impl Fn(usize) -> [f32; 3] + Sync,
    cancel: Option<&AtomicBool>,
) -> Result<Samples, PipelineError> {
    let arrays = source.field_data().arrays();
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(PipelineError::Cancelled);
    }
    if arrays.iter().any(|array| array.num_components == 0) {
        return Err(PipelineError::ExecutionFailed(
            "Invalid resampling field component count".into(),
        ));
    }
    let point_bytes = arrays
        .iter()
        .try_fold(1usize, |total, array| {
            total.checked_add(
                array
                    .num_components
                    .checked_mul(std::mem::size_of::<f32>())?,
            )
        })
        .ok_or_else(output_too_large)?;
    if count
        .checked_mul(point_bytes)
        .is_none_or(|bytes| bytes > MAX_OUTPUT_BYTES)
    {
        return Err(output_too_large());
    }
    let mut mask = zeroed(count, 0u8)?;
    let mut output = arrays
        .iter()
        .map(|array| zeroed(count * array.num_components, 0.0f32))
        .collect::<Result<Vec<_>, _>>()?;

    rayon::scope(|scope| {
        let mut fields = output
            .iter_mut()
            .zip(arrays)
            .map(|(values, array)| (array, values.chunks_mut(TILE_POINTS * array.num_components)))
            .collect::<Vec<_>>();
        let point = &point;
        for (tile, mask) in mask.chunks_mut(TILE_POINTS).enumerate() {
            let mut chunks = fields
                .iter_mut()
                .map(|(array, values)| (*array, values.next().unwrap()))
                .collect::<Vec<_>>();
            scope.spawn(move |_| {
                if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                    return;
                }
                for (offset, marker) in mask.iter_mut().enumerate() {
                    let Some(weights) =
                        source.sample_weights(Vec3::from_array(point(tile * TILE_POINTS + offset)))
                    else {
                        continue;
                    };
                    *marker = 1;
                    for (array, values) in &mut chunks {
                        let components = array.num_components;
                        let start = offset * components;
                        for (component, value) in
                            values[start..start + components].iter_mut().enumerate()
                        {
                            *value = weights.component(array, component) as f32;
                        }
                    }
                }
            });
        }
    });
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(PipelineError::Cancelled);
    }
    Ok(Samples {
        mask,
        fields: output,
    })
}

fn install_fields(source: &SpatialSampler<'_>, samples: Samples, output: &mut FieldData) {
    let input = source.field_data();
    for (array, data) in input.arrays().iter().zip(samples.fields) {
        output.add_array(DataArray::new(
            array.name.clone(),
            array.num_components,
            ArrayData::F32(data),
        ));
    }
    if input.active_scalars.is_some() {
        output.active_scalars.clone_from(&input.active_scalars);
    }
    if input.active_vectors.is_some() {
        output.active_vectors.clone_from(&input.active_vectors);
    }
    output.add_array(DataArray::new(
        "vtkValidPointMask",
        1,
        ArrayData::U8(samples.mask),
    ));
}
