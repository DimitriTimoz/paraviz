//! Samples dataset fields at regular-grid points or on another dataset's geometry.

use crate::util::{GridPoints, SpatialSampler, sample_image_axis};
use glam::Vec3;
use paraviz_core::{
    ArrayData, DataArray, DataSet, FieldData, Filter, ImageData, MultiInputFilter, PipelineError,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};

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
        sampler: Option<SpatialSampler<'_>>,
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
        let source = match sampler {
            Some(s) => s,
            None => SpatialSampler::new(input)?,
        };
        let sampled = if let Some((image, values)) = image_scalar(input, dimensions) {
            sample_image_scalar(image, &output, values, count, cancel)?
        } else {
            let geometry = GridPoints::Image(&output);
            sample_fields(&source, count, |i| geometry.at_linear(i), cancel)?
        };
        install_fields(&source, sampled, &mut output.point_data);
        Ok(DataSet::ImageData(output))
    }
}

impl Filter for ResampleToImageFilter {
    fn name(&self) -> &str {
        "ResampleToImageFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        self.resample(input, None, None)
    }

    fn apply_cancellable(
        &self,
        input: &DataSet,
        cancel: &AtomicBool,
    ) -> Result<DataSet, PipelineError> {
        self.resample(input, None, Some(cancel))
    }

    fn apply_arc(
        &self,
        input: &Arc<DataSet>,
        cancel: Option<&AtomicBool>,
    ) -> Result<DataSet, PipelineError> {
        let sampler = SpatialSampler::from_arc(input)?;
        self.resample(input.as_ref(), Some(sampler), cancel)
    }
}

/// Samples the first input at the points of the second input.
///
/// Provide inputs in the order `[source_data, destination_mesh]`. The source
/// supplies the values and the destination supplies the output geometry.
/// Sample validity is available as `vtkValidPointMask` in the output point data.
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

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), PipelineError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err(PipelineError::Cancelled)
    } else {
        Ok(())
    }
}

fn image_scalar(input: &DataSet, dimensions: [usize; 3]) -> Option<(&ImageData, &[f32])> {
    // Limit temporary axis tables for unusually elongated grids.
    if dimensions.iter().any(|&length| length > 128 * 1024) {
        return None;
    }
    let DataSet::ImageData(image) = input else {
        return None;
    };
    let [array] = image.point_data.arrays() else {
        return None;
    };
    let ArrayData::F32(values) = &array.data else {
        return None;
    };
    (array.num_components == 1 && values.len() == image.num_points()).then_some((image, values))
}

fn sample_image_scalar(
    source: &ImageData,
    destination: &ImageData,
    values: &[f32],
    count: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Samples, PipelineError> {
    check_cancelled(cancel)?;
    check_output_size(count, 1 + std::mem::size_of::<f32>())?;
    let [xs, ys, zs]: [_; 3] = std::array::from_fn(|axis| {
        (0..destination.dimensions[axis])
            .map(|index| {
                let position =
                    (destination.origin[axis] + index as f64 * destination.spacing[axis]) as f32;
                sample_image_axis(
                    source.dimensions[axis],
                    source.origin[axis],
                    source.spacing[axis],
                    position,
                )
            })
            .collect::<Vec<_>>()
    });
    let [nx, ny, _] = source.dimensions;
    let [width, height, _] = destination.dimensions;
    let mut mask = zeroed(count, 0u8)?;
    let mut output = zeroed(count, 0.0f32)?;
    output
        .par_chunks_mut(width)
        .zip(mask.par_chunks_mut(width))
        .enumerate()
        .try_for_each(|(row, (output, mask))| {
            check_cancelled(cancel)?;
            let (Some((y0, y1, ty)), Some((z0, z1, tz))) = (ys[row % height], zs[row / height])
            else {
                return Ok(());
            };
            let rows = [(y0, z0), (y1, z0), (y0, z1), (y1, z1)].map(|(y, z)| {
                let start = (z * ny + y) * nx;
                &values[start..start + nx]
            });
            let yz = [
                (1.0 - ty, 1.0 - tz),
                (ty, 1.0 - tz),
                (1.0 - ty, tz),
                (ty, tz),
            ];
            for ((output, marker), x) in output.iter_mut().zip(mask).zip(&xs) {
                let Some((x0, x1, tx)) = *x else {
                    continue;
                };
                *marker = 1;
                let mut sum = -0.0;
                for (row, (wy, wz)) in rows.into_iter().zip(yz) {
                    let left = (1.0 - tx) * wy * wz;
                    let right = tx * wy * wz;
                    // Zero-weight samples must not propagate NaNs.
                    if left != 0.0 {
                        sum += row[x0] as f64 * left;
                    }
                    if right != 0.0 {
                        sum += row[x1] as f64 * right;
                    }
                }
                *output = sum as f32;
            }
            Ok(())
        })?;
    check_cancelled(cancel)?;
    Ok(Samples {
        mask,
        fields: vec![output],
    })
}

fn check_output_size(count: usize, point_bytes: usize) -> Result<(), PipelineError> {
    if count
        .checked_mul(point_bytes)
        .is_none_or(|bytes| bytes > MAX_OUTPUT_BYTES)
    {
        return Err(output_too_large());
    }
    Ok(())
}

fn sample_fields(
    source: &SpatialSampler<'_>,
    count: usize,
    point: impl Fn(usize) -> [f32; 3] + Sync,
    cancel: Option<&AtomicBool>,
) -> Result<Samples, PipelineError> {
    let arrays = source.field_data().arrays();
    check_cancelled(cancel)?;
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
    check_output_size(count, point_bytes)?;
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
    check_cancelled(cancel)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_scalar_resampling_matches_generic_weights() {
        let dimensions = [4, 3, 1];
        let mut source = ImageData::new(dimensions, [3.0, 0.0, 0.0], [-1.0, 1.0, 1.0]);
        let values = vec![
            -0.0,
            f32::NAN,
            1.0,
            2.0,
            3.0,
            f32::INFINITY,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
        ];
        source
            .point_data
            .add_array(DataArray::new("scalar", 1, ArrayData::F32(values.clone())));
        let source = DataSet::ImageData(source);
        let sampler = SpatialSampler::new(&source).unwrap();
        let (image, _) = image_scalar(&source, dimensions).unwrap();

        // The destination includes points outside the volume, exact nodes
        // next to NaNs, and genuine interpolation in both nondegenerate axes.
        let destination = ImageData::new([9, 7, 1], [-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]);
        let count = destination.num_points();
        let fast = sample_image_scalar(image, &destination, &values, count, None).unwrap();
        let generic = sample_fields(
            &sampler,
            count,
            |i| GridPoints::Image(&destination).at_linear(i),
            None,
        )
        .unwrap();

        assert_eq!(fast.mask, generic.mask);
        assert!(
            fast.fields[0]
                .iter()
                .zip(&generic.fields[0])
                .all(|(&a, &b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
        );
    }
}
