//! NIfTI-1 (`.nii`, `.nii.gz`) medical volumetric image reader and writer producing [`ImageData`].

use crate::error::{IoError, Result};
use crate::limits::{decompress_gzip_limited, read_to_end_limited, MAX_DECOMPRESSED_BYTES};
use flate2::write::GzEncoder;
use flate2::Compression;
use paraviz_core::{ArrayData, DataArray, DataSet, FieldData, ImageData, StructuredGrid};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Reads a NIfTI-1 file (`.nii` or gzip-compressed `.nii.gz`) into an [`ImageData`].
pub fn read_nifti(path: impl AsRef<Path>) -> Result<ImageData> {
    match read_nifti_dataset(path)? {
        DataSet::ImageData(image) => Ok(image),
        _ => Err(IoError::UnsupportedFormat(
            "Oblique NIfTI cannot be returned as ImageData. Use read_nifti_dataset".into(),
        )),
    }
}

/// Reads a NIfTI-1 volume, preserving its voxel-to-world transform.
pub fn read_nifti_dataset(path: impl AsRef<Path>) -> Result<DataSet> {
    let f = File::open(path)?;
    let raw = read_to_end_limited(f, MAX_DECOMPRESSED_BYTES)?;

    let bytes = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        decompress_gzip_limited(&raw, MAX_DECOMPRESSED_BYTES)?
    } else {
        raw
    };

    read_nifti_dataset_bytes(&bytes)
}

/// Parses uncompressed NIfTI-1 bytes into an [`ImageData`].
pub fn read_nifti_bytes(bytes: &[u8]) -> Result<ImageData> {
    match read_nifti_dataset_bytes(bytes)? {
        DataSet::ImageData(image) => Ok(image),
        _ => Err(IoError::UnsupportedFormat(
            "Oblique NIfTI cannot be returned as ImageData. Use read_nifti_dataset_bytes".into(),
        )),
    }
}

/// Parses NIfTI-1 bytes, preserving oblique axes as explicit structured points.
pub fn read_nifti_dataset_bytes(bytes: &[u8]) -> Result<DataSet> {
    if bytes.len() < 348 {
        return Err(IoError::InvalidData(
            "NIfTI file shorter than 348-byte header".into(),
        ));
    }

    let sizeof_le = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let sizeof_be = i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let little_endian = if sizeof_le == 348 {
        true
    } else if sizeof_be == 348 {
        false
    } else {
        return Err(IoError::InvalidData(format!(
            "Invalid NIfTI-1 sizeof_hdr (le={sizeof_le}, be={sizeof_be}, expected 348)"
        )));
    };

    let read_i16 = |off: usize| -> i16 {
        let s = [bytes[off], bytes[off + 1]];
        if little_endian {
            i16::from_le_bytes(s)
        } else {
            i16::from_be_bytes(s)
        }
    };
    let read_f32 = |off: usize| -> f32 {
        let s = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        if little_endian {
            f32::from_le_bytes(s)
        } else {
            f32::from_be_bytes(s)
        }
    };

    let ndim = read_i16(40).max(1) as usize;
    let nx = read_i16(42).max(1) as usize;
    let ny = if ndim >= 2 {
        read_i16(44).max(1) as usize
    } else {
        1
    };
    let nz = if ndim >= 3 {
        read_i16(46).max(1) as usize
    } else {
        1
    };
    let datatype = read_i16(70);
    let sx = read_f32(80).abs();
    let sy = read_f32(84).abs();
    let sz = read_f32(88).abs();
    let spacing = [
        if sx > 0.0 { sx as f64 } else { 1.0 },
        if sy > 0.0 { sy as f64 } else { 1.0 },
        if sz > 0.0 { sz as f64 } else { 1.0 },
    ];
    let vox_offset = (read_f32(108) as usize).max(352);
    let scl_slope = read_f32(112);
    let scl_inter = read_f32(116);
    if ndim > 7 || (4..=ndim).any(|axis| read_i16(40 + axis * 2) > 1) {
        return Err(IoError::UnsupportedFormat(
            "NIfTI volumes with additional non-singleton dimensions are unsupported".into(),
        ));
    }
    let affine = read_affine(read_i16, read_f32, spacing)?;

    if vox_offset > bytes.len() {
        return Err(IoError::InvalidData(format!(
            "NIfTI vox_offset ({vox_offset}) exceeds file size ({})",
            bytes.len()
        )));
    }
    let payload = &bytes[vox_offset..];
    let dimensions = [nx, ny, nz];
    let count = dimensions
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| IoError::InvalidData("NIfTI voxel count overflow".into()))?;
    if !scl_slope.is_finite() || (scl_slope != 0.0 && !scl_inter.is_finite()) {
        return Err(IoError::InvalidData("Non-finite NIfTI scaling".into()));
    }
    let apply_scale = scl_slope != 0.0 && (scl_slope != 1.0 || scl_inter != 0.0);
    macro_rules! read_values {
        ($type:ty, $variant:ident) => {{
            const SIZE: usize = std::mem::size_of::<$type>();
            let bytes =
                crate::limits::check_alloc_bytes(count, SIZE, crate::limits::MAX_ALLOC_BYTES)?;
            if apply_scale {
                crate::limits::check_alloc_bytes(count, 8, crate::limits::MAX_ALLOC_BYTES)?;
            }
            let data = payload
                .get(..bytes)
                .ok_or_else(|| IoError::InvalidData("Truncated NIfTI scalar payload".into()))?;
            let values = data.as_chunks::<SIZE>().0.iter().map(|bytes| {
                if little_endian {
                    <$type>::from_le_bytes(*bytes)
                } else {
                    <$type>::from_be_bytes(*bytes)
                }
            });
            if apply_scale {
                ArrayData::F64(
                    values
                        .map(|value| (value as f64) * scl_slope as f64 + scl_inter as f64)
                        .collect(),
                )
            } else {
                ArrayData::$variant(values.collect())
            }
        }};
    }
    let array_data = match datatype {
        2 => read_values!(u8, U8),
        4 => read_values!(i16, I16),
        8 => read_values!(i32, I32),
        16 => read_values!(f32, F32),
        64 => read_values!(f64, F64),
        256 => read_values!(i8, I8),
        512 => read_values!(u16, U16),
        768 => read_values!(u32, U32),
        1024 => read_values!(i64, I64),
        1280 => read_values!(u64, U64),
        other => {
            return Err(IoError::UnsupportedFormat(format!(
                "Unsupported NIfTI datatype code {other}"
            )));
        }
    };

    transform_volume(
        dimensions,
        affine,
        DataArray::new("intensity", 1, array_data),
    )
}

type Affine = [[f64; 4]; 3];

fn read_affine(
    short: impl Fn(usize) -> i16,
    float: impl Fn(usize) -> f32,
    spacing: [f64; 3],
) -> Result<Affine> {
    let matrix = if short(254) > 0 {
        std::array::from_fn(|row| std::array::from_fn(|col| float(280 + 16 * row + 4 * col) as f64))
    } else if short(252) > 0 {
        let [b, c, d] = [256, 260, 264].map(|off| float(off) as f64);
        let norm = b * b + c * c + d * d;
        let (a, b, c, d) = if norm > 1.0 {
            let norm = norm.sqrt();
            (0.0, b / norm, c / norm, d / norm)
        } else {
            ((1.0 - norm).sqrt(), b, c, d)
        };
        let rotation = [
            [
                a * a + b * b - c * c - d * d,
                2.0 * (b * c - a * d),
                2.0 * (b * d + a * c),
            ],
            [
                2.0 * (b * c + a * d),
                a * a + c * c - b * b - d * d,
                2.0 * (c * d - a * b),
            ],
            [
                2.0 * (b * d - a * c),
                2.0 * (c * d + a * b),
                a * a + d * d - b * b - c * c,
            ],
        ];
        let z_sign = if float(76) < 0.0 { -1.0 } else { 1.0 };
        std::array::from_fn(|row| {
            [
                rotation[row][0] * spacing[0],
                rotation[row][1] * spacing[1],
                rotation[row][2] * spacing[2] * z_sign,
                float(268 + 4 * row) as f64,
            ]
        })
    } else {
        // Older ParaViz files stored a translation with form codes left unset.
        std::array::from_fn(|row| {
            let mut values = [0.0; 4];
            values[row] = spacing[row];
            values[3] = float(268 + 4 * row) as f64;
            values
        })
    };
    let basis = glam::DMat3::from_cols_array(&[
        matrix[0][0],
        matrix[1][0],
        matrix[2][0],
        matrix[0][1],
        matrix[1][1],
        matrix[2][1],
        matrix[0][2],
        matrix[1][2],
        matrix[2][2],
    ]);
    if matrix.iter().flatten().any(|value| !value.is_finite()) || basis.determinant() == 0.0 {
        return Err(IoError::InvalidData(
            "Invalid NIfTI voxel-to-world transform".into(),
        ));
    }
    Ok(matrix)
}

fn transform_volume(
    dimensions: [usize; 3],
    matrix: Affine,
    mut array: DataArray,
) -> Result<DataSet> {
    let axes = matrix.map(|row| {
        (0..3)
            .max_by(|&a, &b| row[a].abs().total_cmp(&row[b].abs()))
            .unwrap()
    });
    let axis_aligned = axes[0] != axes[1]
        && axes[0] != axes[2]
        && axes[1] != axes[2]
        && matrix.iter().zip(axes).all(|(row, axis)| {
            (0..3).all(|col| col == axis || row[col].abs() <= row[axis].abs() * 1e-7)
        });
    if axis_aligned {
        let dims = axes.map(|axis| dimensions[axis]);
        let signed: [f64; 3] = std::array::from_fn(|row| matrix[row][axes[row]]);
        let origin = std::array::from_fn(|row| {
            matrix[row][3] + signed[row].min(0.0) * (dims[row] - 1) as f64
        });
        if axes != [0, 1, 2] || signed.iter().any(|&value| value < 0.0) {
            let count = array.num_tuples();
            crate::limits::check_alloc_bytes(
                count,
                std::mem::size_of::<usize>(),
                crate::limits::MAX_ALLOC_BYTES,
            )?;
            let indices: Vec<_> = (0..count)
                .map(|id| {
                    let out = [id % dims[0], id / dims[0] % dims[1], id / dims[0] / dims[1]];
                    let mut src = [0; 3];
                    for row in 0..3 {
                        src[axes[row]] = if signed[row] < 0.0 {
                            dims[row] - 1 - out[row]
                        } else {
                            out[row]
                        };
                    }
                    src[0] + dimensions[0] * (src[1] + dimensions[1] * src[2])
                })
                .collect();
            array = array.gather(&indices);
        }
        let mut output = ImageData::new(dims, origin, signed.map(f64::abs));
        output.point_data.set_scalars(array);
        return Ok(DataSet::ImageData(output));
    }

    let count = array.num_tuples();
    crate::limits::check_alloc_bytes(count, 12, crate::limits::MAX_ALLOC_BYTES)?;
    let [nx, ny, _] = dimensions;
    let points = (0..count)
        .map(|id| {
            let [i, j, k] = [
                (id % nx) as f64,
                (id / nx % ny) as f64,
                (id / nx / ny) as f64,
            ];
            matrix.map(|row| (row[0] * i + row[1] * j + row[2] * k + row[3]) as f32)
        })
        .collect();
    let mut point_data = FieldData::new();
    point_data.set_scalars(array);
    Ok(DataSet::StructuredGrid(StructuredGrid {
        dimensions,
        points,
        point_data,
        ..Default::default()
    }))
}

/// Writes an axis-aligned image as a scalar NIfTI-1 volume.
pub fn write_nifti(path: impl AsRef<Path>, image: &ImageData) -> Result<()> {
    let matrix = std::array::from_fn(|axis| {
        let mut row = [0.0; 4];
        row[axis] = image.spacing[axis];
        row[3] = image.origin[axis];
        row
    });
    write_volume(path.as_ref(), image.dimensions, matrix, &image.point_data)
}

/// Writes an image or an affine structured grid as a scalar NIfTI-1 volume.
pub fn write_nifti_dataset(path: impl AsRef<Path>, data: &DataSet) -> Result<()> {
    match data {
        DataSet::ImageData(image) => write_nifti(path, image),
        DataSet::StructuredGrid(grid) => {
            let matrix = structured_affine(grid)?;
            write_volume(path.as_ref(), grid.dimensions, matrix, &grid.point_data)
        }
        other => Err(IoError::UnsupportedFormat(format!(
            "NIfTI writer requires ImageData or an affine StructuredGrid, got {}",
            other.type_name()
        ))),
    }
}

fn structured_affine(grid: &StructuredGrid) -> Result<Affine> {
    let [nx, ny, nz] = grid.dimensions;
    let valid = !grid.dimensions.contains(&0)
        && grid
            .dimensions
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            == Some(grid.points.len());
    if !valid {
        return Err(IoError::InvalidData(
            "Invalid NIfTI structured grid dimensions".into(),
        ));
    }
    let point = |index: usize| glam::DVec3::from_array(grid.points[index].map(f64::from));
    let origin = point(0);
    let extent = [nx, ny, nz];
    let last = [nx - 1, (ny - 1) * nx, (nz - 1) * nx * ny];
    let mut basis = std::array::from_fn(|axis| {
        if extent[axis] == 1 {
            glam::DVec3::ZERO
        } else {
            (point(last[axis]) - origin) / (extent[axis] - 1) as f64
        }
    });
    let axes = [glam::DVec3::X, glam::DVec3::Y, glam::DVec3::Z];
    let active: Vec<_> = (0..3).filter(|&axis| extent[axis] > 1).collect();
    match active.as_slice() {
        [] => basis = axes,
        &[axis] => {
            let (u, v) = basis[axis].normalize_or_zero().any_orthonormal_pair();
            basis[(axis + 1) % 3] = u;
            basis[(axis + 2) % 3] = v;
        }
        &[a, b] => {
            basis[3 - a - b] = basis[a].cross(basis[b]).normalize_or_zero();
        }
        _ => {}
    }
    for (index, _) in grid.points.iter().enumerate() {
        let expected = origin
            + basis[0] * (index % nx) as f64
            + basis[1] * (index / nx % ny) as f64
            + basis[2] * (index / nx / ny) as f64;
        let actual = point(index);
        let tolerance =
            8.0 * f32::EPSILON as f64 * actual.abs().max(expected.abs()).max(glam::DVec3::ONE);
        if !actual.is_finite() || (actual - expected).abs().cmpgt(tolerance).any() {
            return Err(IoError::UnsupportedFormat(
                "Non-affine structured grids cannot be written as NIfTI".into(),
            ));
        }
    }
    Ok(std::array::from_fn(|row| {
        [basis[0][row], basis[1][row], basis[2][row], origin[row]]
    }))
}

fn write_volume(
    path: &Path,
    dimensions: [usize; 3],
    affine: Affine,
    fields: &FieldData,
) -> Result<()> {
    let array = fields
        .active_scalars_array()
        .or_else(|| fields.arrays().first())
        .ok_or_else(|| IoError::InvalidData("NIfTI requires a point scalar array".into()))?;
    let count = dimensions.into_iter().try_fold(1usize, usize::checked_mul);
    let basis = glam::DMat3::from_cols_array(&[
        affine[0][0],
        affine[1][0],
        affine[2][0],
        affine[0][1],
        affine[1][1],
        affine[2][1],
        affine[0][2],
        affine[1][2],
        affine[2][2],
    ]);
    if dimensions
        .iter()
        .any(|&size| size == 0 || size > i16::MAX as usize)
        || array.num_components != 1
        || count != Some(array.num_tuples())
        || affine.iter().flatten().any(|&x| !(x as f32).is_finite())
        || basis.as_mat3().determinant() == 0.0
    {
        return Err(IoError::InvalidData(
            "Invalid dimensions, scalar count or geometry for NIfTI".into(),
        ));
    }
    let datatype: i16 = match &array.data {
        ArrayData::U8(_) => 2,
        ArrayData::I16(_) => 4,
        ArrayData::I32(_) => 8,
        ArrayData::F32(_) => 16,
        ArrayData::F64(_) => 64,
        ArrayData::I8(_) => 256,
        ArrayData::U16(_) => 512,
        ArrayData::U32(_) => 768,
        ArrayData::I64(_) => 1024,
        ArrayData::U64(_) => 1280,
    };
    let mut header = [0u8; 352];
    header[0..4].copy_from_slice(&348i32.to_le_bytes());
    header[40..42].copy_from_slice(&3i16.to_le_bytes());
    header[70..72].copy_from_slice(&datatype.to_le_bytes());
    let bitpix = (array.data.scalar_type().byte_size() * 8) as i16;
    header[72..74].copy_from_slice(&bitpix.to_le_bytes());
    header[108..112].copy_from_slice(&352.0f32.to_le_bytes());
    header[112..116].copy_from_slice(&1.0f32.to_le_bytes());
    header[254..256].copy_from_slice(&2i16.to_le_bytes()); // Aligned anatomical coordinates.
    for (axis, dimension) in dimensions.into_iter().enumerate() {
        let dim_offset = 42 + 2 * axis;
        header[dim_offset..dim_offset + 2].copy_from_slice(&(dimension as i16).to_le_bytes());
        let pix_offset = 80 + 4 * axis;
        let spacing = basis.col(axis).length() as f32;
        header[pix_offset..pix_offset + 4].copy_from_slice(&spacing.to_le_bytes());
    }
    for (index, &value) in affine.iter().flatten().enumerate() {
        let offset = 280 + 4 * index;
        header[offset..offset + 4].copy_from_slice(&(value as f32).to_le_bytes());
    }
    header[344..348].copy_from_slice(b"n+1\0");
    let file = BufWriter::new(File::create(path)?);
    if path.to_string_lossy().to_ascii_lowercase().ends_with(".gz") {
        let mut output = GzEncoder::new(file, Compression::default());
        write_data(&mut output, &header, &array.data)?;
        output.finish()?.flush()?;
    } else {
        let mut output = file;
        write_data(&mut output, &header, &array.data)?;
        output.flush()?;
    }
    Ok(())
}

fn write_data(output: &mut impl Write, header: &[u8], data: &ArrayData) -> Result<()> {
    output.write_all(header)?;
    macro_rules! write_values {
        ($values:expr) => {
            for value in $values {
                output.write_all(&value.to_le_bytes())?;
            }
        };
    }
    match data {
        ArrayData::U8(values) => output.write_all(values)?,
        ArrayData::I8(values) => write_values!(values),
        ArrayData::I16(values) => write_values!(values),
        ArrayData::I32(values) => write_values!(values),
        ArrayData::I64(values) => write_values!(values),
        ArrayData::U16(values) => write_values!(values),
        ArrayData::U32(values) => write_values!(values),
        ArrayData::U64(values) => write_values!(values),
        ArrayData::F32(values) => write_values!(values),
        ArrayData::F64(values) => write_values!(values),
    }
    Ok(())
}
