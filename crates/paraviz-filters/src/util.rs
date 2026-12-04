//! Internal shared utilities for geometry extraction, array interpolation,
//! point compaction, and spatial sampling across dataset types.

use glam::Vec3;
use paraviz_core::{
    ArrayData, CellType, DataArray, DataSet, FieldData, ImageData, PipelineError, PolyData,
    RectilinearGrid, StructuredGrid, UnstructuredGrid,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const FX_HASH_K: u64 = 0x517cc1b727220a95;

/// Fast non-cryptographic 64-bit FxHash hasher for integer and small-tuple keys.
#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_HASH_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let chunk = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_to_hash(chunk);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let chunk = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            self.add_to_hash(chunk as u64);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let chunk = u16::from_ne_bytes(bytes[..2].try_into().unwrap());
            self.add_to_hash(chunk as u64);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_i8(&mut self, i: i8) {
        self.add_to_hash(i as u8 as u64);
    }

    #[inline]
    fn write_i16(&mut self, i: i16) {
        self.add_to_hash(i as u16 as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add_to_hash(i as u32 as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_isize(&mut self, i: isize) {
        self.add_to_hash(i as u64);
    }
}

pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

#[inline]
pub(crate) fn fx_map_with_capacity<K, V>(cap: usize) -> FxHashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FxBuildHasher::default())
}

/// Zero-allocation point coordinate lookup for explicit and implicit grids.
#[derive(Clone, Copy)]
pub(crate) enum GridPoints<'a> {
    Explicit {
        points: &'a [[f32; 3]],
        nx: usize,
        ny: usize,
    },
    Image(&'a ImageData),
    Rectilinear(&'a RectilinearGrid),
}

impl<'a> GridPoints<'a> {
    #[inline]
    pub(crate) fn from_dataset(ds: &'a DataSet) -> Result<Self, PipelineError> {
        match ds {
            DataSet::PolyData(pd) => Ok(Self::Explicit {
                points: &pd.points,
                nx: pd.points.len(),
                ny: 1,
            }),
            DataSet::ImageData(img) => Ok(Self::Image(img)),
            DataSet::RectilinearGrid(rg) => Ok(Self::Rectilinear(rg)),
            DataSet::StructuredGrid(sg) => Ok(Self::Explicit {
                points: &sg.points,
                nx: sg.dimensions[0],
                ny: sg.dimensions[1],
            }),
            DataSet::UnstructuredGrid(ug) => Ok(Self::Explicit {
                points: &ug.points,
                nx: ug.points.len(),
                ny: 1,
            }),
            DataSet::MultiBlock(_) => Err(PipelineError::ExecutionFailed(
                "Expected single-block dataset, got MultiBlock".into(),
            )),
        }
    }

    #[inline]
    pub(crate) fn from_structured(points: &'a [[f32; 3]], dims: [usize; 3]) -> Self {
        Self::Explicit {
            points,
            nx: dims[0],
            ny: dims[1],
        }
    }

    #[inline]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Explicit { points, .. } => points.len(),
            Self::Image(img) => img.num_points(),
            Self::Rectilinear(rg) => rg.num_points(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(crate) fn at_ijk(self, i: usize, j: usize, k: usize) -> [f32; 3] {
        match self {
            Self::Explicit { points, nx, ny } => points[i + nx * (j + ny * k)],
            Self::Image(img) => img.point_coords(i, j, k),
            Self::Rectilinear(rg) => rg.point_coords(i, j, k),
        }
    }

    #[inline]
    pub(crate) fn at_linear(self, idx: usize) -> [f32; 3] {
        match self {
            Self::Explicit { points, .. } => points[idx],
            Self::Image(img) => {
                let [nx, ny, _] = img.dimensions;
                let i = idx % nx;
                let rem = idx / nx;
                let j = rem % ny;
                let k = rem / ny;
                img.point_coords(i, j, k)
            }
            Self::Rectilinear(rg) => {
                let [nx, ny, _] = rg.dimensions();
                let i = idx % nx;
                let rem = idx / nx;
                let j = rem % ny;
                let k = rem / ny;
                rg.point_coords(i, j, k)
            }
        }
    }

    /// Materializes all points in parallel when an owned `Vec<[f32; 3]>` output buffer is required.
    pub(crate) fn to_vec_par(self) -> Vec<[f32; 3]> {
        match self {
            Self::Explicit { points, .. } => points.to_vec(),
            Self::Image(img) => {
                let [nx, ny, nz] = img.dimensions;
                let n = nx * ny * nz;
                (0..n)
                    .into_par_iter()
                    .map(|idx| {
                        let i = idx % nx;
                        let rem = idx / nx;
                        let j = rem % ny;
                        let k = rem / ny;
                        img.point_coords(i, j, k)
                    })
                    .collect()
            }
            Self::Rectilinear(rg) => {
                let [nx, ny, nz] = rg.dimensions();
                let n = nx * ny * nz;
                (0..n)
                    .into_par_iter()
                    .map(|idx| {
                        let i = idx % nx;
                        let rem = idx / nx;
                        let j = rem % ny;
                        let k = rem / ny;
                        rg.point_coords(i, j, k)
                    })
                    .collect()
            }
        }
    }
}

/// Linearly interpolates a `FieldData` across edge samples `(pt_a, pt_b, t)`.
pub(crate) fn interpolate_field_data_edges(
    src: &FieldData,
    edges: &[(usize, usize, f64)],
) -> FieldData {
    let arrays: Vec<DataArray> = src
        .arrays()
        .iter()
        .map(|arr| interpolate_array_edges(arr, edges))
        .collect();
    let mut out = FieldData::new();
    for arr in arrays {
        out.add_array(arr);
    }
    out.active_scalars = src.active_scalars.clone();
    out.active_vectors = src.active_vectors.clone();
    out.active_normals = src.active_normals.clone();
    out
}

/// Linearly interpolates a single `DataArray` across edge samples `(pt_a, pt_b, t)`.
pub(crate) fn interpolate_array_edges(
    arr: &DataArray,
    edges: &[(usize, usize, f64)],
) -> DataArray {
    let nc = arr.num_components;
    if let (1, ArrayData::F32(values)) = (nc, &arr.data) {
        let interpolated = edges
            .par_iter()
            .map(|&(a, b, t)| {
                let va = values[a] as f64;
                let vb = values[b] as f64;
                (va + (vb - va) * t) as f32
            })
            .collect();
        return DataArray::new(arr.name.clone(), nc, ArrayData::F32(interpolated));
    }
    let is_f64 = matches!(arr.data, ArrayData::F64(_));
    if is_f64 {
        let vals: Vec<f64> = edges
            .par_iter()
            .flat_map_iter(|&(a, b, t)| {
                let ba = a * nc;
                let bb = b * nc;
                (0..nc).map(move |c| {
                    let va = arr.data.get_f64(ba + c);
                    let vb = arr.data.get_f64(bb + c);
                    va + (vb - va) * t
                })
            })
            .collect();
        DataArray::new(arr.name.clone(), nc, ArrayData::F64(vals))
    } else {
        let vals: Vec<f32> = edges
            .par_iter()
            .flat_map_iter(|&(a, b, t)| {
                let ba = a * nc;
                let bb = b * nc;
                (0..nc).map(move |c| {
                    let va = arr.data.get_f64(ba + c);
                    let vb = arr.data.get_f64(bb + c);
                    (va + (vb - va) * t) as f32
                })
            })
            .collect();
        DataArray::new(arr.name.clone(), nc, ArrayData::F32(vals))
    }
}

/// Interpolates a `FieldData` using arbitrary weighted point tuples per output point.
pub(crate) fn interpolate_field_data_weighted(
    src: &FieldData,
    samples: &[Option<SampleWeights>],
) -> FieldData {
    let mut out = FieldData::new();
    for arr in src.arrays() {
        let nc = arr.num_components;
        let is_f64 = matches!(arr.data, ArrayData::F64(_));
        if is_f64 {
            let vals: Vec<f64> = samples
                .par_iter()
                .flat_map_iter(|sample| {
                    let mut acc = vec![0.0f64; nc];
                    if let Some(weights) = sample {
                        for &(idx, w) in weights.as_slice() {
                            if w == 0.0 {
                                continue;
                            }
                            let base = idx * nc;
                            for (c, slot) in acc.iter_mut().enumerate() {
                                *slot += arr.data.get_f64(base + c) * w;
                            }
                        }
                    }
                    acc.into_iter()
                })
                .collect();
            out.add_array(DataArray::new(arr.name.clone(), nc, ArrayData::F64(vals)));
        } else {
            let vals: Vec<f32> = samples
                .par_iter()
                .flat_map_iter(|sample| {
                    let mut acc = vec![0.0f64; nc];
                    if let Some(weights) = sample {
                        for &(idx, w) in weights.as_slice() {
                            if w == 0.0 {
                                continue;
                            }
                            let base = idx * nc;
                            for (c, slot) in acc.iter_mut().enumerate() {
                                *slot += arr.data.get_f64(base + c) * w;
                            }
                        }
                    }
                    acc.into_iter().map(|v| v as f32)
                })
                .collect();
            out.add_array(DataArray::new(arr.name.clone(), nc, ArrayData::F32(vals)));
        }
    }
    out.active_scalars = src.active_scalars.clone();
    out.active_vectors = src.active_vectors.clone();
    out.active_normals = src.active_normals.clone();
    out
}

/// Merges multiple `PolyData` meshes into a single `PolyData`, offsetting vertex indices
/// and concatenating matching `point_data` and `cell_data` arrays.
pub(crate) fn merge_polydata(mut parts: Vec<PolyData>) -> PolyData {
    if parts.len() == 1 {
        return parts.pop().unwrap();
    }
    let refs: Vec<&PolyData> = parts.iter().collect();
    merge_polydata_refs(&refs)
}

/// Merges a slice of `&PolyData` meshes into a single `PolyData`, offsetting vertex indices
/// and concatenating matching `point_data` and `cell_data` arrays (aligned in `verts`,
/// `lines`, `polys`, `strips` order).
pub(crate) fn merge_polydata_refs(parts: &[&PolyData]) -> PolyData {
    if parts.is_empty() {
        return PolyData::new();
    }
    if parts.len() == 1 {
        return parts[0].clone();
    }

    let total_points: usize = parts.iter().map(|p| p.points.len()).sum();
    let mut points = Vec::with_capacity(total_points);
    let mut verts = Vec::new();
    let mut lines = Vec::new();
    let mut polys = paraviz_core::CellList::new();
    let mut strips = Vec::new();

    for part in parts {
        let offset = points.len() as u32;
        points.extend_from_slice(&part.points);
        for &v in &part.verts {
            verts.push(v + offset);
        }
        for line in &part.lines {
            lines.push(line.iter().map(|&v| v + offset).collect());
        }
        polys.extend_with_offset(&part.polys, offset);
        for strip in &part.strips {
            strips.push(strip.iter().map(|&v| v + offset).collect());
        }
    }

    let point_parts: Vec<(&FieldData, usize)> = parts
        .iter()
        .filter(|p| !p.points.is_empty())
        .map(|p| (&p.point_data, p.points.len()))
        .collect();
    let point_data = merge_common_field_data(&point_parts);

    // Build cell_data aligned to output cell order: all verts, then all lines, then all polys, then all strips.
    let cell_data = merge_polydata_cell_data(parts);

    PolyData {
        points,
        verts,
        lines,
        polys,
        strips,
        point_data,
        cell_data,
        ..Default::default()
    }
}

fn merge_polydata_cell_data(parts: &[&PolyData]) -> FieldData {
    let non_empty: Vec<&PolyData> = parts
        .iter()
        .copied()
        .filter(|p| p.num_cells() > 0)
        .collect();
    let Some(first) = non_empty.first() else {
        return FieldData::new();
    };

    let common_names: Vec<(String, usize)> = first
        .cell_data
        .arrays()
        .iter()
        .filter(|a| {
            non_empty.iter().all(|p| {
                p.cell_data
                    .get(&a.name)
                    .is_some_and(|other| other.num_components == a.num_components)
            })
        })
        .map(|a| (a.name.clone(), a.num_components))
        .collect();

    if common_names.is_empty() {
        return FieldData::new();
    }

    let total_cells: usize = non_empty.iter().map(|p| p.num_cells()).sum();
    let mut out = FieldData::new();

    for (name, nc) in common_names {
        let same_i32 = non_empty
            .iter()
            .all(|p| matches!(p.cell_data.get(&name).unwrap().data, ArrayData::I32(_)));
        let same_f64 = non_empty
            .iter()
            .all(|p| matches!(p.cell_data.get(&name).unwrap().data, ArrayData::F64(_)));

        // Collect tuples in cell-category order: verts, lines, polys, strips.
        let append_range = |buf_f64: &mut Vec<f64>, p: &PolyData, start: usize, count: usize| {
            let arr = p.cell_data.get(&name).unwrap();
            for t in start..(start + count) {
                let base = t * nc;
                for c in 0..nc {
                    buf_f64.push(arr.data.get_f64(base + c));
                }
            }
        };

        let mut buf = Vec::with_capacity(total_cells * nc);
        for p in &non_empty {
            append_range(&mut buf, p, 0, p.verts.len());
        }
        for p in &non_empty {
            let start = p.verts.len();
            append_range(&mut buf, p, start, p.lines.len());
        }
        for p in &non_empty {
            let start = p.verts.len() + p.lines.len();
            append_range(&mut buf, p, start, p.polys.len());
        }
        for p in &non_empty {
            let start = p.verts.len() + p.lines.len() + p.polys.len();
            append_range(&mut buf, p, start, p.strips.len());
        }

        let data = if same_i32 {
            ArrayData::I32(buf.into_iter().map(|v| v as i32).collect())
        } else if same_f64 {
            ArrayData::F64(buf)
        } else {
            ArrayData::F32(buf.into_iter().map(|v| v as f32).collect())
        };
        out.add_array(DataArray::new(name, nc, data));
    }

    preserve_active_designations(&first.cell_data, &mut out);
    out
}

/// Merges common arrays across a list of `(FieldData, tuple_count)` slices.
pub(crate) fn merge_common_field_data(parts: &[(&FieldData, usize)]) -> FieldData {
    let Some((first_fd, _)) = parts.first() else {
        return FieldData::new();
    };
    let common_names: Vec<(String, usize)> = first_fd
        .arrays()
        .iter()
        .filter(|a| {
            parts.iter().all(|(fd, _)| {
                fd.get(&a.name)
                    .is_some_and(|other| other.num_components == a.num_components)
            })
        })
        .map(|a| (a.name.clone(), a.num_components))
        .collect();

    if common_names.is_empty() {
        return FieldData::new();
    }

    let total_tuples: usize = parts.iter().map(|(_, n)| *n).sum();
    let mut out = FieldData::new();
    for (name, nc) in common_names {
        let same_i32 = parts
            .iter()
            .all(|(fd, _)| matches!(fd.get(&name).unwrap().data, ArrayData::I32(_)));
        let same_f64 = parts
            .iter()
            .all(|(fd, _)| matches!(fd.get(&name).unwrap().data, ArrayData::F64(_)));

        let mut buf = Vec::with_capacity(total_tuples * nc);
        for &(fd, count) in parts {
            let arr = fd.get(&name).unwrap();
            let n = count.min(arr.num_tuples());
            for t in 0..n {
                let base = t * nc;
                for c in 0..nc {
                    buf.push(arr.data.get_f64(base + c));
                }
            }
        }

        let data = if same_i32 {
            ArrayData::I32(buf.into_iter().map(|v| v as i32).collect())
        } else if same_f64 {
            ArrayData::F64(buf)
        } else {
            ArrayData::F32(buf.into_iter().map(|v| v as f32).collect())
        };
        out.add_array(DataArray::new(name, nc, data));
    }
    preserve_active_designations(first_fd, &mut out);
    out
}

fn preserve_active_designations(src: &FieldData, dst: &mut FieldData) {
    if let Some(ref s) = src.active_scalars
        && dst.get(s).is_some()
    {
        dst.active_scalars = Some(s.clone());
    }
    if let Some(ref v) = src.active_vectors
        && dst.get(v).is_some()
    {
        dst.active_vectors = Some(v.clone());
    }
    if let Some(ref n) = src.active_normals
        && dst.get(n).is_some()
    {
        dst.active_normals = Some(n.clone());
    }
}

/// Computes the unnormalized area-weighted polygon normal using Newell's method.
/// Its magnitude is `2 * area` for triangles.
#[inline]
pub(crate) fn polygon_area_normal(points: &[[f32; 3]], poly: &[u32]) -> Vec3 {
    let m = poly.len();
    if m < 3 {
        return Vec3::ZERO;
    }
    let mut n = Vec3::ZERO;
    for i in 0..m {
        let a = Vec3::from_array(points[poly[i] as usize]);
        let b = Vec3::from_array(points[poly[(i + 1) % m] as usize]);
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    n
}

/// Builds `(CellType, vertex_indices)` for each cell of a structured grid of `dims`.
pub(crate) fn structured_cells(dims: [usize; 3], prefer_voxel: bool) -> Vec<(CellType, Vec<u32>)> {
    let [nx, ny, nz] = dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return Vec::new();
    }
    let pt = |i: usize, j: usize, k: usize| -> u32 { (i + nx * (j + ny * k)) as u32 };
    let cx = nx.saturating_sub(1).max(1);
    let cy = ny.saturating_sub(1).max(1);
    let cz = nz.saturating_sub(1).max(1);
    let mut cells = Vec::with_capacity(cx * cy * cz);

    let dim_count = usize::from(nx > 1) + usize::from(ny > 1) + usize::from(nz > 1);
    match dim_count {
        0 => {
            cells.push((CellType::Vertex, vec![0]));
        }
        1 => {
            for k in 0..cz {
                for j in 0..cy {
                    for i in 0..cx {
                        let di = usize::from(nx > 1);
                        let dj = usize::from(ny > 1);
                        let dk = usize::from(nz > 1);
                        cells.push((
                            CellType::Line,
                            vec![pt(i, j, k), pt(i + di, j + dj, k + dk)],
                        ));
                    }
                }
            }
        }
        2 => {
            let ct = if prefer_voxel {
                CellType::Pixel
            } else {
                CellType::Quad
            };
            for k in 0..cz {
                for j in 0..cy {
                    for i in 0..cx {
                        let verts = if nz == 1 {
                            if prefer_voxel {
                                vec![pt(i, j, 0), pt(i + 1, j, 0), pt(i, j + 1, 0), pt(i + 1, j + 1, 0)]
                            } else {
                                vec![pt(i, j, 0), pt(i + 1, j, 0), pt(i + 1, j + 1, 0), pt(i, j + 1, 0)]
                            }
                        } else if ny == 1 {
                            if prefer_voxel {
                                vec![pt(i, 0, k), pt(i + 1, 0, k), pt(i, 0, k + 1), pt(i + 1, 0, k + 1)]
                            } else {
                                vec![pt(i, 0, k), pt(i + 1, 0, k), pt(i + 1, 0, k + 1), pt(i, 0, k + 1)]
                            }
                        } else if prefer_voxel {
                            vec![pt(0, j, k), pt(0, j + 1, k), pt(0, j, k + 1), pt(0, j + 1, k + 1)]
                        } else {
                            vec![pt(0, j, k), pt(0, j + 1, k), pt(0, j + 1, k + 1), pt(0, j, k + 1)]
                        };
                        cells.push((ct, verts));
                    }
                }
            }
        }
        _ => {
            let ct = if prefer_voxel {
                CellType::Voxel
            } else {
                CellType::Hexahedron
            };
            for k in 0..cz {
                for j in 0..cy {
                    for i in 0..cx {
                        let verts = if prefer_voxel {
                            vec![
                                pt(i, j, k),
                                pt(i + 1, j, k),
                                pt(i, j + 1, k),
                                pt(i + 1, j + 1, k),
                                pt(i, j, k + 1),
                                pt(i + 1, j, k + 1),
                                pt(i, j + 1, k + 1),
                                pt(i + 1, j + 1, k + 1),
                            ]
                        } else {
                            vec![
                                pt(i, j, k),
                                pt(i + 1, j, k),
                                pt(i + 1, j + 1, k),
                                pt(i, j + 1, k),
                                pt(i, j, k + 1),
                                pt(i + 1, j, k + 1),
                                pt(i + 1, j + 1, k + 1),
                                pt(i, j + 1, k + 1),
                            ]
                        };
                        cells.push((ct, verts));
                    }
                }
            }
        }
    }
    cells
}

/// Converts any single-block `DataSet` into an `UnstructuredGrid`.
pub(crate) fn dataset_to_unstructured(ds: &DataSet) -> Result<UnstructuredGrid, PipelineError> {
    match ds {
        DataSet::UnstructuredGrid(ug) => Ok(ug.clone()),
        DataSet::PolyData(pd) => {
            let mut ug = UnstructuredGrid::new();
            ug.points = pd.points.clone();
            for &v in &pd.verts {
                ug.push_cell(CellType::Vertex, &[v]);
            }
            for line in &pd.lines {
                let ct = if line.len() == 2 {
                    CellType::Line
                } else {
                    CellType::PolyLine
                };
                ug.push_cell(ct, line);
            }
            for poly in &pd.polys {
                let ct = match poly.len() {
                    3 => CellType::Triangle,
                    4 => CellType::Quad,
                    _ => CellType::Polygon,
                };
                ug.push_cell(ct, poly);
            }
            for strip in &pd.strips {
                ug.push_cell(CellType::TriangleStrip, strip);
            }
            ug.point_data = pd.point_data.clone();
            ug.cell_data = pd.cell_data.clone();
            ug.field_data = pd.field_data.clone();
            Ok(ug)
        }
        DataSet::ImageData(img) => {
            let mut ug = UnstructuredGrid::new();
            ug.points = GridPoints::Image(img).to_vec_par();
            for (ct, verts) in structured_cells(img.dimensions, true) {
                ug.push_cell(ct, &verts);
            }
            ug.point_data = img.point_data.clone();
            ug.cell_data = img.cell_data.clone();
            ug.field_data = img.field_data.clone();
            Ok(ug)
        }
        DataSet::RectilinearGrid(rg) => {
            let mut ug = UnstructuredGrid::new();
            ug.points = GridPoints::Rectilinear(rg).to_vec_par();
            for (ct, verts) in structured_cells(rg.dimensions(), true) {
                ug.push_cell(ct, &verts);
            }
            ug.point_data = rg.point_data.clone();
            ug.cell_data = rg.cell_data.clone();
            ug.field_data = rg.field_data.clone();
            Ok(ug)
        }
        DataSet::StructuredGrid(sg) => {
            let mut ug = UnstructuredGrid::new();
            ug.points = sg.points.clone();
            for (ct, verts) in structured_cells(sg.dimensions, false) {
                ug.push_cell(ct, &verts);
            }
            ug.point_data = sg.point_data.clone();
            ug.cell_data = sg.cell_data.clone();
            ug.field_data = sg.field_data.clone();
            Ok(ug)
        }
        DataSet::MultiBlock(_) => Err(PipelineError::ExecutionFailed(
            "Expected single-block dataset, got MultiBlock".into(),
        )),
    }
}

/// Merges multiple `UnstructuredGrid` meshes into one `UnstructuredGrid`, preserving common
/// `point_data` and `cell_data` arrays.
pub(crate) fn merge_unstructured_refs(parts: &[&UnstructuredGrid]) -> UnstructuredGrid {
    if parts.is_empty() {
        return UnstructuredGrid::new();
    }
    if parts.len() == 1 {
        return parts[0].clone();
    }

    let total_points: usize = parts.iter().map(|g| g.points.len()).sum();
    let total_cells: usize = parts.iter().map(|g| g.num_cells()).sum();
    let mut out = UnstructuredGrid::new();
    out.points.reserve(total_points);
    out.cell_types.reserve(total_cells);

    for part in parts {
        let offset = out.points.len() as u32;
        out.points.extend_from_slice(&part.points);
        for c in 0..part.num_cells() {
            let shifted: Vec<u32> = part.cell_points(c).iter().map(|&v| v + offset).collect();
            out.push_cell(part.cell_types[c], &shifted);
        }
    }

    let point_parts: Vec<(&FieldData, usize)> = parts
        .iter()
        .filter(|g| !g.points.is_empty())
        .map(|g| (&g.point_data, g.points.len()))
        .collect();
    out.point_data = merge_common_field_data(&point_parts);

    let cell_parts: Vec<(&FieldData, usize)> = parts
        .iter()
        .filter(|g| g.num_cells() > 0)
        .map(|g| (&g.cell_data, g.num_cells()))
        .collect();
    out.cell_data = merge_common_field_data(&cell_parts);

    out
}

/// Compacts a `PolyData` to only reference used points and remaps `point_data`.
pub(crate) fn compact_polydata_points(mut pd: PolyData) -> PolyData {
    let n = pd.points.len();
    let mut used = vec![false; n];
    for &v in &pd.verts {
        if (v as usize) < n {
            used[v as usize] = true;
        }
    }
    for line in &pd.lines {
        for &v in line {
            if (v as usize) < n {
                used[v as usize] = true;
            }
        }
    }
    for poly in &pd.polys {
        for &v in poly {
            if (v as usize) < n {
                used[v as usize] = true;
            }
        }
    }
    for strip in &pd.strips {
        for &v in strip {
            if (v as usize) < n {
                used[v as usize] = true;
            }
        }
    }

    let mut remap = vec![u32::MAX; n];
    let mut old_indices = Vec::new();
    let mut new_points = Vec::new();
    for (i, &is_used) in used.iter().enumerate() {
        if is_used {
            remap[i] = new_points.len() as u32;
            new_points.push(pd.points[i]);
            old_indices.push(i);
        }
    }

    if old_indices.len() == n {
        return pd;
    }

    for v in &mut pd.verts {
        *v = remap[*v as usize];
    }
    for line in &mut pd.lines {
        for v in line {
            *v = remap[*v as usize];
        }
    }
    for v in pd.polys.connectivity_mut() {
        *v = remap[*v as usize];
    }
    for strip in &mut pd.strips {
        for v in strip {
            *v = remap[*v as usize];
        }
    }
    pd.points = new_points;
    pd.point_data = pd.point_data.gather(&old_indices);
    pd
}

/// Compacts an `UnstructuredGrid` to only keep used points and remaps `point_data`.
pub(crate) fn compact_unstructured_points(mut ug: UnstructuredGrid) -> UnstructuredGrid {
    let n = ug.points.len();
    let mut used = vec![false; n];
    for &v in &ug.connectivity {
        if (v as usize) < n {
            used[v as usize] = true;
        }
    }
    let mut remap = vec![u32::MAX; n];
    let mut old_indices = Vec::new();
    let mut new_points = Vec::new();
    for (i, &is_used) in used.iter().enumerate() {
        if is_used {
            remap[i] = new_points.len() as u32;
            new_points.push(ug.points[i]);
            old_indices.push(i);
        }
    }
    if old_indices.len() == n {
        return ug;
    }
    for v in &mut ug.connectivity {
        *v = remap[*v as usize];
    }
    ug.points = new_points;
    ug.point_data = ug.point_data.gather(&old_indices);
    ug
}

/// Canonical edge key for two vertex indices (order-independent).
#[inline]
pub(crate) fn canonical_edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | (hi as u64)
}

/// Spatial locator and point-data sampler supporting `ImageData`, `RectilinearGrid`,
/// `StructuredGrid`, and `UnstructuredGrid`.
#[derive(Clone, Copy)]
pub(crate) enum SampleWeights {
    Grid([(usize, f64); 8]),
    Tetrahedron([(usize, f64); 4]),
}

impl SampleWeights {
    pub(crate) fn as_slice(&self) -> &[(usize, f64)] {
        match self {
            Self::Grid(weights) => weights,
            Self::Tetrahedron(weights) => weights,
        }
    }

    pub(crate) fn component(&self, array: &DataArray, component: usize) -> f64 {
        self.as_slice()
            .iter()
            .filter(|(_, weight)| *weight != 0.0)
            .map(|&(index, weight)| {
                array.data.get_f64(index * array.num_components + component) * weight
            })
            .sum()
    }
}

pub(crate) enum SpatialSampler<'a> {
    Image(&'a ImageData),
    Rectilinear(&'a RectilinearGrid),
    Structured {
        grid: &'a StructuredGrid,
        accel: Arc<TetAccel>,
    },
    Unstructured {
        grid: &'a UnstructuredGrid,
        accel: Arc<TetAccel>,
    },
}

pub(crate) struct TetAccel {
    bounds_min: Vec3,
    inv_cell_size: Vec3,
    dims: [usize; 3],
    bucket_offsets: Vec<u32>,
    bucket_tets: Vec<u32>,
    tets: Vec<[u32; 4]>,
}

type TetAccelCacheEntry = (usize, Weak<DataSet>, Arc<TetAccel>);

fn tet_accel_cache() -> &'static Mutex<Vec<TetAccelCacheEntry>> {
    static CACHE: OnceLock<Mutex<Vec<TetAccelCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn cached_tet_accel(
    ds: &Arc<DataSet>,
    build: impl FnOnce() -> Result<TetAccel, PipelineError>,
) -> Result<Arc<TetAccel>, PipelineError> {
    let key = Arc::as_ptr(ds) as usize;
    if let Ok(mut guard) = tet_accel_cache().lock() {
        // Evict dropped datasets and look for an exact live Arc match.
        guard.retain(|(_, weak, _)| weak.strong_count() > 0);
        if let Some(pos) = guard.iter().position(|(k, weak, _)| {
            *k == key && weak.upgrade().is_some_and(|live| Arc::ptr_eq(&live, ds))
        }) {
            let entry = guard.remove(pos);
            let accel = Arc::clone(&entry.2);
            guard.push(entry);
            return Ok(accel);
        }
    }
    let accel = Arc::new(build()?);
    if let Ok(mut guard) = tet_accel_cache().lock() {
        if guard.len() >= 8 {
            guard.remove(0);
        }
        guard.push((key, Arc::downgrade(ds), Arc::clone(&accel)));
    }
    Ok(accel)
}

const MAX_SPATIAL_TETS: usize = 10_000_000;
const MAX_SPATIAL_BUCKET_ENTRIES: usize = 32_000_000;

fn spatial_budget() -> PipelineError {
    PipelineError::ExecutionFailed("Spatial index exceeds its memory budget".into())
}

fn invalid_spatial_connectivity() -> PipelineError {
    PipelineError::ExecutionFailed("Invalid connectivity in spatial sampler".into())
}

impl TetAccel {
    fn from_structured(sg: &StructuredGrid) -> Result<Self, PipelineError> {
        let [nx, ny, nz] = sg.dimensions;
        let point_count = sg
            .dimensions
            .into_iter()
            .try_fold(1usize, usize::checked_mul);
        if point_count != Some(sg.points.len()) || sg.points.len() > u32::MAX as usize {
            return Err(PipelineError::ExecutionFailed(
                "Invalid structured sampler dimensions".into(),
            ));
        }
        let mut tets = Vec::new();
        if nx >= 2 && ny >= 2 && nz >= 2 {
            let hex_tets = [
                CellType::Hexahedron.tetrahedra_with_parity(false),
                CellType::Hexahedron.tetrahedra_with_parity(true),
            ];
            let count = ((nx - 1) * (ny - 1) * (nz - 1))
                .checked_mul(5)
                .filter(|&count| count <= MAX_SPATIAL_TETS)
                .ok_or_else(spatial_budget)?;
            tets.try_reserve_exact(count)
                .map_err(|_| spatial_budget())?;
            for k in 0..(nz - 1) {
                for j in 0..(ny - 1) {
                    for i in 0..(nx - 1) {
                        let c = [
                            sg.point_index(i, j, k) as u32,
                            sg.point_index(i + 1, j, k) as u32,
                            sg.point_index(i + 1, j + 1, k) as u32,
                            sg.point_index(i, j + 1, k) as u32,
                            sg.point_index(i, j, k + 1) as u32,
                            sg.point_index(i + 1, j, k + 1) as u32,
                            sg.point_index(i + 1, j + 1, k + 1) as u32,
                            sg.point_index(i, j + 1, k + 1) as u32,
                        ];
                        for t in &hex_tets[(i + j + k) % 2] {
                            tets.push([c[t[0]], c[t[1]], c[t[2]], c[t[3]]]);
                        }
                    }
                }
            }
        }
        Self::build(&sg.points, tets)
    }

    fn from_unstructured(ug: &UnstructuredGrid) -> Result<Self, PipelineError> {
        let mut tets = Vec::new();
        for cell_idx in 0..ug.num_cells() {
            let ct = ug.cell_types[cell_idx];
            let pts = ug
                .offsets
                .get(cell_idx..cell_idx + 2)
                .and_then(|offset| ug.connectivity.get(offset[0] as usize..offset[1] as usize))
                .ok_or_else(invalid_spatial_connectivity)?;
            let cell_tets = ct.tetrahedra();
            if tets.len() + cell_tets.len() > MAX_SPATIAL_TETS {
                return Err(spatial_budget());
            }
            for t in cell_tets {
                if t.iter().any(|&corner| {
                    pts.get(corner)
                        .is_none_or(|&index| index as usize >= ug.points.len())
                }) {
                    return Err(invalid_spatial_connectivity());
                }
                tets.push(t.map(|corner| pts[corner]));
            }
        }
        Self::build(&ug.points, tets)
    }

    fn build(points: &[[f32; 3]], tets: Vec<[u32; 4]>) -> Result<Self, PipelineError> {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for &p in points {
            let v = Vec3::from_array(p);
            bmin = bmin.min(v);
            bmax = bmax.max(v);
        }
        if tets.is_empty() || !bmin.is_finite() {
            return Ok(Self {
                bounds_min: Vec3::ZERO,
                inv_cell_size: Vec3::ZERO,
                dims: [1, 1, 1],
                bucket_offsets: vec![0, 0],
                bucket_tets: Vec::new(),
                tets,
            });
        }

        let extent = (bmax - bmin).max(Vec3::splat(1e-5));
        let target_buckets = (tets.len() / 8).clamp(64, 65_536) as f64;
        let vol = (extent.x as f64) * (extent.y as f64) * (extent.z as f64);
        let cell_h = (vol / target_buckets).cbrt().max(1e-6);
        let mut dims = [
            ((extent.x as f64 / cell_h).round() as usize).clamp(4, 128),
            ((extent.y as f64 / cell_h).round() as usize).clamp(4, 128),
            ((extent.z as f64 / cell_h).round() as usize).clamp(4, 128),
        ];
        while dims[0] * dims[1] * dims[2] > 65_536 {
            let max_ax = if dims[0] >= dims[1] && dims[0] >= dims[2] {
                0
            } else if dims[1] >= dims[2] {
                1
            } else {
                2
            };
            if dims[max_ax] <= 4 {
                break;
            }
            dims[max_ax] = (dims[max_ax] * 3 / 4).max(4);
        }
        let inv_cell_size = Vec3::new(
            dims[0] as f32 / extent.x,
            dims[1] as f32 / extent.y,
            dims[2] as f32 / extent.z,
        );
        let n_buckets = dims[0] * dims[1] * dims[2];
        let mut counts = vec![0u32; n_buckets];
        let mut tet_boxes: Vec<[usize; 6]> = Vec::with_capacity(tets.len());

        let mut entries = 0usize;
        for tet in &tets {
            let mut tmin = Vec3::splat(f32::INFINITY);
            let mut tmax = Vec3::splat(f32::NEG_INFINITY);
            for &vi in tet {
                let p = Vec3::from_array(points[vi as usize]);
                tmin = tmin.min(p);
                tmax = tmax.max(p);
            }
            let i0 = (((tmin.x - bmin.x) * inv_cell_size.x).floor() as isize)
                .clamp(0, dims[0] as isize - 1) as usize;
            let j0 = (((tmin.y - bmin.y) * inv_cell_size.y).floor() as isize)
                .clamp(0, dims[1] as isize - 1) as usize;
            let k0 = (((tmin.z - bmin.z) * inv_cell_size.z).floor() as isize)
                .clamp(0, dims[2] as isize - 1) as usize;
            let i1 = (((tmax.x - bmin.x) * inv_cell_size.x).floor() as isize)
                .clamp(0, dims[0] as isize - 1) as usize;
            let j1 = (((tmax.y - bmin.y) * inv_cell_size.y).floor() as isize)
                .clamp(0, dims[1] as isize - 1) as usize;
            let k1 = (((tmax.z - bmin.z) * inv_cell_size.z).floor() as isize)
                .clamp(0, dims[2] as isize - 1) as usize;

            entries += (i1 - i0 + 1) * (j1 - j0 + 1) * (k1 - k0 + 1);
            if entries > MAX_SPATIAL_BUCKET_ENTRIES {
                return Err(spatial_budget());
            }
            tet_boxes.push([i0, i1, j0, j1, k0, k1]);
            for k in k0..=k1 {
                let k_off = dims[1] * k;
                for j in j0..=j1 {
                    let row = dims[0] * (j + k_off);
                    for i in i0..=i1 {
                        counts[row + i] += 1;
                    }
                }
            }
        }

        let mut bucket_offsets = Vec::with_capacity(n_buckets + 1);
        bucket_offsets.push(0u32);
        let mut total = 0u32;
        for &c in &counts {
            total += c;
            bucket_offsets.push(total);
        }
        let mut cursor = bucket_offsets[..n_buckets].to_vec();
        let mut bucket_tets = vec![0u32; total as usize];
        for (tid, [i0, i1, j0, j1, k0, k1]) in tet_boxes.into_iter().enumerate() {
            let tid_u32 = tid as u32;
            for k in k0..=k1 {
                let k_off = dims[1] * k;
                for j in j0..=j1 {
                    let row = dims[0] * (j + k_off);
                    for i in i0..=i1 {
                        let slot = &mut cursor[row + i];
                        bucket_tets[*slot as usize] = tid_u32;
                        *slot += 1;
                    }
                }
            }
        }

        Ok(Self {
            bounds_min: bmin,
            inv_cell_size,
            dims,
            bucket_offsets,
            bucket_tets,
            tets,
        })
    }

    fn locate(&self, points: &[[f32; 3]], pos: Vec3) -> Option<SampleWeights> {
        if self.tets.is_empty() {
            return None;
        }
        let fx = (pos.x - self.bounds_min.x) * self.inv_cell_size.x;
        let fy = (pos.y - self.bounds_min.y) * self.inv_cell_size.y;
        let fz = (pos.z - self.bounds_min.z) * self.inv_cell_size.z;
        if fx < -1e-4
            || fy < -1e-4
            || fz < -1e-4
            || fx > self.dims[0] as f32 + 1e-4
            || fy > self.dims[1] as f32 + 1e-4
            || fz > self.dims[2] as f32 + 1e-4
        {
            return None;
        }
        let ix = (fx.floor() as isize).clamp(0, self.dims[0] as isize - 1) as usize;
        let iy = (fy.floor() as isize).clamp(0, self.dims[1] as isize - 1) as usize;
        let iz = (fz.floor() as isize).clamp(0, self.dims[2] as isize - 1) as usize;

        let bi = ix + self.dims[0] * (iy + self.dims[1] * iz);
        let start = self.bucket_offsets[bi] as usize;
        let end = self.bucket_offsets[bi + 1] as usize;
        let mut best: Option<(f64, SampleWeights)> = None;

        for &tid in &self.bucket_tets[start..end] {
            let [a, b, c, d] = self.tets[tid as usize];
            let p0 = Vec3::from_array(points[a as usize]);
            let p1 = Vec3::from_array(points[b as usize]);
            let p2 = Vec3::from_array(points[c as usize]);
            let p3 = Vec3::from_array(points[d as usize]);

            if let Some(w) = barycentric_tet(pos, p0, p1, p2, p3) {
                let min_w = w.into_iter().fold(f64::INFINITY, f64::min);
                if min_w >= -1e-5 {
                    let weights = SampleWeights::Tetrahedron([
                        (a as usize, w[0]),
                        (b as usize, w[1]),
                        (c as usize, w[2]),
                        (d as usize, w[3]),
                    ]);
                    if min_w >= 0.0 {
                        return Some(weights);
                    }
                    if best.as_ref().is_none_or(|(bw, _)| min_w > *bw) {
                        best = Some((min_w, weights));
                    }
                }
            }
        }
        best.map(|(_, w)| w)
    }
}

#[inline]
fn barycentric_tet(p: Vec3, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Option<[f64; 4]> {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = d - a;
    let det = v0.dot(v1.cross(v2)) as f64;
    if det.abs() < 1e-18 {
        return None;
    }
    let vp = p - a;
    let inv_det = 1.0 / det;
    let w1 = (vp.dot(v1.cross(v2)) as f64) * inv_det;
    let w2 = (v0.dot(vp.cross(v2)) as f64) * inv_det;
    let w3 = (v0.dot(v1.cross(vp)) as f64) * inv_det;
    let w0 = 1.0 - w1 - w2 - w3;
    Some([w0, w1, w2, w3])
}

impl<'a> SpatialSampler<'a> {
    pub(crate) fn new(ds: &'a DataSet) -> Result<Self, PipelineError> {
        match ds {
            DataSet::ImageData(img) => Ok(Self::Image(img)),
            DataSet::RectilinearGrid(rg) => Ok(Self::Rectilinear(rg)),
            DataSet::StructuredGrid(sg) => Ok(Self::Structured {
                grid: sg,
                accel: Arc::new(TetAccel::from_structured(sg)?),
            }),
            DataSet::UnstructuredGrid(ug) => Ok(Self::Unstructured {
                grid: ug,
                accel: Arc::new(TetAccel::from_unstructured(ug)?),
            }),
            _ => Err(PipelineError::ExecutionFailed(format!(
                "Spatial sampling is not supported on {}",
                ds.type_name()
            ))),
        }
    }

    pub(crate) fn from_arc(ds: &'a Arc<DataSet>) -> Result<Self, PipelineError> {
        match ds.as_ref() {
            DataSet::ImageData(img) => Ok(Self::Image(img)),
            DataSet::RectilinearGrid(rg) => Ok(Self::Rectilinear(rg)),
            DataSet::StructuredGrid(sg) => Ok(Self::Structured {
                grid: sg,
                accel: cached_tet_accel(ds, || TetAccel::from_structured(sg))?,
            }),
            DataSet::UnstructuredGrid(ug) => Ok(Self::Unstructured {
                grid: ug,
                accel: cached_tet_accel(ds, || TetAccel::from_unstructured(ug))?,
            }),
            _ => Err(PipelineError::ExecutionFailed(format!(
                "Spatial sampling is not supported on {}",
                ds.type_name()
            ))),
        }
    }

    pub(crate) fn field_data(&self) -> &'a FieldData {
        match self {
            Self::Image(img) => &img.point_data,
            Self::Rectilinear(rg) => &rg.point_data,
            Self::Structured { grid, .. } => &grid.point_data,
            Self::Unstructured { grid, .. } => &grid.point_data,
        }
    }

    /// Locates the sample weights `(point_index, weight)` at world position `pos`.
    pub(crate) fn sample_weights(&self, pos: Vec3) -> Option<SampleWeights> {
        if !pos.is_finite() {
            return None;
        }
        match self {
            Self::Image(img) => sample_image_weights(img, pos),
            Self::Rectilinear(rg) => sample_rectilinear_weights(rg, pos),
            Self::Structured { grid, accel } => accel.locate(&grid.points, pos),
            Self::Unstructured { grid, accel } => accel.locate(&grid.points, pos),
        }
    }

    /// Samples a 3D vector array at `pos`.
    pub(crate) fn sample_vec3(&self, array: &DataArray, pos: Vec3) -> Option<Vec3> {
        let weights = self.sample_weights(pos)?;
        Some(Self::sample_vec3_with_weights(array, &weights))
    }

    /// Samples a 3D vector array using precomputed [`SampleWeights`].
    #[inline]
    pub(crate) fn sample_vec3_with_weights(array: &DataArray, weights: &SampleWeights) -> Vec3 {
        let nc = array.num_components;
        let mut x = 0.0f64;
        let mut y = 0.0f64;
        let mut z = 0.0f64;
        if let paraviz_core::ArrayData::F32(vals) = &array.data {
            for &(idx, w) in weights.as_slice() {
                if w == 0.0 {
                    continue;
                }
                let base = idx * nc;
                x += vals[base] as f64 * w;
                if nc > 1 {
                    y += vals[base + 1] as f64 * w;
                }
                if nc > 2 {
                    z += vals[base + 2] as f64 * w;
                }
            }
        } else {
            for &(idx, w) in weights.as_slice() {
                if w == 0.0 {
                    continue;
                }
                let base = idx * nc;
                x += array.data.get_f64(base) * w;
                if nc > 1 {
                    y += array.data.get_f64(base + 1) * w;
                }
                if nc > 2 {
                    z += array.data.get_f64(base + 2) * w;
                }
            }
        }
        Vec3::new(x as f32, y as f32, z as f32)
    }
}

fn trilinear_weights(idx: [usize; 8], tx: f64, ty: f64, tz: f64) -> SampleWeights {
    let wx0 = 1.0 - tx;
    let wy0 = 1.0 - ty;
    let wz0 = 1.0 - tz;
    SampleWeights::Grid([
        (idx[0], wx0 * wy0 * wz0),
        (idx[1], tx * wy0 * wz0),
        (idx[2], wx0 * ty * wz0),
        (idx[3], tx * ty * wz0),
        (idx[4], wx0 * wy0 * tz),
        (idx[5], tx * wy0 * tz),
        (idx[6], wx0 * ty * tz),
        (idx[7], tx * ty * tz),
    ])
}

pub(crate) fn sample_image_axis(
    length: usize,
    origin: f64,
    spacing: f64,
    position: f32,
) -> Option<(usize, usize, f64)> {
    let displacement = position as f64 - origin;
    if length <= 1 {
        return (length == 1 && displacement.abs() <= 1e-5).then_some((0, 0, 0.0));
    }
    let fraction = displacement / spacing;
    let last = (length - 1) as f64;
    let eps = 1e-6;
    if fraction < -eps || fraction > last + eps {
        return None;
    }
    let fraction = fraction.clamp(0.0, last);
    let lo = (fraction as usize).min(length - 2);
    Some((lo, lo + 1, fraction - lo as f64))
}

fn sample_image_weights(img: &ImageData, pos: Vec3) -> Option<SampleWeights> {
    let [nx, ny, nz] = img.dimensions;
    let [ox, oy, oz] = img.origin;
    let [sx, sy, sz] = img.spacing;
    let (i0, i1, tx) = sample_image_axis(nx, ox, sx, pos.x)?;
    let (j0, j1, ty) = sample_image_axis(ny, oy, sy, pos.y)?;
    let (k0, k1, tz) = sample_image_axis(nz, oz, sz, pos.z)?;

    let idx = [
        img.point_index(i0, j0, k0),
        img.point_index(i1, j0, k0),
        img.point_index(i0, j1, k0),
        img.point_index(i1, j1, k0),
        img.point_index(i0, j0, k1),
        img.point_index(i1, j0, k1),
        img.point_index(i0, j1, k1),
        img.point_index(i1, j1, k1),
    ];
    Some(trilinear_weights(idx, tx, ty, tz))
}

fn find_rect_coord(coords: &[f32], val: f32) -> Option<(usize, usize, f64)> {
    if coords.is_empty() {
        return None;
    }
    if coords.len() == 1 {
        return ((val - coords[0]).abs() <= 1e-5).then_some((0, 0, 0.0));
    }
    let n = coords.len();
    let ascending = coords[n - 1] >= coords[0];
    let (cmin, cmax) = if ascending {
        (coords[0], coords[n - 1])
    } else {
        (coords[n - 1], coords[0])
    };
    let eps = 1e-5;
    if val < cmin - eps || val > cmax + eps {
        return None;
    }
    let v = val.clamp(cmin, cmax);
    let i0 = if ascending {
        let pos = coords.partition_point(|&c| c <= v);
        pos.saturating_sub(1).min(n - 2)
    } else {
        let pos = coords.partition_point(|&c| c >= v);
        pos.saturating_sub(1).min(n - 2)
    };
    let i1 = i0 + 1;
    let denom = (coords[i1] - coords[i0]) as f64;
    let t = if denom.abs() > 1e-12 {
        ((v - coords[i0]) as f64 / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Some((i0, i1, t))
}

fn sample_rectilinear_weights(rg: &RectilinearGrid, pos: Vec3) -> Option<SampleWeights> {
    let (i0, i1, tx) = find_rect_coord(&rg.x_coords, pos.x)?;
    let (j0, j1, ty) = find_rect_coord(&rg.y_coords, pos.y)?;
    let (k0, k1, tz) = find_rect_coord(&rg.z_coords, pos.z)?;
    let idx = [
        rg.point_index(i0, j0, k0),
        rg.point_index(i1, j0, k0),
        rg.point_index(i0, j1, k0),
        rg.point_index(i1, j1, k0),
        rg.point_index(i0, j0, k1),
        rg.point_index(i1, j0, k1),
        rg.point_index(i0, j1, k1),
        rg.point_index(i1, j1, k1),
    ];
    Some(trilinear_weights(idx, tx, ty, tz))
}

pub(crate) type EdgeVertex = (u64, [f32; 3], (usize, usize, f64));
pub(crate) type EdgeTri = [EdgeVertex; 3];
pub(crate) type EdgeDedupResult = (Vec<[f32; 3]>, Vec<(usize, usize, f64)>, Vec<[u32; 3]>);

/// Deduplicates vertices keyed by `u64` edge keys in deterministic order, returning
/// `(dedup_points, dedup_edges, tris)`.
pub(crate) fn deduplicate_edge_triangles(
    raw_tris: Vec<EdgeTri>,
    merge_vertices: bool,
) -> EdgeDedupResult {
    if !merge_vertices {
        let mut points = Vec::with_capacity(raw_tris.len() * 3);
        let mut edges = Vec::with_capacity(raw_tris.len() * 3);
        let mut tris = Vec::with_capacity(raw_tris.len());
        for tri in raw_tris {
            let base = points.len() as u32;
            for (_, p, e) in tri {
                points.push(p);
                edges.push(e);
            }
            tris.push([base, base + 1, base + 2]);
        }
        return (points, edges, tris);
    }

    let mut map: FxHashMap<u64, u32> = fx_map_with_capacity(raw_tris.len() * 2);
    let mut points = Vec::with_capacity(raw_tris.len() * 2);
    let mut edges = Vec::with_capacity(raw_tris.len() * 2);
    let mut tris = Vec::with_capacity(raw_tris.len());

    for tri in raw_tris {
        let mut out_idx = [0u32; 3];
        for (k, (key, p, e)) in tri.into_iter().enumerate() {
            let idx = *map.entry(key).or_insert_with(|| {
                let id = points.len() as u32;
                points.push(p);
                edges.push(e);
                id
            });
            out_idx[k] = idx;
        }
        if out_idx[0] != out_idx[1] && out_idx[1] != out_idx[2] && out_idx[2] != out_idx[0] {
            tris.push(out_idx);
        }
    }
    (points, edges, tris)
}
