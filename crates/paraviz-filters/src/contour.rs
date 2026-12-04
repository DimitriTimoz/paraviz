//! Isosurface extraction (`ContourFilter`) using parallel Marching Cubes (256-case lookup)
//! for structured grids and Marching Tetrahedra for unstructured grids.

use crate::util::{
    EdgeTri, GridPoints, canonical_edge_key, deduplicate_edge_triangles,
    interpolate_field_data_edges, merge_polydata,
};
use glam::Vec3;
use paraviz_core::{
    ArrayData, DataArray, DataSet, FieldData, Filter, PipelineError, PolyData, UnstructuredGrid,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

const CELL_TILE: usize = 1024;

/// Extracts isosurfaces (contour surfaces) at one or more scalar iso-values.
///
/// The result is a polygonal representation of the level sets of the selected
/// point field. Vertices can lie between input vertices, where the field crosses
/// an iso-value. For a geometric cut independent of a field, use
/// [`crate::SliceFilter`]. For selecting whole cells by value, use
/// [`crate::ThresholdFilter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContourFilter {
    /// Point-data array to contour. An empty name uses the active point scalars.
    pub field_name: String,
    /// Scalar values, in the field's units, at which to extract contours.
    pub iso_values: Vec<f64>,
    /// Computes point normals on the output for shading.
    pub compute_normals: bool,
    /// Reuses matching intersection vertices across neighboring cells.
    pub merge_vertices: bool,
}

impl Default for ContourFilter {
    fn default() -> Self {
        Self {
            field_name: String::new(),
            iso_values: vec![0.0],
            compute_normals: true,
            merge_vertices: true,
        }
    }
}

impl ContourFilter {
    /// Selects a field and contour values, with normal computation and vertex merging enabled.
    pub fn new(field_name: impl Into<String>, iso_values: Vec<f64>) -> Self {
        Self {
            field_name: field_name.into(),
            iso_values,
            compute_normals: true,
            merge_vertices: true,
        }
    }
}

impl Filter for ContourFilter {
    fn name(&self) -> &str {
        "ContourFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        self.apply_with_cancel(input, None)
    }

    fn apply_cancellable(
        &self,
        input: &DataSet,
        cancel: &AtomicBool,
    ) -> Result<DataSet, PipelineError> {
        self.apply_with_cancel(input, Some(cancel))
    }
}

impl ContourFilter {
    fn apply_with_cancel(
        &self,
        input: &DataSet,
        cancel: Option<&AtomicBool>,
    ) -> Result<DataSet, PipelineError> {
        check_cancelled(cancel)?;
        if self.iso_values.is_empty() {
            return Ok(DataSet::PolyData(PolyData::new()));
        }
        let pd = match input {
            DataSet::ImageData(img) => contour_structured(
                img.dimensions,
                GridPoints::Image(img),
                &img.point_data,
                &self.field_name,
                &self.iso_values,
                self.compute_normals,
                self.merge_vertices,
                cancel,
            )?,
            DataSet::RectilinearGrid(rg) => contour_structured(
                rg.dimensions(),
                GridPoints::Rectilinear(rg),
                &rg.point_data,
                &self.field_name,
                &self.iso_values,
                self.compute_normals,
                self.merge_vertices,
                cancel,
            )?,
            DataSet::StructuredGrid(sg) => contour_structured(
                sg.dimensions,
                GridPoints::from_structured(&sg.points, sg.dimensions),
                &sg.point_data,
                &self.field_name,
                &self.iso_values,
                self.compute_normals,
                self.merge_vertices,
                cancel,
            )?,
            DataSet::UnstructuredGrid(ug) => contour_unstructured(
                ug,
                &self.field_name,
                &self.iso_values,
                self.compute_normals,
                self.merge_vertices,
                cancel,
            )?,
            DataSet::MultiBlock(mb) => {
                let parts: Vec<PolyData> = mb
                    .blocks
                    .par_iter()
                    .map(|(_, block)| match self.apply_with_cancel(block, cancel)? {
                        DataSet::PolyData(pd) => Ok(pd),
                        _ => unreachable!(),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                merge_polydata(parts)
            }
            DataSet::PolyData(_) => {
                return Err(PipelineError::ExecutionFailed(
                    "ContourFilter requires a volumetric grid (ImageData, RectilinearGrid, StructuredGrid, or UnstructuredGrid)".into(),
                ));
            }
        };
        Ok(DataSet::PolyData(pd))
    }
}

fn resolve_scalar_array<'a>(
    point_data: &'a FieldData,
    field_name: &str,
) -> Result<&'a DataArray, PipelineError> {
    if field_name.is_empty() {
        point_data.active_scalars_array().ok_or_else(|| {
            PipelineError::ExecutionFailed("No active scalar array found for ContourFilter".into())
        })
    } else {
        point_data.get(field_name).ok_or_else(|| {
            PipelineError::ExecutionFailed(format!(
                "Scalar array '{field_name}' not found in point_data"
            ))
        })
    }
}

/// Computes `(t, p_interp)` along edge `(pa, pb)` where `va` and `vb` straddle `iso`.
#[inline]
pub(crate) fn interp_edge_pos(
    pa: [f32; 3],
    pb: [f32; 3],
    va: f64,
    vb: f64,
    iso: f64,
) -> (f64, [f32; 3]) {
    let denom = vb - va;
    let t = if denom.abs() > 1e-12 {
        ((iso - va) / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let tf = t as f32;
    let p = [
        pa[0] + (pb[0] - pa[0]) * tf,
        pa[1] + (pb[1] - pa[1]) * tf,
        pa[2] + (pb[2] - pa[2]) * tf,
    ];
    (t, p)
}

/// Computes `(t, p_interp)` along edge `(ia, ib)` where `va` and `vb` straddle `iso`.
#[inline]
pub(crate) fn interp_edge(
    pts: &[[f32; 3]],
    ia: usize,
    ib: usize,
    va: f64,
    vb: f64,
    iso: f64,
) -> (f64, [f32; 3]) {
    interp_edge_pos(pts[ia], pts[ib], va, vb, iso)
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), PipelineError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err(PipelineError::Cancelled)
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn contour_structured(
    dims: [usize; 3],
    points: GridPoints<'_>,
    point_data: &FieldData,
    field_name: &str,
    iso_values: &[f64],
    compute_normals: bool,
    merge_vertices: bool,
    cancel: Option<&AtomicBool>,
) -> Result<PolyData, PipelineError> {
    let arr = resolve_scalar_array(point_data, field_name)?;
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 2 {
        return Ok(PolyData::new());
    }

    let n_pts = dims.into_iter().try_fold(1usize, usize::checked_mul);
    let Some(n_pts) = n_pts.filter(|&count| {
        points.len() == count
            && point_data.arrays().iter().all(|array| {
                array.num_components > 0 && array.num_tuples() >= count
            })
    }) else {
        return Err(PipelineError::ExecutionFailed(
            "Contour grid dimensions and point fields are inconsistent".into(),
        ));
    };
    let magnitudes = match (&arr.data, arr.num_components) {
        (ArrayData::F32(_) | ArrayData::F64(_), 1) => Vec::new(),
        _ => (0..n_pts)
            .into_par_iter()
            .map(|i| arr.get_magnitude(i))
            .collect(),
    };
    let mut iso_parts = Vec::with_capacity(iso_values.len());
    for &iso in iso_values {
        check_cancelled(cancel)?;
        let pd = match (&arr.data, arr.num_components) {
            (ArrayData::F32(values), 1) => contour_grid(
                dims,
                points,
                point_data,
                values,
                iso,
                merge_vertices,
                cancel,
            )?,
            (ArrayData::F64(values), 1) => contour_grid(
                dims,
                points,
                point_data,
                values,
                iso,
                merge_vertices,
                cancel,
            )?,
            _ => contour_grid(
                dims,
                points,
                point_data,
                &magnitudes,
                iso,
                merge_vertices,
                cancel,
            )?,
        };
        iso_parts.push(pd);
    }

    let mut out = merge_polydata(iso_parts);
    if compute_normals && !out.polys.is_empty() {
        out.compute_normals();
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn contour_grid<T: Copy + Into<f64> + Sync>(
    [nx, ny, nz]: [usize; 3],
    points: GridPoints<'_>,
    point_data: &FieldData,
    scalars: &[T],
    iso: f64,
    merge_vertices: bool,
    cancel: Option<&AtomicBool>,
) -> Result<PolyData, PipelineError> {
    let plane = nx * ny;
    let edge_strides = [1, nx, plane];
    // An edge is identified by its lower endpoint within the slab and its axis.
    // The low bit preserves the interpolation direction of the marching cubes table.
    let edge = |i, j, k, axis, reverse| {
        2 * (3 * (i + nx * j + plane * k) + axis) + usize::from(reverse)
    };
    let edge_offsets = [
        edge(0, 0, 0, 0, false),
        edge(1, 0, 0, 1, false),
        edge(0, 1, 0, 0, true),
        edge(0, 0, 0, 1, true),
        edge(0, 0, 1, 0, false),
        edge(1, 0, 1, 1, false),
        edge(0, 1, 1, 0, true),
        edge(0, 0, 1, 1, true),
        edge(0, 0, 0, 2, false),
        edge(1, 0, 0, 2, false),
        edge(1, 1, 0, 2, false),
        edge(0, 1, 0, 2, false),
    ];
    let edge_offsets_u32 = edge_offsets.map(|e| e as u32);
    let slabs: Vec<Vec<[u32; 3]>> = (0..nz - 1)
        .into_par_iter()
        .map(|k| {
            let classify = |index: usize| usize::from(scalars[index].into() < iso);
            let mut triangles = Vec::new();
            for j in 0..ny - 1 {
                if check_cancelled(cancel).is_err() {
                    break;
                }
                let row = j * nx;
                let start = k * plane + row;
                let corners = |i| {
                    let i = start + i;
                    classify(i)
                        | (classify(i + nx) << 3)
                        | (classify(i + plane) << 4)
                        | (classify(i + plane + nx) << 7)
                };
                let mut left = corners(0);
                for i in 0..nx - 1 {
                    let right = corners(i + 1);
                    let case = left | ((right & 0x11) << 1) | ((right & 0x88) >> 1);
                    left = right;
                    if case == 0 || case == 255 {
                        continue;
                    }
                    let base = ((row + i) * 6) as u32;
                    for tri in TRI_TABLE[case]
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .take_while(|tri| tri[0] >= 0)
                    {
                        triangles.push([
                            base + edge_offsets_u32[tri[0] as usize],
                            base + edge_offsets_u32[tri[1] as usize],
                            base + edge_offsets_u32[tri[2] as usize],
                        ]);
                    }
                }
            }
            triangles
        })
        .collect();
    check_cancelled(cancel)?;

    let mut out = PolyData::new();
    let mut edges = Vec::new();
    let triangle_count: usize = slabs.iter().map(Vec::len).sum();
    if triangle_count != 0 {
        out.polys.reserve_exact_triangles(triangle_count);
        let est_verts = if merge_vertices {
            triangle_count / 2 + 64
        } else {
            triangle_count * 3
        };
        out.points.reserve(est_verts);
        edges.reserve(est_verts);
        // Only two adjacent planes can share vertices with the current slab.
        let plane_edges = plane * 3;
        let cache_len = if merge_vertices { plane_edges } else { 0 };
        let mut lower = vec![u32::MAX; cache_len];
        let mut upper = vec![u32::MAX; cache_len];
        let image_geom = match points {
            GridPoints::Image(img) => Some((img.origin, img.spacing)),
            _ => None,
        };
        for (k, triangles) in slabs.into_iter().enumerate() {
            check_cancelled(cancel)?;
            let start = k * plane;
            for triangle in triangles {
                let mut indices = [0u32; 3];
                for (index, edge_u32) in indices.iter_mut().zip(triangle) {
                    let edge = edge_u32 as usize;
                    let key = edge / 2;
                    let cached = if !merge_vertices {
                        None
                    } else if key < plane_edges {
                        Some(&mut lower[key])
                    } else {
                        Some(&mut upper[key - plane_edges])
                    };
                    if let Some(&mut value) = cached
                        && value != u32::MAX
                    {
                        *index = value;
                        continue;
                    }
                    let cell_pt = key / 3;
                    let axis = key % 3;
                    let low = start + cell_pt;
                    let high = low + edge_strides[axis];
                    let (a, b) = if edge.is_multiple_of(2) {
                        (low, high)
                    } else {
                        (high, low)
                    };
                    let (pa, pb) = if let Some((origin, spacing)) = image_geom {
                        let k_low = k + usize::from(cell_pt >= plane);
                        let rem = if cell_pt >= plane { cell_pt - plane } else { cell_pt };
                        let j_low = rem / nx;
                        let i_low = rem % nx;
                        let p_low = [
                            (origin[0] + i_low as f64 * spacing[0]) as f32,
                            (origin[1] + j_low as f64 * spacing[1]) as f32,
                            (origin[2] + k_low as f64 * spacing[2]) as f32,
                        ];
                        let mut p_high = p_low;
                        p_high[axis] = match axis {
                            0 => (origin[0] + (i_low + 1) as f64 * spacing[0]) as f32,
                            1 => (origin[1] + (j_low + 1) as f64 * spacing[1]) as f32,
                            _ => (origin[2] + (k_low + 1) as f64 * spacing[2]) as f32,
                        };
                        if edge.is_multiple_of(2) {
                            (p_low, p_high)
                        } else {
                            (p_high, p_low)
                        }
                    } else {
                        (points.at_linear(a), points.at_linear(b))
                    };
                    let (t, position) = interp_edge_pos(
                        pa,
                        pb,
                        scalars[a].into(),
                        scalars[b].into(),
                        iso,
                    );
                    *index = u32::try_from(out.points.len())
                        .ok()
                        .filter(|&id| id != u32::MAX)
                        .ok_or_else(|| {
                            PipelineError::ExecutionFailed(
                                "Contour exceeds the 32-bit mesh index limit".into(),
                            )
                        })?;
                    if let Some(slot) = cached {
                        *slot = *index;
                    }
                    out.points.push(position);
                    edges.push((a, b, t));
                }
                out.polys.push_triangle(indices);
            }
            if merge_vertices {
                std::mem::swap(&mut lower, &mut upper);
                upper.fill(u32::MAX);
            }
        }
    }
    out.point_data = interpolate_field_data_edges(point_data, &edges);
    Ok(out)
}

fn contour_unstructured(
    ug: &UnstructuredGrid,
    field_name: &str,
    iso_values: &[f64],
    compute_normals: bool,
    merge_vertices: bool,
    cancel: Option<&AtomicBool>,
) -> Result<PolyData, PipelineError> {
    let arr = resolve_scalar_array(&ug.point_data, field_name)?;
    let scalars: Vec<f64> = (0..ug.num_points()).map(|i| arr.get_magnitude(i)).collect();
    let n_cells = ug.num_cells();

    let mut iso_parts = Vec::with_capacity(iso_values.len());
    for &iso in iso_values {
        check_cancelled(cancel)?;
        let tiles: Vec<Vec<EdgeTri>> = (0..n_cells.div_ceil(CELL_TILE))
            .into_par_iter()
            .map(|tile| {
                let mut local = Vec::new();
                if check_cancelled(cancel).is_err() {
                    return local;
                }
                let start = tile * CELL_TILE;
                for cell_idx in start..(start + CELL_TILE).min(n_cells) {
                    let ct = ug.cell_types[cell_idx];
                    let cpts = ug.cell_points(cell_idx);
                    for tet in ct.tetrahedra() {
                        let t_verts = [
                            cpts[tet[0]] as usize,
                            cpts[tet[1]] as usize,
                            cpts[tet[2]] as usize,
                            cpts[tet[3]] as usize,
                        ];
                        let t_vals = [
                            scalars[t_verts[0]],
                            scalars[t_verts[1]],
                            scalars[t_verts[2]],
                            scalars[t_verts[3]],
                        ];
                        contour_tetrahedron(&ug.points, t_verts, t_vals, iso, &mut local);
                    }
                }
                local
            })
            .collect();
        check_cancelled(cancel)?;
        let raw_tris = tiles.into_iter().flatten().collect();

        let (pts, edges, tris) = deduplicate_edge_triangles(raw_tris, merge_vertices);
        let pdata = interpolate_field_data_edges(&ug.point_data, &edges);
        let mut pd = PolyData::from_triangles(pts, tris);
        pd.point_data = pdata;
        iso_parts.push(pd);
    }

    let mut out = merge_polydata(iso_parts);
    if compute_normals && !out.polys.is_empty() {
        out.compute_normals();
    }
    Ok(out)
}

/// Evaluates Marching Tetrahedra for a single tetrahedron, ensuring consistent outward orientation.
pub(crate) fn contour_tetrahedron(
    points: &[[f32; 3]],
    verts: [usize; 4],
    vals: [f64; 4],
    iso: f64,
    out: &mut Vec<EdgeTri>,
) {
    let tet_pts = [
        points[verts[0]],
        points[verts[1]],
        points[verts[2]],
        points[verts[3]],
    ];
    contour_tetrahedron_pts(tet_pts, verts, vals, iso, out);
}

/// Evaluates Marching Tetrahedra using pre-fetched corner coordinates `tet_pts` and global indices `verts`.
pub(crate) fn contour_tetrahedron_pts(
    tet_pts: [[f32; 3]; 4],
    verts: [usize; 4],
    vals: [f64; 4],
    iso: f64,
    out: &mut Vec<EdgeTri>,
) {
    let mut case = 0usize;
    for (b, &v) in vals.iter().enumerate() {
        if v < iso {
            case |= 1 << b;
        }
    }
    if case == 0 || case == 15 {
        return;
    }

    // Check tet geometric orientation so normals are consistent across arbitrary tet decompositions.
    let p0 = Vec3::from_array(tet_pts[0]);
    let p1 = Vec3::from_array(tet_pts[1]);
    let p2 = Vec3::from_array(tet_pts[2]);
    let p3 = Vec3::from_array(tet_pts[3]);
    let flip_winding = (p1 - p0).cross(p2 - p0).dot(p3 - p0) < 0.0;

    let edge_sample = |a: usize, b: usize| -> (u64, [f32; 3], (usize, usize, f64)) {
        let ia = verts[a];
        let ib = verts[b];
        let (t, pos) = interp_edge_pos(tet_pts[a], tet_pts[b], vals[a], vals[b], iso);
        let key = canonical_edge_key(ia as u32, ib as u32);
        (key, pos, (ia, ib, t))
    };

    let mut push_tri = |a: (usize, usize), b: (usize, usize), c: (usize, usize)| {
        let sa = edge_sample(a.0, a.1);
        let sb = edge_sample(b.0, b.1);
        let sc = edge_sample(c.0, c.1);
        if flip_winding {
            out.push([sa, sc, sb]);
        } else {
            out.push([sa, sb, sc]);
        }
    };

    match case {
        1 => push_tri((0, 1), (0, 2), (0, 3)),
        14 => push_tri((0, 1), (0, 3), (0, 2)),
        2 => push_tri((0, 1), (1, 3), (1, 2)),
        13 => push_tri((0, 1), (1, 2), (1, 3)),
        4 => push_tri((0, 2), (1, 2), (2, 3)),
        11 => push_tri((0, 2), (2, 3), (1, 2)),
        8 => push_tri((0, 3), (2, 3), (1, 3)),
        7 => push_tri((0, 3), (1, 3), (2, 3)),
        3 => {
            push_tri((0, 2), (1, 3), (1, 2));
            push_tri((0, 2), (0, 3), (1, 3));
        }
        12 => {
            push_tri((0, 2), (1, 2), (1, 3));
            push_tri((0, 2), (1, 3), (0, 3));
        }
        5 => {
            push_tri((0, 1), (1, 2), (2, 3));
            push_tri((0, 1), (2, 3), (0, 3));
        }
        10 => {
            push_tri((0, 1), (2, 3), (1, 2));
            push_tri((0, 1), (0, 3), (2, 3));
        }
        6 => {
            push_tri((0, 1), (2, 3), (0, 2));
            push_tri((0, 1), (1, 3), (2, 3));
        }
        9 => {
            push_tri((0, 1), (0, 2), (2, 3));
            push_tri((0, 1), (2, 3), (1, 3));
        }
        _ => {}
    }
}

/// Complete 256-entry Marching Cubes edge intersection bitmask table (Paul Bourke).
#[cfg(test)]
const EDGE_TABLE: [u16; 256] = [
    0x0, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
    0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    0x190, 0x99, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
    0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
    0x230, 0x339, 0x33, 0x13a, 0x636, 0x73f, 0x435, 0x53c,
    0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
    0x3a0, 0x2a9, 0x1a3, 0xaa, 0x7a6, 0x6af, 0x5a5, 0x4ac,
    0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
    0x460, 0x569, 0x663, 0x76a, 0x66, 0x16f, 0x265, 0x36c,
    0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
    0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0xff, 0x3f5, 0x2fc,
    0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
    0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55, 0x15c,
    0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
    0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc,
    0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
    0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc,
    0xcc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
    0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c,
    0x15c, 0x55, 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
    0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
    0x2fc, 0x3f5, 0xff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
    0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c,
    0x36c, 0x265, 0x16f, 0x66, 0x76a, 0x663, 0x569, 0x460,
    0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac,
    0x4ac, 0x5a5, 0x6af, 0x7a6, 0xaa, 0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
    0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33, 0x339, 0x230,
    0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c,
    0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x99, 0x190,
    0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c,
    0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x0,
];

/// Complete 256-case Marching Cubes triangle edge table (Paul Bourke).
#[rustfmt::skip]
pub(crate) const TRI_TABLE: [[i8; 16]; 256] = [
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1],
    [3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1],
    [3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1],
    [3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1],
    [9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
    [2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1],
    [8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
    [4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1],
    [3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1],
    [1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1],
    [4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1],
    [4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
    [5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1],
    [2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1],
    [9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
    [0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
    [2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1],
    [10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1],
    [5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1],
    [5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1],
    [9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1],
    [1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1],
    [10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1],
    [8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1],
    [2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1],
    [7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1],
    [2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1],
    [11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1],
    [5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1],
    [11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1],
    [11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1],
    [9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1],
    [2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1],
    [6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1],
    [3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1],
    [6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
    [10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1],
    [6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1],
    [8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1],
    [7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1],
    [3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1],
    [0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1],
    [9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1],
    [8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1],
    [5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1],
    [0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1],
    [6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1],
    [10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1],
    [10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1],
    [8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1],
    [1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1],
    [0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1],
    [10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1],
    [3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1],
    [6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1],
    [9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1],
    [8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1],
    [3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1],
    [6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1],
    [0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1],
    [10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1],
    [10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1],
    [2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1],
    [7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1],
    [7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1],
    [2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1],
    [1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1],
    [11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1],
    [8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1],
    [0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1],
    [7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
    [10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
    [2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
    [6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1],
    [7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1],
    [2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1],
    [10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1],
    [10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1],
    [0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1],
    [7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1],
    [6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1],
    [8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1],
    [9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1],
    [6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1],
    [4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1],
    [10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1],
    [8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1],
    [0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1],
    [1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1],
    [8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1],
    [10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1],
    [4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1],
    [10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
    [11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1],
    [9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
    [6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1],
    [7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1],
    [3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1],
    [7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1],
    [3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1],
    [6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1],
    [9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1],
    [1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1],
    [4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1],
    [7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1],
    [6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1],
    [3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1],
    [0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1],
    [6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1],
    [0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1],
    [11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1],
    [6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1],
    [5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1],
    [9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1],
    [1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1],
    [1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1],
    [10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1],
    [0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1],
    [5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1],
    [10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1],
    [11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1],
    [9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1],
    [7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1],
    [2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1],
    [8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1],
    [9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1],
    [9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1],
    [1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1],
    [9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1],
    [5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1],
    [0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1],
    [10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1],
    [2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1],
    [0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1],
    [0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1],
    [9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1],
    [5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1],
    [3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1],
    [5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1],
    [8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1],
    [9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1],
    [1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1],
    [3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1],
    [4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1],
    [9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1],
    [11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1],
    [11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1],
    [2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1],
    [9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1],
    [3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1],
    [1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1],
    [4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1],
    [3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1],
    [0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1],
    [1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_contour_welds_edges_across_slabs() {
        let dims = [4, 5, 6];
        for axis in 0..3 {
            let mut image = paraviz_core::ImageData::new(dims, [0.0; 3], [1.0; 3]);
            let stride = dims[..axis].iter().product::<usize>();
            let field = (0..image.num_points())
                .map(|index| (index / stride % dims[axis]) as f64)
                .collect();
            image
                .point_data
                .add_array(DataArray::new("axis", 1, ArrayData::F64(field)));
            let input = DataSet::ImageData(image);
            let mut filter = ContourFilter::new("axis", vec![1.25]);
            filter.compute_normals = false;
            let [u, v] = [dims[(axis + 1) % 3], dims[(axis + 2) % 3]];
            for merge in [true, false] {
                filter.merge_vertices = merge;
                let DataSet::PolyData(output) = filter.apply(&input).unwrap() else {
                    unreachable!();
                };
                assert_eq!(output.polys.len(), 2 * (u - 1) * (v - 1));
                assert_eq!(
                    output.points.len(),
                    if merge { u * v } else { 3 * output.polys.len() }
                );
                assert!(output.points.iter().all(|point| point[axis] == 1.25));
                assert!(
                    (0..output.points.len()).all(|i| output
                        .point_data
                        .get("axis")
                        .unwrap()
                        .get_scalar(i)
                        == 1.25)
                );
                assert!(
                    output
                        .polys
                        .iter()
                        .flatten()
                        .all(|&id| (id as usize) < output.points.len())
                );
            }
        }
    }

    #[test]
    fn marching_cubes_tables_are_consistent() {
        for case in 0..256 {
            let mask = EDGE_TABLE[case];
            let row = &TRI_TABLE[case];
            let mut len = 0usize;
            let mut used_mask = 0u16;
            while len < 16 && row[len] != -1 {
                let e = row[len];
                assert!((0..12).contains(&e), "invalid edge {e} in case {case}");
                used_mask |= 1 << (e as u16);
                len += 1;
            }
            assert_eq!(len % 3, 0, "non-triangle count in case {case}");
            assert_eq!(
                used_mask, mask,
                "edge mask mismatch in case {case}: used {used_mask:#x} vs table {mask:#x}"
            );
        }
    }
}
