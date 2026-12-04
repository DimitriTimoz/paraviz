//! Arbitrary plane slicing filter (`SliceFilter`, equivalent to `vtkCutter`).

use crate::contour::{contour_tetrahedron, contour_tetrahedron_pts, interp_edge};
use crate::util::{
    canonical_edge_key, compact_polydata_points, deduplicate_edge_triangles,
    interpolate_field_data_edges, merge_polydata, EdgeTri, FxHashMap, GridPoints,
};
use glam::Vec3;
use paraviz_core::{
    CellType, DataSet, FieldData, Filter, PipelineError, PolyData, UnstructuredGrid,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Intersects a dataset with one or more parallel planes.
///
/// For volumetric inputs a smooth cut yields a polygonal cross-section with
/// interpolated point attributes. Slicing polygonal surfaces yields line
/// segments. A crinkle cut keeps faces of whole intersected cells instead.
/// Use [`crate::ClipFilter`] to retain the geometry on one side of a boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceFilter {
    /// Point on the base plane in world coordinates.
    pub origin: [f32; 3],
    /// Plane normal. It is normalized before evaluating offsets.
    pub normal: [f32; 3],
    /// Extract faces of intersected cells instead of interpolating the section.
    pub crinkle: bool,
    /// Signed world-space distances along the unit normal for the output cuts.
    /// The default `[0.0]` slices through the base plane. An empty list yields
    /// empty output.
    #[serde(default = "default_offsets")]
    pub offsets: Vec<f32>,
}

fn default_offsets() -> Vec<f32> {
    vec![0.0]
}

impl Default for SliceFilter {
    fn default() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            crinkle: false,
            offsets: default_offsets(),
        }
    }
}

impl SliceFilter {
    pub fn new(origin: [f32; 3], normal: [f32; 3]) -> Self {
        Self {
            origin,
            normal,
            ..Self::default()
        }
    }
}

impl Filter for SliceFilter {
    fn name(&self) -> &str {
        "SliceFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        let normal = Vec3::from_array(self.normal).normalize_or(Vec3::Z);
        let origin = Vec3::from_array(self.origin);
        let output = match self.offsets.as_slice() {
            [offset] => self.cut(input, origin + normal * *offset, normal),
            offsets => {
                let parts = offsets
                    .iter()
                    .map(|&offset| self.cut(input, origin + normal * offset, normal))
                    .collect();
                merge_polydata(parts)
            }
        };
        Ok(DataSet::PolyData(output))
    }
}

impl SliceFilter {
    fn cut(&self, input: &DataSet, origin: Vec3, normal: Vec3) -> PolyData {
        match input {
            DataSet::ImageData(img) => slice_structured(
                img.dimensions,
                GridPoints::Image(img),
                &img.point_data,
                &img.cell_data,
                CellType::Voxel,
                origin,
                normal,
                self.crinkle,
            ),
            DataSet::RectilinearGrid(rg) => slice_structured(
                rg.dimensions(),
                GridPoints::Rectilinear(rg),
                &rg.point_data,
                &rg.cell_data,
                CellType::Voxel,
                origin,
                normal,
                self.crinkle,
            ),
            DataSet::StructuredGrid(sg) => slice_structured(
                sg.dimensions,
                GridPoints::from_structured(&sg.points, sg.dimensions),
                &sg.point_data,
                &sg.cell_data,
                CellType::Hexahedron,
                origin,
                normal,
                self.crinkle,
            ),
            DataSet::UnstructuredGrid(ug) => slice_unstructured(ug, origin, normal, self.crinkle),
            DataSet::PolyData(pd) => slice_polydata(pd, origin, normal, self.crinkle),
            DataSet::MultiBlock(mb) => {
                let parts: Vec<PolyData> = mb
                    .blocks
                    .par_iter()
                    .map(|(_, block)| self.cut(block, origin, normal))
                    .collect();
                merge_polydata(parts)
            }
        }
    }
}

#[inline]
fn signed_dists(points: &[[f32; 3]], origin: Vec3, normal: Vec3) -> Vec<f64> {
    points
        .par_iter()
        .map(|&p| (Vec3::from_array(p) - origin).dot(normal) as f64)
        .collect()
}

fn grid_signed_dists(points: GridPoints<'_>, origin: Vec3, normal: Vec3) -> Vec<f64> {
    match points {
        GridPoints::Explicit { points, .. } => signed_dists(points, origin, normal),
        GridPoints::Image(img) => {
            let [nx, ny, nz] = img.dimensions;
            (0..(nx * ny * nz))
                .into_par_iter()
                .map(|idx| {
                    let i = idx % nx;
                    let rem = idx / nx;
                    let j = rem % ny;
                    let k = rem / ny;
                    let p = img.point_coords(i, j, k);
                    (Vec3::from_array(p) - origin).dot(normal) as f64
                })
                .collect()
        }
        GridPoints::Rectilinear(rg) => {
            let [nx, ny, nz] = rg.dimensions();
            (0..(nx * ny * nz))
                .into_par_iter()
                .map(|idx| {
                    let i = idx % nx;
                    let rem = idx / nx;
                    let j = rem % ny;
                    let k = rem / ny;
                    let p = rg.point_coords(i, j, k);
                    (Vec3::from_array(p) - origin).dot(normal) as f64
                })
                .collect()
        }
    }
}

/// Extracts the exact grid plane for axis-aligned slice normals (x/y/z).
/// Returns `None` when the plane is not aligned with a grid plane.
fn axis_aligned_slice(
    dims: [usize; 3],
    points: GridPoints<'_>,
    point_data: &FieldData,
    origin: Vec3,
    normal: Vec3,
) -> Option<PolyData> {
    let [nx, ny, nz] = dims;
    let n = normal.normalize_or(Vec3::Z);
    let ax = if n.x.abs() > 0.999 {
        0usize
    } else if n.y.abs() > 0.999 {
        1
    } else if n.z.abs() > 0.999 {
        2
    } else {
        return None;
    };
    let nax = [nx, ny, nz][ax];
    if nax < 2 {
        return None;
    }
    let o = [origin.x, origin.y, origin.z][ax];
    let coord = |i: usize| -> f32 {
        let p = match ax {
            0 => points.at_ijk(i, 0, 0),
            1 => points.at_ijk(0, i, 0),
            _ => points.at_ijk(0, 0, i),
        };
        p[ax]
    };
    let mut best = 0usize;
    let mut best_d = f32::MAX;
    for i in 0..nax {
        let d = (coord(i) - o).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    let span = (coord(nax - 1) - coord(0)).abs().max(1.0);
    if best_d > 1e-4 * span {
        return None;
    }
    let (u, v) = match ax {
        0 => (ny, nz),
        1 => (nx, nz),
        _ => (nx, ny),
    };
    let src = |uu: usize, vv: usize| -> (usize, usize, usize) {
        match ax {
            0 => (best, uu, vv),
            1 => (uu, best, vv),
            _ => (uu, vv, best),
        }
    };
    let mut out_points = Vec::with_capacity(u * v);
    let mut src_indices = Vec::with_capacity(u * v);
    for vv in 0..v {
        for uu in 0..u {
            let (i, j, k) = src(uu, vv);
            out_points.push(points.at_ijk(i, j, k));
            src_indices.push(i + nx * (j + ny * k));
        }
    }
    let mut polys = paraviz_core::CellList::new();
    polys.reserve_exact_triangles((u - 1) * (v - 1) * 2);
    for vv in 0..v.saturating_sub(1) {
        for uu in 0..u.saturating_sub(1) {
            let a = (vv * u + uu) as u32;
            let b = (vv * u + uu + 1) as u32;
            let c = ((vv + 1) * u + uu + 1) as u32;
            let d = ((vv + 1) * u + uu) as u32;
            polys.push_triangle([a, b, c]);
            polys.push_triangle([a, c, d]);
        }
    }
    let pdata = if point_data.is_empty() {
        FieldData::new()
    } else {
        point_data.gather(&src_indices)
    };
    Some(PolyData {
        points: out_points,
        polys,
        point_data: pdata,
        ..Default::default()
    })
}

#[allow(clippy::too_many_arguments)]
fn slice_structured(
    dims: [usize; 3],
    points: GridPoints<'_>,
    point_data: &FieldData,
    cell_data: &FieldData,
    cell_type: CellType,
    origin: Vec3,
    normal: Vec3,
    crinkle: bool,
) -> PolyData {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 2 || points.is_empty() {
        return PolyData::new();
    }
    // Axis-aligned planes on structured grids take the exact grid-plane fast
    // path (matches vtkCutter on ImageData: a clean triangulated grid slice,
    // no interpolated cut points, no generated normals).
    if !crinkle
        && let Some(pd) = axis_aligned_slice(dims, points, point_data, origin, normal)
    {
        return pd;
    }
    let cx = nx - 1;
    let cy = ny - 1;
    let cz = nz - 1;

    if !crinkle
        && let GridPoints::Image(img) = points
    {
        let ox = img.origin[0];
        let oy = img.origin[1];
        let oz = img.origin[2];
        let sx = img.spacing[0];
        let sy = img.spacing[1];
        let sz = img.spacing[2];
        let nx_d = normal.x as f64;
        let ny_d = normal.y as f64;
        let nz_d = normal.z as f64;
        let d_origin = (ox - origin.x as f64) * nx_d
            + (oy - origin.y as f64) * ny_d
            + (oz - origin.z as f64) * nz_d;
        let dx = sx * nx_d;
        let dy = sy * ny_d;
        let dz = sz * nz_d;
        let slack = (dx.abs() + dy.abs() + dz.abs()) * 1.001 + 1e-4;
        let plane = nx * ny;
        let edge_strides = [1, nx, plane];
        let edge = |i, j, k, axis, reverse| {
            2 * (3 * (i + nx * j + plane * k) + axis) + usize::from(reverse)
        };
        let edge_offsets_u32 = [
            edge(0, 0, 0, 0, false) as u32,
            edge(1, 0, 0, 1, false) as u32,
            edge(0, 1, 0, 0, true) as u32,
            edge(0, 0, 0, 1, true) as u32,
            edge(0, 0, 1, 0, false) as u32,
            edge(1, 0, 1, 1, false) as u32,
            edge(0, 1, 1, 0, true) as u32,
            edge(0, 0, 1, 1, true) as u32,
            edge(0, 0, 0, 2, false) as u32,
            edge(1, 0, 0, 2, false) as u32,
            edge(1, 1, 0, 2, false) as u32,
            edge(0, 1, 0, 2, false) as u32,
        ];

        let slabs: Vec<Vec<[u32; 3]>> = (0..cz)
            .into_par_iter()
            .map(|k| {
                let mut triangles = Vec::new();
                let dk = d_origin + k as f64 * dz;
                for j in 0..cy {
                    let djk = dk + j as f64 * dy;
                    let c00 = djk;
                    let c01 = djk + dy;
                    let c10 = djk + dz;
                    let c11 = djk + dy + dz;
                    let row_base_min = c00.min(c01).min(c10).min(c11);
                    let row_base_max = c00.max(c01).max(c10).max(c11);

                    let (i_start, i_end) = if dx.abs() < 1e-15 {
                        if row_base_max + slack < 0.0 || row_base_min - slack > 0.0 {
                            continue;
                        }
                        (0, cx)
                    } else {
                        let inv_dx = 1.0 / dx;
                        let (lo_t, hi_t) = if dx > 0.0 {
                            (
                                (-row_base_max - slack - dx) * inv_dx,
                                (-row_base_min + slack) * inv_dx,
                            )
                        } else {
                            (
                                (-row_base_min + slack - dx) * inv_dx,
                                (-row_base_max - slack) * inv_dx,
                            )
                        };
                        let s = (lo_t.floor() as isize).max(0) as usize;
                        let e = ((hi_t.ceil() as isize) + 1).min(cx as isize).max(0) as usize;
                        if s >= e {
                            continue;
                        }
                        (s, e)
                    };

                    let row = j * nx;
                    let mut left = {
                        let d00 = djk + i_start as f64 * dx;
                        usize::from(d00 < 0.0)
                            | (usize::from(d00 + dy < 0.0) << 3)
                            | (usize::from(d00 + dz < 0.0) << 4)
                            | (usize::from(d00 + dy + dz < 0.0) << 7)
                    };
                    for i in i_start..i_end {
                        let d10 = djk + (i + 1) as f64 * dx;
                        let right = usize::from(d10 < 0.0)
                            | (usize::from(d10 + dy < 0.0) << 3)
                            | (usize::from(d10 + dz < 0.0) << 4)
                            | (usize::from(d10 + dy + dz < 0.0) << 7);
                        let case = left | ((right & 0x11) << 1) | ((right & 0x88) >> 1);
                        left = right;
                        if case == 0 || case == 255 {
                            continue;
                        }
                        let base = ((row + i) * 6) as u32;
                        for tri in crate::contour::TRI_TABLE[case]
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

        let triangle_count: usize = slabs.iter().map(Vec::len).sum();
        if triangle_count == 0 {
            return PolyData::new();
        }
        let mut out = PolyData::new();
        out.polys.reserve_exact_triangles(triangle_count);
        let est_verts = triangle_count / 2 + 64;
        out.points.reserve(est_verts);
        let mut edges = Vec::with_capacity(est_verts);
        let plane_edges = plane * 3;
        let mut lower = vec![u32::MAX; plane_edges];
        let mut upper = vec![u32::MAX; plane_edges];

        for (k, triangles) in slabs.into_iter().enumerate() {
            let start = k * plane;
            for triangle in triangles {
                let mut indices = [0u32; 3];
                for (index, edge_u32) in indices.iter_mut().zip(triangle) {
                    let edge = edge_u32 as usize;
                    let key = edge / 2;
                    let slot = if key < plane_edges {
                        &mut lower[key]
                    } else {
                        &mut upper[key - plane_edges]
                    };
                    if *slot != u32::MAX {
                        *index = *slot;
                        continue;
                    }
                    let cell_pt = key / 3;
                    let axis = key % 3;
                    let low = start + cell_pt;
                    let high = low + edge_strides[axis];
                    let k_low = k + usize::from(cell_pt >= plane);
                    let rem = if cell_pt >= plane {
                        cell_pt - plane
                    } else {
                        cell_pt
                    };
                    let j_low = rem / nx;
                    let i_low = rem % nx;
                    let d_low = d_origin + i_low as f64 * dx + j_low as f64 * dy + k_low as f64 * dz;
                    let d_high = d_low + match axis {
                        0 => dx,
                        1 => dy,
                        _ => dz,
                    };
                    let (a, b, da, db) = if edge.is_multiple_of(2) {
                        (low, high, d_low, d_high)
                    } else {
                        (high, low, d_high, d_low)
                    };
                    let denom = db - da;
                    let t = if denom.abs() < 1e-18 {
                        0.5
                    } else {
                        (-da / denom).clamp(0.0, 1.0)
                    };
                    let p_low = [
                        (ox + i_low as f64 * sx) as f32,
                        (oy + j_low as f64 * sy) as f32,
                        (oz + k_low as f64 * sz) as f32,
                    ];
                    let mut p_high = p_low;
                    p_high[axis] = match axis {
                        0 => (ox + (i_low + 1) as f64 * sx) as f32,
                        1 => (oy + (j_low + 1) as f64 * sy) as f32,
                        _ => (oz + (k_low + 1) as f64 * sz) as f32,
                    };
                    let (pa, pb) = if edge.is_multiple_of(2) {
                        (p_low, p_high)
                    } else {
                        (p_high, p_low)
                    };
                    let tf = t as f32;
                    let pos = [
                        pa[0] + (pb[0] - pa[0]) * tf,
                        pa[1] + (pb[1] - pa[1]) * tf,
                        pa[2] + (pb[2] - pa[2]) * tf,
                    ];
                    let vid = out.points.len() as u32;
                    *slot = vid;
                    out.points.push(pos);
                    edges.push((a, b, t));
                    *index = vid;
                }
                if indices[0] != indices[1] && indices[1] != indices[2] && indices[2] != indices[0]
                {
                    out.polys.push_triangle(indices);
                }
            }
            std::mem::swap(&mut lower, &mut upper);
            upper.fill(u32::MAX);
        }
        out.point_data = interpolate_field_data_edges(point_data, &edges);
        return out;
    }

    let dists = grid_signed_dists(points, origin, normal);
    let total_cells = cx * cy * cz;

    let corner_indices = |i: usize, j: usize, k: usize| -> [usize; 8] {
        let idx = |ii: usize, jj: usize, kk: usize| ii + nx * (jj + ny * kk);
        match cell_type {
            CellType::Voxel => [
                idx(i, j, k),
                idx(i + 1, j, k),
                idx(i, j + 1, k),
                idx(i + 1, j + 1, k),
                idx(i, j, k + 1),
                idx(i + 1, j, k + 1),
                idx(i, j + 1, k + 1),
                idx(i + 1, j + 1, k + 1),
            ],
            _ => [
                idx(i, j, k),
                idx(i + 1, j, k),
                idx(i + 1, j + 1, k),
                idx(i, j + 1, k),
                idx(i, j, k + 1),
                idx(i + 1, j, k + 1),
                idx(i + 1, j + 1, k + 1),
                idx(i, j + 1, k + 1),
            ],
        }
    };

    let corner_coords = |i: usize, j: usize, k: usize| -> [[f32; 3]; 8] {
        match cell_type {
            CellType::Voxel => [
                points.at_ijk(i, j, k),
                points.at_ijk(i + 1, j, k),
                points.at_ijk(i, j + 1, k),
                points.at_ijk(i + 1, j + 1, k),
                points.at_ijk(i, j, k + 1),
                points.at_ijk(i + 1, j, k + 1),
                points.at_ijk(i, j + 1, k + 1),
                points.at_ijk(i + 1, j + 1, k + 1),
            ],
            _ => [
                points.at_ijk(i, j, k),
                points.at_ijk(i + 1, j, k),
                points.at_ijk(i + 1, j + 1, k),
                points.at_ijk(i, j + 1, k),
                points.at_ijk(i, j, k + 1),
                points.at_ijk(i + 1, j, k + 1),
                points.at_ijk(i + 1, j + 1, k + 1),
                points.at_ijk(i, j + 1, k + 1),
            ],
        }
    };

    if crinkle {
        let faces = cell_type.faces(8);
        let mut polys = Vec::new();
        let mut cell_ids = Vec::new();
        let mut pt_map: FxHashMap<usize, u32> = FxHashMap::default();
        let mut out_points = Vec::new();
        let mut old_pt_indices = Vec::new();

        for cell_idx in 0..total_cells {
            let k = cell_idx / (cx * cy);
            let rem = cell_idx % (cx * cy);
            let j = rem / cx;
            let i = rem % cx;
            let c = corner_indices(i, j, k);
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &vi in &c {
                mn = mn.min(dists[vi]);
                mx = mx.max(dists[vi]);
            }
            if mn <= 0.0 && mx >= 0.0 {
                let c_pts = corner_coords(i, j, k);
                for f in &faces {
                    let face_verts: Vec<u32> = f
                        .iter()
                        .map(|&li| {
                            let global_vi = c[li];
                            *pt_map.entry(global_vi).or_insert_with(|| {
                                let id = out_points.len() as u32;
                                out_points.push(c_pts[li]);
                                old_pt_indices.push(global_vi);
                                id
                            })
                        })
                        .collect();
                    polys.push(face_verts);
                    cell_ids.push(cell_idx);
                }
            }
        }
        let pdata = if point_data.is_empty() {
            FieldData::new()
        } else {
            point_data.gather(&old_pt_indices)
        };
        let cdata = if cell_data.is_empty() {
            FieldData::new()
        } else {
            cell_data.gather(&cell_ids)
        };
        let mut pd = PolyData {
            points: out_points,
            polys: polys.into(),
            point_data: pdata,
            cell_data: cdata,
            ..Default::default()
        };
        let _ = &mut pd;
        return pd;
    }

    let tets = cell_type.tetrahedra();
    let raw_tris: Vec<EdgeTri> = (0..total_cells)
        .into_par_iter()
        .flat_map_iter(|cell_idx| {
            let k = cell_idx / (cx * cy);
            let rem = cell_idx % (cx * cy);
            let j = rem / cx;
            let i = rem % cx;
            let c = corner_indices(i, j, k);
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &vi in &c {
                mn = mn.min(dists[vi]);
                mx = mx.max(dists[vi]);
            }
            if mn > 0.0 || mx < 0.0 {
                return Vec::new();
            }
            let c_pts = corner_coords(i, j, k);
            let mut local = Vec::new();
            for tet in &tets {
                let tv = [c[tet[0]], c[tet[1]], c[tet[2]], c[tet[3]]];
                let dv = [dists[tv[0]], dists[tv[1]], dists[tv[2]], dists[tv[3]]];
                let t_pts = [
                    c_pts[tet[0]],
                    c_pts[tet[1]],
                    c_pts[tet[2]],
                    c_pts[tet[3]],
                ];
                contour_tetrahedron_pts(t_pts, tv, dv, 0.0, &mut local);
            }
            local
        })
        .collect();

    let (pts, edges, tris) = deduplicate_edge_triangles(raw_tris, true);
    let pdata = interpolate_field_data_edges(point_data, &edges);
    let mut pd = PolyData::from_triangles(pts, tris);
    pd.point_data = pdata;
    pd
}

fn slice_unstructured(ug: &UnstructuredGrid, origin: Vec3, normal: Vec3, crinkle: bool) -> PolyData {
    let n_cells = ug.num_cells();
    if n_cells == 0 {
        return PolyData::new();
    }
    let dists = signed_dists(&ug.points, origin, normal);

    if crinkle {
        let mut polys = paraviz_core::CellList::new();
        let mut lines = Vec::new();
        let mut cell_ids = Vec::new();
        for cell_idx in 0..n_cells {
            let ct = ug.cell_types[cell_idx];
            let pts = ug.cell_points(cell_idx);
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &vi in pts {
                let d = dists[vi as usize];
                mn = mn.min(d);
                mx = mx.max(d);
            }
            if mn <= 0.0 && mx >= 0.0 {
                if ct.dimension() >= 2 {
                    for f in ct.faces(pts.len()) {
                        let face: Vec<u32> = f.into_iter().map(|li| pts[li]).collect();
                        polys.push(face);
                        cell_ids.push(cell_idx);
                    }
                } else if ct.dimension() == 1 && pts.len() >= 2 {
                    lines.push(pts.to_vec());
                }
            }
        }
        let cdata = if !ug.cell_data.is_empty() && lines.is_empty() && !cell_ids.is_empty() {
            ug.cell_data.gather(&cell_ids)
        } else {
            FieldData::new()
        };
        let pd = compact_polydata_points(PolyData {
            points: ug.points.clone(),
            lines,
            polys,
            point_data: ug.point_data.clone(),
            cell_data: cdata,
            ..Default::default()
        });
        return pd;
    }

    let raw_tris: Vec<EdgeTri> = (0..n_cells)
        .into_par_iter()
        .flat_map_iter(|cell_idx| {
            let ct = ug.cell_types[cell_idx];
            let cpts = ug.cell_points(cell_idx);
            let mut local = Vec::new();
            for tet in ct.tetrahedra() {
                let tv = [
                    cpts[tet[0]] as usize,
                    cpts[tet[1]] as usize,
                    cpts[tet[2]] as usize,
                    cpts[tet[3]] as usize,
                ];
                let dv = [dists[tv[0]], dists[tv[1]], dists[tv[2]], dists[tv[3]]];
                contour_tetrahedron(&ug.points, tv, dv, 0.0, &mut local);
            }
            local
        })
        .collect();

    let (pts, edges, tris) = deduplicate_edge_triangles(raw_tris, true);
    let pdata = interpolate_field_data_edges(&ug.point_data, &edges);
    let mut pd = PolyData::from_triangles(pts, tris);
    pd.point_data = pdata;
    pd
}

fn slice_polydata(pd: &PolyData, origin: Vec3, normal: Vec3, crinkle: bool) -> PolyData {
    if pd.points.is_empty() {
        return PolyData::new();
    }
    let dists = signed_dists(&pd.points, origin, normal);

    if crinkle {
        let mut polys = Vec::new();
        for poly in &pd.polys {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &vi in poly {
                let d = dists[vi as usize];
                mn = mn.min(d);
                mx = mx.max(d);
            }
            if mn <= 0.0 && mx >= 0.0 {
                polys.push(poly);
            }
        }
        return compact_polydata_points(PolyData {
            points: pd.points.clone(),
            polys: polys.into(),
            point_data: pd.point_data.clone(),
            ..Default::default()
        });
    }

    // Slice triangles/polygons by the plane into line segments.
    let owned_tris;
    let tris: &[[u32; 3]] = if pd.strips.is_empty()
        && let Some(t) = pd.polys.as_triangles()
    {
        t
    } else {
        owned_tris = pd.triangulate();
        &owned_tris
    };

    #[derive(Clone, Copy)]
    enum RawSeg {
        Cross {
            ia0: u32,
            ib0: u32,
            t0: f64,
            p0: [f32; 3],
            ia1: u32,
            ib1: u32,
            t1: f64,
            p1: [f32; 3],
        },
        OnPlane {
            ia: u32,
            ib: u32,
        },
    }

    let collect_chunk = |chunk: &[[u32; 3]]| -> Vec<RawSeg> {
        let mut out = Vec::new();
        for &tri in chunk {
            let mut count = 0usize;
            let mut v_edges = [(0u32, 0u32, 0.0f64, [0.0f32; 3]); 2];
            let mut on_plane = None;
            for e in 0..3 {
                let ia = tri[e] as usize;
                let ib = tri[(e + 1) % 3] as usize;
                let da = dists[ia];
                let db = dists[ib];
                if da == 0.0 && db == 0.0 {
                    on_plane = Some((tri[e], tri[(e + 1) % 3]));
                    break;
                }
                if (da < 0.0 && db >= 0.0) || (db < 0.0 && da >= 0.0) {
                    let (t, pos) = interp_edge(&pd.points, ia, ib, da, db, 0.0);
                    let (u, v, tt) = if ia <= ib {
                        (tri[e], tri[(e + 1) % 3], t)
                    } else {
                        (tri[(e + 1) % 3], tri[e], 1.0 - t)
                    };
                    if count == 0 {
                        v_edges[0] = (u, v, tt, pos);
                        count = 1;
                    } else if (u, v) != (v_edges[0].0, v_edges[0].1) {
                        v_edges[1] = (u, v, tt, pos);
                        count = 2;
                        break;
                    }
                }
            }
            if let Some((ia, ib)) = on_plane {
                out.push(RawSeg::OnPlane { ia, ib });
            } else if count == 2 {
                out.push(RawSeg::Cross {
                    ia0: v_edges[0].0,
                    ib0: v_edges[0].1,
                    t0: v_edges[0].2,
                    p0: v_edges[0].3,
                    ia1: v_edges[1].0,
                    ib1: v_edges[1].1,
                    t1: v_edges[1].2,
                    p1: v_edges[1].3,
                });
            }
        }
        out
    };

    let raw_segs: Vec<RawSeg> = if tris.len() >= 16_384 {
        tris.par_chunks(16_384)
            .flat_map_iter(collect_chunk)
            .collect()
    } else {
        collect_chunk(tris)
    };

    let mut edge_map: FxHashMap<u64, u32> =
        FxHashMap::with_capacity_and_hasher(raw_segs.len() + 16, Default::default());
    let mut out_pts: Vec<[f32; 3]> = Vec::with_capacity(raw_segs.len() + 16);
    let mut out_edges: Vec<(usize, usize, f64)> = Vec::with_capacity(raw_segs.len() + 16);
    let mut lines: Vec<Vec<u32>> = Vec::with_capacity(raw_segs.len());

    let mut intern = |ia: u32, ib: u32, t: f64, pos: [f32; 3]| -> u32 {
        let key = canonical_edge_key(ia, ib);
        *edge_map.entry(key).or_insert_with(|| {
            let id = out_pts.len() as u32;
            out_pts.push(pos);
            out_edges.push((ia as usize, ib as usize, t));
            id
        })
    };

    for seg in raw_segs {
        match seg {
            RawSeg::OnPlane { ia, ib } => {
                let va = intern(ia, ia, 0.0, pd.points[ia as usize]);
                let vb = intern(ib, ib, 0.0, pd.points[ib as usize]);
                if va != vb {
                    lines.push(vec![va, vb]);
                }
            }
            RawSeg::Cross {
                ia0,
                ib0,
                t0,
                p0,
                ia1,
                ib1,
                t1,
                p1,
            } => {
                let va = intern(ia0, ib0, t0, p0);
                let vb = intern(ia1, ib1, t1, p1);
                if va != vb {
                    lines.push(vec![va, vb]);
                }
            }
        }
    }

    let pdata = interpolate_field_data_edges(&pd.point_data, &out_edges);
    PolyData {
        points: out_pts,
        lines,
        point_data: pdata,
        ..Default::default()
    }
}
