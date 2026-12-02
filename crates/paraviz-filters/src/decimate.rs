//! Quadric Error Metric (QEM) mesh decimation filter (`DecimateFilter`, equivalent to `vtkQuadricDecimation`).

use crate::surface::extract_surface;
use glam::{DVec3, Vec3};
use paraviz_core::{DataSet, Filter, MultiBlockDataSet, PipelineError, PolyData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Garland-Heckbert Quadric Error Metric surface simplification filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecimateFilter {
    /// Target fraction of triangles to remove (`0.0` = no change, `0.5` = remove 50%, `0.9` = keep 10%).
    pub target_reduction: f32,
    /// Preserve open boundary edges from collapsing excessively.
    pub preserve_boundaries: bool,
}

impl Default for DecimateFilter {
    fn default() -> Self {
        Self {
            target_reduction: 0.5,
            preserve_boundaries: true,
        }
    }
}

impl DecimateFilter {
    pub fn new(target_reduction: f32) -> Self {
        Self {
            target_reduction: target_reduction.clamp(0.0, 0.99),
            preserve_boundaries: true,
        }
    }
}

impl Filter for DecimateFilter {
    fn name(&self) -> &str {
        "DecimateFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        if let DataSet::MultiBlock(mb) = input {
            let mut out = MultiBlockDataSet::new();
            for (name, block) in &mb.blocks {
                out.add_block(name.clone(), self.apply(block)?);
            }
            return Ok(DataSet::MultiBlock(out));
        }

        let poly: Cow<'_, PolyData> = match input {
            DataSet::PolyData(pd) => Cow::Borrowed(pd),
            other => Cow::Owned(extract_surface(other)?),
        };
        Ok(DataSet::PolyData(decimate_polydata(
            &poly,
            self.target_reduction,
            self.preserve_boundaries,
        )))
    }
}

/// Symmetric 4x4 error quadric matrix stored as 10 upper-triangular `f64` values.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self([
            a * a,
            a * b,
            a * c,
            a * d,
            b * b,
            b * c,
            b * d,
            c * c,
            c * d,
            d * d,
        ])
    }

    fn add(&self, o: &Self) -> Self {
        let mut out = [0.0; 10];
        for (dst, (a, b)) in out.iter_mut().zip(self.0.iter().zip(o.0.iter())) {
            *dst = a + b;
        }
        Self(out)
    }

    fn evaluate(&self, v: DVec3) -> f64 {
        let q = &self.0;
        let (x, y, z) = (v.x, v.y, v.z);
        (q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9])
            .max(0.0)
    }

    fn optimal_position(&self, p0: DVec3, p1: DVec3) -> (DVec3, f64) {
        let q = &self.0;
        // Try solving 3x3 linear system A * v = -b
        let det = q[0] * (q[4] * q[7] - q[5] * q[5])
            - q[1] * (q[1] * q[7] - q[5] * q[2])
            + q[2] * (q[1] * q[5] - q[4] * q[2]);
        if det.abs() > 1e-12 {
            let inv = 1.0 / det;
            let c00 = (q[4] * q[7] - q[5] * q[5]) * inv;
            let c01 = -(q[1] * q[7] - q[2] * q[5]) * inv;
            let c02 = (q[1] * q[5] - q[2] * q[4]) * inv;
            let c11 = (q[0] * q[7] - q[2] * q[2]) * inv;
            let c12 = -(q[0] * q[5] - q[1] * q[2]) * inv;
            let c22 = (q[0] * q[4] - q[1] * q[1]) * inv;
            let bx = -q[3];
            let by = -q[6];
            let bz = -q[8];
            let cand = DVec3::new(
                c00 * bx + c01 * by + c02 * bz,
                c01 * bx + c11 * by + c12 * bz,
                c02 * bx + c12 * by + c22 * bz,
            );
            if cand.is_finite() {
                let err = self.evaluate(cand);
                return (cand, err);
            }
        }
        // Fallback: best of endpoints and midpoint
        let mid = (p0 + p1) * 0.5;
        let e0 = self.evaluate(p0);
        let e1 = self.evaluate(p1);
        let em = self.evaluate(mid);
        if em <= e0 && em <= e1 {
            (mid, em)
        } else if e0 <= e1 {
            (p0, e0)
        } else {
            (p1, e1)
        }
    }
}

#[derive(Clone, Copy)]
struct HeapItem {
    cost: f32,
    u: u32,
    v: u32,
    ver_u: u32,
    ver_v: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost) // min-heap
    }
}

#[inline(always)]
fn edge_cost(
    u: usize,
    v: usize,
    positions: &[[f32; 3]],
    quadrics: &[Quadric],
) -> f32 {
    let q = quadrics[u].add(&quadrics[v]);
    let p0 = Vec3::from_array(positions[u]).as_dvec3();
    let p1 = Vec3::from_array(positions[v]).as_dvec3();
    q.optimal_position(p0, p1).1 as f32
}

fn decimate_polydata(poly: &PolyData, target_reduction: f32, preserve_boundaries: bool) -> PolyData {
    let tris = poly.triangulate();
    let initial_tris = tris.len();
    if initial_tris <= 4 || target_reduction <= 0.0 {
        return poly.clone();
    }
    let target_tris = ((initial_tris as f32) * (1.0 - target_reduction.clamp(0.0, 0.99)))
        .round()
        .max(4.0) as usize;

    let n_pts = poly.points.len();
    let mut positions = poly.points.clone();
    let mut quadrics = vec![Quadric::default(); n_pts];
    let mut tri_list: Vec<[u32; 3]> = tris;
    let mut tri_alive = vec![true; initial_tris];

    // Flat intrusive linked-list pool for vertex -> triangle adjacency (zero per-vertex heap allocs)
    let mut vert_head = vec![u32::MAX; n_pts];
    let mut adj_pool: Vec<(u32, u32)> = Vec::with_capacity(initial_tris * 3);
    let mut edge_keys: Vec<u64> = Vec::with_capacity(initial_tris * 3);

    for (ti, &[a, b, c]) in tri_list.iter().enumerate() {
        let (au, bu, cu) = (a as usize, b as usize, c as usize);
        let ti32 = ti as u32;
        for &vu in &[au, bu, cu] {
            let node_idx = adj_pool.len() as u32;
            adj_pool.push((ti32, vert_head[vu]));
            vert_head[vu] = node_idx;
        }

        let pa = Vec3::from_array(positions[au]).as_dvec3();
        let pb = Vec3::from_array(positions[bu]).as_dvec3();
        let pc = Vec3::from_array(positions[cu]).as_dvec3();
        let n = (pb - pa).cross(pc - pa);
        let len = n.length();
        if len > 1e-12 {
            let nn = n / len;
            let d = -nn.dot(pa);
            let q = Quadric::from_plane(nn.x, nn.y, nn.z, d);
            quadrics[au] = quadrics[au].add(&q);
            quadrics[bu] = quadrics[bu].add(&q);
            quadrics[cu] = quadrics[cu].add(&q);
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                edge_keys.push(((lo as u64) << 32) | (hi as u64));
            }
        }
    }

    // Sort edge keys in parallel to deduplicate and detect boundary edges (count == 1)
    edge_keys.par_sort_unstable();

    let mut is_boundary = vec![false; n_pts];
    let mut unique_edges: Vec<(u32, u32)> = Vec::with_capacity(edge_keys.len() / 2 + 16);
    {
        let mut i = 0;
        let n = edge_keys.len();
        while i < n {
            let key = edge_keys[i];
            let mut j = i + 1;
            while j < n && edge_keys[j] == key {
                j += 1;
            }
            let u = (key >> 32) as u32;
            let v = key as u32;
            if preserve_boundaries && j - i == 1 {
                is_boundary[u as usize] = true;
                is_boundary[v as usize] = true;
            }
            unique_edges.push((u, v));
            i = j;
        }
    }
    drop(edge_keys);

    let mut version = vec![0u32; n_pts];
    let mut alive_vert = vec![true; n_pts];

    let initial_items: Vec<HeapItem> = unique_edges
        .par_iter()
        .filter_map(|&(u, v)| {
            let (uu, vu) = (u as usize, v as usize);
            if preserve_boundaries && (is_boundary[uu] || is_boundary[vu]) {
                return None;
            }
            let cost = edge_cost(uu, vu, &positions, &quadrics);
            Some(HeapItem {
                cost,
                u,
                v,
                ver_u: 0,
                ver_v: 0,
            })
        })
        .collect();
    drop(unique_edges);
    let mut heap = BinaryHeap::from(initial_items);

    let mut current_tris = initial_tris;
    let mut neighbors: Vec<u32> = Vec::with_capacity(32);
    let mut neighbor_stamp = vec![0u32; n_pts];
    let mut stamp = 0u32;

    while current_tris > target_tris {
        let Some(item) = heap.pop() else {
            break;
        };
        let (u, v) = (item.u as usize, item.v as usize);
        if !alive_vert[u]
            || !alive_vert[v]
            || version[u] != item.ver_u
            || version[v] != item.ver_v
        {
            continue;
        }

        // Compute optimal target position on pop
        let q_uv = quadrics[u].add(&quadrics[v]);
        let p0 = Vec3::from_array(positions[u]).as_dvec3();
        let p1 = Vec3::from_array(positions[v]).as_dvec3();
        let opt = q_uv.optimal_position(p0, p1).0;

        // Collapse v -> u
        alive_vert[v] = false;
        positions[u] = opt.as_vec3().to_array();
        quadrics[u] = q_uv;
        version[u] = version[u].wrapping_add(1);

        // Move v's triangles to u, updating vertex indices and dropping degenerate triangles
        let u32_u = item.u;
        let u32_v = item.v;
        let mut node = vert_head[v];
        vert_head[v] = u32::MAX;
        while node != u32::MAX {
            let (ti_u32, next) = adj_pool[node as usize];
            let ti = ti_u32 as usize;
            if tri_alive[ti] {
                let t = &mut tri_list[ti];
                for idx in t.iter_mut() {
                    if *idx == u32_v {
                        *idx = u32_u;
                    }
                }
                if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                    tri_alive[ti] = false;
                    current_tris = current_tris.saturating_sub(1);
                } else {
                    // Prepend existing pool node to u's list (zero allocation)
                    adj_pool[node as usize].1 = vert_head[u];
                    vert_head[u] = node;
                }
            }
            node = next;
        }

        // Prune dead triangles from u's list and collect unique neighbors in O(degree)
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            neighbor_stamp.fill(0);
            stamp = 1;
        }
        neighbors.clear();
        let mut prev = u32::MAX;
        let mut cur = vert_head[u];
        while cur != u32::MAX {
            let (ti_u32, next) = adj_pool[cur as usize];
            let ti = ti_u32 as usize;
            if !tri_alive[ti] {
                if prev == u32::MAX {
                    vert_head[u] = next;
                } else {
                    adj_pool[prev as usize].1 = next;
                }
            } else {
                for &w in &tri_list[ti] {
                    let wu = w as usize;
                    if wu != u && alive_vert[wu] && neighbor_stamp[wu] != stamp {
                        neighbor_stamp[wu] = stamp;
                        neighbors.push(w);
                    }
                }
                prev = cur;
            }
            cur = next;
        }

        let vu = version[u];
        for &w in &neighbors {
            let wu = w as usize;
            if preserve_boundaries && (is_boundary[u] || is_boundary[wu]) {
                continue;
            }
            let cost = edge_cost(u, wu, &positions, &quadrics);
            heap.push(HeapItem {
                cost,
                u: u32_u,
                v: w,
                ver_u: vu,
                ver_v: version[wu],
            });
        }
    }

    // Compact surviving vertices and triangles
    let mut old_to_new = vec![u32::MAX; n_pts];
    let mut new_points = Vec::with_capacity(n_pts / 2);
    let mut kept_old_indices = Vec::with_capacity(n_pts / 2);
    let mut new_polys = paraviz_core::CellList::new();
    new_polys.reserve_exact_triangles(current_tris);

    for (ti, &alive) in tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        let t = tri_list[ti];
        let mut poly_out = [0u32; 3];
        for (k, &old_v) in t.iter().enumerate() {
            let ov = old_v as usize;
            let mapped = if old_to_new[ov] == u32::MAX {
                let id = new_points.len() as u32;
                old_to_new[ov] = id;
                new_points.push(positions[ov]);
                kept_old_indices.push(ov);
                id
            } else {
                old_to_new[ov]
            };
            poly_out[k] = mapped;
        }
        new_polys.push_triangle(poly_out);
    }

    let mut out = PolyData {
        points: new_points,
        polys: new_polys,
        point_data: poly.point_data.gather(&kept_old_indices),
        ..Default::default()
    };
    out.compute_normals();
    out
}
