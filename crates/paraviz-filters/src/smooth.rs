//! Surface mesh smoothing filter (`SmoothFilter`) supporting Laplacian and
//! Taubin non-shrinking smoothing on `PolyData`.

use crate::util::canonical_edge_key;
use glam::Vec3;
use paraviz_core::{DataSet, Filter, MultiBlockDataSet, PipelineError, PolyData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Mesh smoothing algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SmoothingMethod {
    Laplacian,
    #[default]
    Taubin,
}

/// Smooths a [`PolyData`] surface using Laplacian or Taubin (λ|μ non-shrinking) smoothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothFilter {
    pub method: SmoothingMethod,
    pub iterations: usize,
    pub relaxation_factor: f32,
    pub pass_band: f32,
    pub preserve_boundary: bool,
}

impl Default for SmoothFilter {
    fn default() -> Self {
        Self {
            method: SmoothingMethod::Taubin,
            iterations: 20,
            relaxation_factor: 0.5,
            pass_band: 0.1,
            preserve_boundary: true,
        }
    }
}

impl SmoothFilter {
    pub fn new(method: SmoothingMethod, iterations: usize) -> Self {
        Self {
            method,
            iterations,
            ..Default::default()
        }
    }
}

impl Filter for SmoothFilter {
    fn name(&self) -> &str {
        "SmoothFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        match input {
            DataSet::PolyData(pd) => Ok(DataSet::PolyData(self.smooth_polydata(pd))),
            DataSet::MultiBlock(mb) => {
                let mut out = MultiBlockDataSet::new();
                for (name, block) in &mb.blocks {
                    out.add_block(name.clone(), self.apply(block)?);
                }
                Ok(DataSet::MultiBlock(out))
            }
            _ => Err(PipelineError::ExecutionFailed(
                "SmoothFilter requires a PolyData input".into(),
            )),
        }
    }
}

impl SmoothFilter {
    fn smooth_polydata(&self, pd: &PolyData) -> PolyData {
        let n = pd.points.len();
        if n == 0 || self.iterations == 0 {
            return pd.clone();
        }

        // Collect all undirected edge keys into one flat buffer, sort, and deduplicate.
        let est_edges = pd.polys.connectivity().len() + pd.strips.iter().map(Vec::len).sum::<usize>();
        let mut edge_keys: Vec<u64> = Vec::with_capacity(est_edges);
        let mut add_poly_edges = |poly: &[u32]| {
            let m = poly.len();
            if m < 2 {
                return;
            }
            for k in 0..m {
                let a = poly[k];
                let b = poly[(k + 1) % m];
                if (a as usize) < n && (b as usize) < n && a != b {
                    edge_keys.push(canonical_edge_key(a, b));
                }
            }
        };

        for poly in &pd.polys {
            add_poly_edges(poly);
        }
        for strip in &pd.strips {
            for k in 0..strip.len().saturating_sub(2) {
                add_poly_edges(&[strip[k], strip[k + 1], strip[k + 2]]);
            }
        }
        let has_surface_cells = !pd.polys.is_empty() || !pd.strips.is_empty();
        if !has_surface_cells {
            for line in &pd.lines {
                for w in line.windows(2) {
                    let a = w[0];
                    let b = w[1];
                    if (a as usize) < n && (b as usize) < n && a != b {
                        edge_keys.push(canonical_edge_key(a, b));
                    }
                }
            }
        }

        edge_keys.par_sort_unstable();

        // Single pass over sorted edge keys: count unique edges per vertex and flag boundary vertices.
        let mut is_boundary = vec![false; n];
        let mut degree = vec![0u32; n];
        let mut unique_edges: Vec<(u32, u32)> = Vec::with_capacity(edge_keys.len());
        let mut idx = 0;
        while idx < edge_keys.len() {
            let key = edge_keys[idx];
            let start = idx;
            while idx < edge_keys.len() && edge_keys[idx] == key {
                idx += 1;
            }
            let count = idx - start;
            let a = (key >> 32) as u32;
            let b = (key & 0xFFFF_FFFF) as u32;
            if self.preserve_boundary && has_surface_cells && count == 1 {
                is_boundary[a as usize] = true;
                is_boundary[b as usize] = true;
            }
            degree[a as usize] += 1;
            degree[b as usize] += 1;
            unique_edges.push((a, b));
        }
        drop(edge_keys);

        // Build flat CSR adjacency list.
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u32);
        let mut total_adj = 0u32;
        for &d in &degree {
            total_adj += d;
            offsets.push(total_adj);
        }
        let mut cursor = offsets[..n].to_vec();
        let mut adj = vec![0u32; total_adj as usize];
        for (a, b) in unique_edges {
            let ca = &mut cursor[a as usize];
            adj[*ca as usize] = b;
            *ca += 1;
            let cb = &mut cursor[b as usize];
            adj[*cb as usize] = a;
            *cb += 1;
        }
        drop(degree);
        drop(cursor);

        let mut pts = pd.points.clone();
        let mut next_pts = vec![[0.0f32; 3]; n];
        let lambda = self.relaxation_factor.clamp(0.01, 0.99);
        let mu = {
            let denom = self.pass_band * lambda - 1.0;
            if denom.abs() > 1e-6 {
                lambda / denom
            } else {
                -lambda * 1.05
            }
        };

        let laplacian_step = |cur: &[[f32; 3]], next: &mut [[f32; 3]], factor: f32| {
            next.par_iter_mut().enumerate().for_each(|(i, out)| {
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                if is_boundary[i] || start == end {
                    *out = cur[i];
                    return;
                }
                let pi = Vec3::from_array(cur[i]);
                let mut avg = Vec3::ZERO;
                for &nb in &adj[start..end] {
                    avg += Vec3::from_array(cur[nb as usize]);
                }
                avg /= (end - start) as f32;
                *out = (pi + (avg - pi) * factor).to_array();
            });
        };

        match self.method {
            SmoothingMethod::Laplacian => {
                for _ in 0..self.iterations {
                    laplacian_step(&pts, &mut next_pts, lambda);
                    std::mem::swap(&mut pts, &mut next_pts);
                }
            }
            SmoothingMethod::Taubin => {
                for _ in 0..self.iterations {
                    laplacian_step(&pts, &mut next_pts, lambda);
                    std::mem::swap(&mut pts, &mut next_pts);
                    laplacian_step(&pts, &mut next_pts, mu);
                    std::mem::swap(&mut pts, &mut next_pts);
                }
            }
        }

        let mut out = PolyData {
            points: pts,
            ..pd.clone()
        };
        if out.point_data.active_normals_array().is_some() && !out.polys.is_empty() {
            out.compute_normals();
        }
        out
    }
}
