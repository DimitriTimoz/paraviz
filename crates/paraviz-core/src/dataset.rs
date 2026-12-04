//! Scientific dataset types (equivalent to `vtkDataSet` hierarchy):
//! `PolyData`, `ImageData`, `RectilinearGrid`, `StructuredGrid`, `UnstructuredGrid`, and `MultiBlockDataSet`.

use crate::array::DataArray;
use crate::cell::CellType;
use crate::field::FieldData;
use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::iter::FusedIterator;
use std::ops::Index;

/// Axis-aligned 3D bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for BoundingBox {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl BoundingBox {
    /// Empty inverted bounding box ready for expansion.
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    /// Creates a bounding box from min/max points.
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Computes a tight bounding box from a slice of `[f32; 3]` points.
    pub fn from_points(points: &[[f32; 3]]) -> Self {
        if points.is_empty() {
            return Self::new(Vec3::ZERO, Vec3::ZERO);
        }
        if points.len() >= 65_536 {
            return points
                .par_chunks(4096)
                .map(|chunk| {
                    let mut bb = Self::EMPTY;
                    for &p in chunk {
                        bb.expand_point(Vec3::from_array(p));
                    }
                    bb
                })
                .reduce(|| Self::EMPTY, |mut a, b| {
                    a.union(b);
                    a
                });
        }
        let mut bb = Self::EMPTY;
        for &p in points {
            bb.expand_point(Vec3::from_array(p));
        }
        bb
    }

    /// Expands the box to contain `p`.
    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    /// Merges another bounding box into `self`.
    #[inline]
    pub fn union(&mut self, other: Self) {
        if other.is_valid() {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }

    /// Returns `true` if the bounding box has finite min <= max.
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x
            && self.min.y <= self.max.y
            && self.min.z <= self.max.z
            && self.min.is_finite()
            && self.max.is_finite()
    }

    /// Center of the bounding box.
    pub fn center(&self) -> Vec3 {
        if !self.is_valid() {
            Vec3::ZERO
        } else {
            (self.min + self.max) * 0.5
        }
    }

    /// Diagonal size vector.
    pub fn size(&self) -> Vec3 {
        if !self.is_valid() {
            Vec3::ZERO
        } else {
            self.max - self.min
        }
    }

    /// Diagonal length.
    pub fn diagonal(&self) -> f32 {
        self.size().length()
    }
}

/// Compact flat storage for variable-length or uniform-stride cells (e.g. polygons).
///
/// Stores all vertex indices in a single contiguous `Vec<u32>` buffer with zero per-cell heap
/// allocations. When all cells have the same vertex count (such as pure triangle meshes),
/// `offsets` is omitted entirely.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellList {
    offsets: Vec<u32>,
    connectivity: Vec<u32>,
    uniform_stride: u32,
}

impl CellList {
    /// Creates an empty `CellList`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `CellList` from a flat list of triangles without per-triangle allocations.
    pub fn from_triangles(triangles: Vec<[u32; 3]>) -> Self {
        let mut connectivity = Vec::with_capacity(triangles.len() * 3);
        connectivity.extend_from_slice(bytemuck::cast_slice(&triangles));
        Self {
            offsets: Vec::new(),
            connectivity,
            uniform_stride: 3,
        }
    }

    /// Number of cells.
    #[inline]
    pub fn len(&self) -> usize {
        if !self.offsets.is_empty() {
            self.offsets.len() - 1
        } else if self.uniform_stride > 0 {
            self.connectivity.len() / self.uniform_stride as usize
        } else {
            0
        }
    }

    /// Returns `true` if there are no cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Removes all cells while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.offsets.clear();
        self.connectivity.clear();
        self.uniform_stride = 0;
    }

    /// Reserves capacity for at least `additional` triangle cells (3 indices per cell).
    pub fn reserve_triangles(&mut self, additional: usize) {
        self.connectivity.reserve(additional * 3);
    }

    /// Reserves exact capacity for `additional` triangle cells (3 indices per cell).
    pub fn reserve_exact_triangles(&mut self, additional: usize) {
        self.connectivity.reserve_exact(additional * 3);
    }

    /// Appends a single triangle `[a, b, c]`.
    #[inline]
    pub fn push_triangle(&mut self, tri: [u32; 3]) {
        if self.offsets.is_empty() && (self.uniform_stride == 3 || self.connectivity.is_empty()) {
            self.uniform_stride = 3;
            self.connectivity.extend_from_slice(&tri);
        } else {
            self.push(tri);
        }
    }

    /// Appends a slice of triangles, copying indices in bulk for a uniform triangle list.
    pub fn extend_triangles(&mut self, triangles: &[[u32; 3]]) {
        if triangles.is_empty() {
            return;
        }
        if self.offsets.is_empty() && (self.uniform_stride == 3 || self.connectivity.is_empty()) {
            self.uniform_stride = 3;
            self.connectivity
                .extend_from_slice(bytemuck::cast_slice(triangles));
        } else {
            self.extend(triangles.iter().copied());
        }
    }

    /// Appends a cell given its vertex index slice.
    #[inline]
    pub fn push(&mut self, cell: impl AsRef<[u32]>) {
        let cell = cell.as_ref();
        if self.offsets.is_empty() {
            if self.connectivity.is_empty() {
                if !cell.is_empty()
                    && let Ok(stride) = u32::try_from(cell.len())
                {
                    self.uniform_stride = stride;
                    self.connectivity.extend_from_slice(cell);
                    return;
                }
            } else if cell.len() == self.uniform_stride as usize {
                self.connectivity.extend_from_slice(cell);
                return;
            }
            self.promote_to_variable();
        }
        self.connectivity.extend_from_slice(cell);
        self.offsets.push(self.connectivity.len() as u32);
    }

    /// Appends all cells from another `CellList`.
    pub fn extend_from_cell_list(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other.clone();
            return;
        }
        if self.offsets.is_empty()
            && other.offsets.is_empty()
            && self.uniform_stride == other.uniform_stride
        {
            self.connectivity.extend_from_slice(&other.connectivity);
            return;
        }
        self.promote_to_variable();
        for cell in other.iter() {
            self.connectivity.extend_from_slice(cell);
            self.offsets.push(self.connectivity.len() as u32);
        }
    }

    #[cold]
    fn promote_to_variable(&mut self) {
        if !self.offsets.is_empty() {
            return;
        }
        let n = self.len();
        let stride = self.uniform_stride;
        self.offsets.reserve_exact(n + 1);
        self.offsets.push(0);
        for i in 1..=n {
            self.offsets.push((i as u32) * stride);
        }
        self.uniform_stride = 0;
    }

    /// Returns the cell at `index` if in bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&[u32]> {
        if !self.offsets.is_empty() {
            if index + 1 >= self.offsets.len() {
                return None;
            }
            let start = self.offsets[index] as usize;
            let end = self.offsets[index + 1] as usize;
            Some(&self.connectivity[start..end])
        } else if self.uniform_stride > 0 {
            let stride = self.uniform_stride as usize;
            let start = index.checked_mul(stride)?;
            let end = start.checked_add(stride)?;
            self.connectivity.get(start..end)
        } else {
            None
        }
    }

    /// If all cells are triangles (or the list is empty), returns a zero-copy `&[[u32; 3]]` slice.
    #[inline]
    pub fn as_triangles(&self) -> Option<&[[u32; 3]]> {
        if self.offsets.is_empty() && (self.uniform_stride == 3 || self.connectivity.is_empty()) {
            Some(bytemuck::cast_slice(&self.connectivity))
        } else {
            None
        }
    }

    /// If all cells share a uniform vertex count `stride`, returns `Some((stride, connectivity))`.
    #[inline]
    pub fn as_uniform(&self) -> Option<(usize, &[u32])> {
        if self.offsets.is_empty() {
            Some((self.uniform_stride as usize, &self.connectivity))
        } else {
            None
        }
    }

    /// Returns the raw flat connectivity slice.
    #[inline]
    pub fn connectivity(&self) -> &[u32] {
        &self.connectivity
    }

    /// Returns the raw flat connectivity slice mutably (for in-place index remapping).
    #[inline]
    pub fn connectivity_mut(&mut self) -> &mut [u32] {
        &mut self.connectivity
    }

    /// Reverses vertex order within every polygon in place.
    pub fn reverse_winding(&mut self) {
        if !self.offsets.is_empty() {
            for win in self.offsets.windows(2) {
                self.connectivity[win[0] as usize..win[1] as usize].reverse();
            }
        } else if self.uniform_stride > 1 {
            let stride = self.uniform_stride as usize;
            for chunk in self.connectivity.chunks_exact_mut(stride) {
                chunk.reverse();
            }
        }
    }

    /// Appends all cells from `other`, adding `point_offset` to every vertex index.
    pub fn extend_with_offset(&mut self, other: &Self, point_offset: u32) {
        if other.is_empty() {
            return;
        }
        if point_offset == 0 {
            self.extend_from_cell_list(other);
            return;
        }
        if self.is_empty() {
            *self = other.clone();
            for v in &mut self.connectivity {
                *v += point_offset;
            }
            return;
        }
        if self.offsets.is_empty()
            && other.offsets.is_empty()
            && self.uniform_stride == other.uniform_stride
        {
            self.connectivity.reserve(other.connectivity.len());
            self.connectivity
                .extend(other.connectivity.iter().map(|&v| v + point_offset));
            return;
        }
        self.promote_to_variable();
        self.connectivity.reserve(other.connectivity.len());
        self.offsets.reserve(other.len());
        for cell in other.iter() {
            self.connectivity
                .extend(cell.iter().map(|&v| v + point_offset));
            self.offsets.push(self.connectivity.len() as u32);
        }
    }

    /// Returns the raw offsets slice (empty when uniform-stride).
    #[inline]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Iterates over cell vertex index slices.
    #[inline]
    pub fn iter(&self) -> CellListIter<'_> {
        CellListIter {
            list: self,
            front: 0,
            back: self.len(),
        }
    }
}

impl PartialEq<Vec<Vec<u32>>> for CellList {
    fn eq(&self, other: &Vec<Vec<u32>>) -> bool {
        self.len() == other.len() && self.iter().zip(other.iter()).all(|(a, b)| a == b.as_slice())
    }
}

impl Index<usize> for CellList {
    type Output = [u32];

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        self.get(index).expect("CellList index out of bounds")
    }
}

impl From<Vec<Vec<u32>>> for CellList {
    fn from(vecs: Vec<Vec<u32>>) -> Self {
        let mut list = Self::new();
        for v in vecs {
            list.push(v);
        }
        list
    }
}

impl From<Vec<&[u32]>> for CellList {
    fn from(slices: Vec<&[u32]>) -> Self {
        let mut list = Self::new();
        for s in slices {
            list.push(s);
        }
        list
    }
}

impl<const N: usize> From<Vec<[u32; N]>> for CellList {
    fn from(cells: Vec<[u32; N]>) -> Self {
        if N == 0 {
            let mut list = Self::new();
            for _ in cells {
                list.push(&[] as &[u32]);
            }
            return list;
        }
        let mut connectivity = Vec::with_capacity(cells.len() * N);
        for c in cells {
            connectivity.extend_from_slice(&c);
        }
        Self {
            offsets: Vec::new(),
            connectivity,
            uniform_stride: N as u32,
        }
    }
}

impl FromIterator<Vec<u32>> for CellList {
    fn from_iter<T: IntoIterator<Item = Vec<u32>>>(iter: T) -> Self {
        let mut list = Self::new();
        for v in iter {
            list.push(v);
        }
        list
    }
}

impl<const N: usize> FromIterator<[u32; N]> for CellList {
    fn from_iter<T: IntoIterator<Item = [u32; N]>>(iter: T) -> Self {
        let mut list = Self::new();
        for c in iter {
            list.push(c);
        }
        list
    }
}

impl Extend<Vec<u32>> for CellList {
    fn extend<T: IntoIterator<Item = Vec<u32>>>(&mut self, iter: T) {
        for v in iter {
            self.push(v);
        }
    }
}

impl<'a> FromIterator<&'a [u32]> for CellList {
    fn from_iter<T: IntoIterator<Item = &'a [u32]>>(iter: T) -> Self {
        let mut list = Self::new();
        for c in iter {
            list.push(c);
        }
        list
    }
}

impl<'a> Extend<&'a [u32]> for CellList {
    fn extend<T: IntoIterator<Item = &'a [u32]>>(&mut self, iter: T) {
        for c in iter {
            self.push(c);
        }
    }
}

impl<const N: usize> Extend<[u32; N]> for CellList {
    fn extend<T: IntoIterator<Item = [u32; N]>>(&mut self, iter: T) {
        for c in iter {
            self.push(c);
        }
    }
}

/// Iterator over cell slices in a [`CellList`].
pub struct CellListIter<'a> {
    list: &'a CellList,
    front: usize,
    back: usize,
}

impl<'a> Iterator for CellListIter<'a> {
    type Item = &'a [u32];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let item = self.list.get(self.front);
        self.front += 1;
        item
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }
}

impl<'a> DoubleEndedIterator for CellListIter<'a> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        self.list.get(self.back)
    }
}

impl<'a> ExactSizeIterator for CellListIter<'a> {}
impl<'a> FusedIterator for CellListIter<'a> {}

impl<'a> IntoIterator for &'a CellList {
    type Item = &'a [u32];
    type IntoIter = CellListIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Polygonal mesh dataset (equivalent to `vtkPolyData`).
///
/// Every connectivity entry is a zero-based index into [`Self::points`].
/// Keep one point-data tuple per point. Cell-data tuples follow the order
/// of standalone vertices, polylines, polygons, then triangle strips.
/// Within each category they follow connectivity order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PolyData {
    pub points: Vec<[f32; 3]>,
    /// Standalone vertex indices.
    pub verts: Vec<u32>,
    /// Polylines: each polyline is a list of point indices.
    pub lines: Vec<Vec<u32>>,
    /// Polygons (triangles, quads, n-gons) stored in compact flat [`CellList`].
    pub polys: CellList,
    /// Triangle strips: each strip is a list of point indices.
    pub strips: Vec<Vec<u32>>,
    pub point_data: FieldData,
    pub cell_data: FieldData,
    pub field_data: FieldData,
}

impl PolyData {
    /// Creates an empty `PolyData`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `PolyData` from points and triangle index triples.
    pub fn from_triangles(points: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Self {
        Self {
            points,
            polys: CellList::from_triangles(triangles),
            ..Default::default()
        }
    }

    /// Number of points.
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// Total number of cells (verts + lines + polys + strips).
    pub fn num_cells(&self) -> usize {
        self.verts.len() + self.lines.len() + self.polys.len() + self.strips.len()
    }

    /// Axis-aligned bounding box.
    pub fn bounds(&self) -> BoundingBox {
        BoundingBox::from_points(&self.points)
    }

    /// Computes smooth vertex normals if `polys` are present and stores them in `point_data`.
    pub fn compute_normals(&mut self) {
        let n_pts = self.points.len();
        let mut flat = vec![0.0f32; n_pts * 3];
        let normals: &mut [[f32; 3]] = bytemuck::cast_slice_mut(&mut flat);
        let pts = &self.points;
        if let Some(tris) = self.polys.as_triangles() {
            for &[i0, i1, i2] in tris {
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 >= n_pts || u1 >= n_pts || u2 >= n_pts {
                    continue;
                }
                let p0 = Vec3::from_array(pts[u0]);
                let a = Vec3::from_array(pts[u1]) - p0;
                let b = Vec3::from_array(pts[u2]) - p0;
                let n = a.cross(b).to_array();
                normals[u0][0] += n[0];
                normals[u0][1] += n[1];
                normals[u0][2] += n[2];
                normals[u1][0] += n[0];
                normals[u1][1] += n[1];
                normals[u1][2] += n[2];
                normals[u2][0] += n[0];
                normals[u2][1] += n[1];
                normals[u2][2] += n[2];
            }
        } else {
            for poly in &self.polys {
                if poly.len() < 3 || poly.iter().any(|&id| id as usize >= n_pts) {
                    continue;
                }
                let p0 = Vec3::from_array(pts[poly[0] as usize]);
                let normal = poly[1..].windows(2).fold(Vec3::ZERO, |normal, pair| {
                    let a = Vec3::from_array(pts[pair[0] as usize]) - p0;
                    let b = Vec3::from_array(pts[pair[1] as usize]) - p0;
                    normal + a.cross(b)
                });
                let n = normal.to_array();
                for &id in poly {
                    let slot = &mut normals[id as usize];
                    slot[0] += n[0];
                    slot[1] += n[1];
                    slot[2] += n[2];
                }
            }
        }
        let normalize = |slot: &mut [f32; 3]| {
            let v = Vec3::from_array(*slot);
            let len = v.length();
            *slot = if len > 1e-12 && len.is_finite() {
                (v / len).to_array()
            } else {
                [0.0, 0.0, 1.0]
            };
        };
        if n_pts >= 16_384 {
            normals.par_iter_mut().for_each(normalize);
        } else {
            normals.iter_mut().for_each(normalize);
        }
        self.point_data
            .set_normals(DataArray::new("Normals", 3, crate::ArrayData::F32(flat)));
    }

    /// Triangulates polygons (using ear-clipping for n-gons >= 4 so concave polygons are handled
    /// accurately) and triangle strips into a flat list of `[u32; 3]` triangles.
    pub fn triangulate(&self) -> Vec<[u32; 3]> {
        let n_pts = self.points.len();
        if self.strips.is_empty()
            && let Some(tris) = self.polys.as_triangles()
            && tris
                .iter()
                .all(|&[a, b, c]| (a as usize) < n_pts && (b as usize) < n_pts && (c as usize) < n_pts)
        {
            return tris.to_vec();
        }
        let mut tris = Vec::with_capacity(self.polys.len() * 2);
        for poly in &self.polys {
            triangulate_polygon(&self.points, poly, &mut tris);
        }
        for strip in &self.strips {
            if strip.len() < 3 || strip.iter().any(|&v| (v as usize) >= n_pts) {
                continue;
            }
            for k in 0..(strip.len() - 2) {
                if k % 2 == 0 {
                    tris.push([strip[k], strip[k + 1], strip[k + 2]]);
                } else {
                    tris.push([strip[k + 1], strip[k], strip[k + 2]]);
                }
            }
        }
        tris
    }
}

/// Appends triangles for one polygon, retaining the original point indices.
pub fn triangulate_polygon(points: &[[f32; 3]], polygon: &[u32], output: &mut Vec<[u32; 3]>) {
    if polygon.len() < 3 || polygon.iter().any(|&id| id as usize >= points.len()) {
        return;
    }
    ear_clip_polygon(points, polygon, output);
}

/// Ear-clipping triangulation of a 3D polygon projected onto its Newell normal plane.
/// Falls back to a triangle fan only if the polygon is degenerate/self-intersecting.
fn ear_clip_polygon(points: &[[f32; 3]], poly: &[u32], out: &mut Vec<[u32; 3]>) {
    let n = poly.len();
    if n == 3 {
        out.push([poly[0], poly[1], poly[2]]);
        return;
    }
    if n == 4 {
        // Choose the better diagonal for quads (handles concave quads cleanly)
        let p0 = Vec3::from_array(points[poly[0] as usize]);
        let p1 = Vec3::from_array(points[poly[1] as usize]);
        let p2 = Vec3::from_array(points[poly[2] as usize]);
        let p3 = Vec3::from_array(points[poly[3] as usize]);
        let n012 = (p1 - p0).cross(p2 - p0);
        let n023 = (p2 - p0).cross(p3 - p0);
        if n012.dot(n023) >= 0.0 {
            out.push([poly[0], poly[1], poly[2]]);
            out.push([poly[0], poly[2], poly[3]]);
        } else {
            out.push([poly[1], poly[2], poly[3]]);
            out.push([poly[1], poly[3], poly[0]]);
        }
        return;
    }

    // Newell's method for robust polygon normal
    let mut normal = Vec3::ZERO;
    for i in 0..n {
        let a = Vec3::from_array(points[poly[i] as usize]);
        let b = Vec3::from_array(points[poly[(i + 1) % n] as usize]);
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
    }
    let nlen = normal.length();
    if nlen < 1e-12 {
        let v0 = poly[0];
        for k in 1..(n - 1) {
            out.push([v0, poly[k], poly[k + 1]]);
        }
        return;
    }
    let normal = normal / nlen;
    // Build 2D orthonormal basis on the polygon plane
    let ref_axis = if normal.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let u = normal.cross(ref_axis).normalize();
    let v = normal.cross(u);

    let pts2d: Vec<[f32; 2]> = poly
        .iter()
        .map(|&idx| {
            let p = Vec3::from_array(points[idx as usize]);
            [p.dot(u), p.dot(v)]
        })
        .collect();

    // Ensure CCW orientation in 2D
    let mut signed_area2 = 0.0f32;
    for i in 0..n {
        let a = pts2d[i];
        let b = pts2d[(i + 1) % n];
        signed_area2 += a[0] * b[1] - b[0] * a[1];
    }
    let orient = if signed_area2 >= 0.0 { 1.0f32 } else { -1.0f32 };

    let cross2d = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f32 {
        ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * orient
    };

    let point_in_tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> bool {
        let c1 = cross2d(a, b, p);
        let c2 = cross2d(b, c, p);
        let c3 = cross2d(c, a, p);
        c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6
    };

    let mut remaining: Vec<usize> = (0..n).collect();
    let mut guard = remaining.len() * remaining.len() + 4;
    let start_len = out.len();

    while remaining.len() > 3 && guard > 0 {
        guard -= 1;
        let m = remaining.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = remaining[(i + m - 1) % m];
            let curr = remaining[i];
            let next = remaining[(i + 1) % m];
            let a = pts2d[prev];
            let b = pts2d[curr];
            let c = pts2d[next];
            if cross2d(a, b, c) <= 1e-7 {
                continue; // reflex or collinear
            }
            let mut has_inside = false;
            for &other in &remaining {
                if other == prev || other == curr || other == next {
                    continue;
                }
                if point_in_tri(pts2d[other], a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                out.push([poly[prev], poly[curr], poly[next]]);
                remaining.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate polygon fallback: fan remaining vertices
            out.truncate(start_len);
            let v0 = poly[0];
            for k in 1..(n - 1) {
                out.push([v0, poly[k], poly[k + 1]]);
            }
            return;
        }
    }
    if remaining.len() == 3 {
        out.push([poly[remaining[0]], poly[remaining[1]], poly[remaining[2]]]);
    }
}

/// Uniform 3D structured grid / voxel volume (equivalent to `vtkImageData`).
///
/// Coordinates and connectivity are implicit. The world position of logical
/// point `[i, j, k]` is `origin + spacing * [i, j, k]` component by component.
/// Point arrays are flattened X first, then Y, then Z. For example, `[3, 2, 1]`
/// describes six points in one XY plane.
///
/// ```
/// use paraviz_core::{DataArray, ImageData};
///
/// let mut image = ImageData::new([2, 2, 1], [10.0, 20.0, 0.0], [0.5, 2.0, 1.0]);
/// image.point_data.add_array(DataArray::scalars_f32("temperature", vec![18.0, 19.0, 21.0, 22.0]));
/// let i = image.point_index(0, 1, 0);
/// assert_eq!(image.point_coords(0, 1, 0), [10.0, 22.0, 0.0]);
/// assert_eq!(image.point_data.get("temperature").unwrap().get_scalar(i), 21.0);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageData {
    /// Number of points along `[nx, ny, nz]`.
    pub dimensions: [usize; 3],
    /// World coordinates of logical point `[0, 0, 0]`.
    pub origin: [f64; 3],
    /// World-space increment along each logical axis.
    pub spacing: [f64; 3],
    pub point_data: FieldData,
    pub cell_data: FieldData,
    pub field_data: FieldData,
}

impl Default for ImageData {
    fn default() -> Self {
        Self {
            dimensions: [1, 1, 1],
            origin: [0.0, 0.0, 0.0],
            spacing: [1.0, 1.0, 1.0],
            point_data: FieldData::new(),
            cell_data: FieldData::new(),
            field_data: FieldData::new(),
        }
    }
}

impl ImageData {
    /// Creates a new `ImageData` with given point dimensions, origin, and voxel spacing.
    pub fn new(dimensions: [usize; 3], origin: [f64; 3], spacing: [f64; 3]) -> Self {
        Self {
            dimensions,
            origin,
            spacing,
            ..Default::default()
        }
    }

    /// Total number of grid points (`nx * ny * nz`).
    #[inline]
    pub fn num_points(&self) -> usize {
        self.dimensions[0] * self.dimensions[1] * self.dimensions[2]
    }

    /// Total number of grid cells (`(nx-1).max(1) * ...` when 2D/3D).
    pub fn num_cells(&self) -> usize {
        let cx = if self.dimensions[0] > 1 {
            self.dimensions[0] - 1
        } else if self.dimensions[0] == 1 {
            1
        } else {
            0
        };
        let cy = if self.dimensions[1] > 1 {
            self.dimensions[1] - 1
        } else if self.dimensions[1] == 1 {
            1
        } else {
            0
        };
        let cz = if self.dimensions[2] > 1 {
            self.dimensions[2] - 1
        } else if self.dimensions[2] == 1 {
            1
        } else {
            0
        };
        if self.dimensions.contains(&0) {
            0
        } else {
            cx * cy * cz
        }
    }

    /// Linear point index from `(i, j, k)` using VTK Fortran-style ordering (`i + nx*(j + ny*k)`).
    #[inline]
    pub fn point_index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.dimensions[0] * (j + self.dimensions[1] * k)
    }

    /// World-space coordinates of grid point `(i, j, k)`.
    #[inline]
    pub fn point_coords(&self, i: usize, j: usize, k: usize) -> [f32; 3] {
        [
            (self.origin[0] + i as f64 * self.spacing[0]) as f32,
            (self.origin[1] + j as f64 * self.spacing[1]) as f32,
            (self.origin[2] + k as f64 * self.spacing[2]) as f32,
        ]
    }

    /// Axis-aligned bounding box of the grid points.
    pub fn bounds(&self) -> BoundingBox {
        if self.num_points() == 0 {
            return BoundingBox::new(Vec3::ZERO, Vec3::ZERO);
        }
        let p0 = Vec3::new(
            self.origin[0] as f32,
            self.origin[1] as f32,
            self.origin[2] as f32,
        );
        let p1 = Vec3::new(
            (self.origin[0] + (self.dimensions[0].saturating_sub(1)) as f64 * self.spacing[0])
                as f32,
            (self.origin[1] + (self.dimensions[1].saturating_sub(1)) as f64 * self.spacing[1])
                as f32,
            (self.origin[2] + (self.dimensions[2].saturating_sub(1)) as f64 * self.spacing[2])
                as f32,
        );
        BoundingBox::new(p0.min(p1), p0.max(p1))
    }

    /// Materializes all point positions into a `Vec<[f32; 3]>`.
    pub fn all_points(&self) -> Vec<[f32; 3]> {
        let [nx, ny, nz] = self.dimensions;
        let mut pts = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    pts.push(self.point_coords(i, j, k));
                }
            }
        }
        pts
    }

    /// Trilinearly samples a point-data `DataArray` at a world-space position `pos`.
    /// Returns `None` if `pos` is outside the grid bounds or the array is missing.
    pub fn sample_point_array(&self, array_name: &str, pos: Vec3) -> Option<Vec<f64>> {
        let arr = self.point_data.get(array_name)?;
        let [nx, ny, nz] = self.dimensions;
        if nx == 0 || ny == 0 || nz == 0 {
            return None;
        }
        let fx = (pos.x as f64 - self.origin[0]) / self.spacing[0];
        let fy = (pos.y as f64 - self.origin[1]) / self.spacing[1];
        let fz = (pos.z as f64 - self.origin[2]) / self.spacing[2];

        if fx < 0.0
            || fy < 0.0
            || fz < 0.0
            || fx > (nx - 1) as f64
            || fy > (ny - 1) as f64
            || fz > (nz - 1) as f64
        {
            return None;
        }

        let i0 = (fx.floor() as usize).min(nx.saturating_sub(2));
        let j0 = (fy.floor() as usize).min(ny.saturating_sub(2));
        let k0 = (fz.floor() as usize).min(nz.saturating_sub(2));
        let i1 = (i0 + 1).min(nx - 1);
        let j1 = (j0 + 1).min(ny - 1);
        let k1 = (k0 + 1).min(nz - 1);

        let tx = if nx > 1 { fx - i0 as f64 } else { 0.0 };
        let ty = if ny > 1 { fy - j0 as f64 } else { 0.0 };
        let tz = if nz > 1 { fz - k0 as f64 } else { 0.0 };

        let nc = arr.num_components;
        let idx = [
            self.point_index(i0, j0, k0),
            self.point_index(i1, j0, k0),
            self.point_index(i0, j1, k0),
            self.point_index(i1, j1, k0),
            self.point_index(i0, j0, k1),
            self.point_index(i1, j0, k1),
            self.point_index(i0, j1, k1),
            self.point_index(i1, j1, k1),
        ];

        let mut out = vec![0.0; nc];
        for (c, slot) in out.iter_mut().enumerate() {
            let v000 = arr.data.get_f64(idx[0] * nc + c);
            let v100 = arr.data.get_f64(idx[1] * nc + c);
            let v010 = arr.data.get_f64(idx[2] * nc + c);
            let v110 = arr.data.get_f64(idx[3] * nc + c);
            let v001 = arr.data.get_f64(idx[4] * nc + c);
            let v101 = arr.data.get_f64(idx[5] * nc + c);
            let v011 = arr.data.get_f64(idx[6] * nc + c);
            let v111 = arr.data.get_f64(idx[7] * nc + c);

            let c00 = v000 * (1.0 - tx) + v100 * tx;
            let c10 = v010 * (1.0 - tx) + v110 * tx;
            let c01 = v001 * (1.0 - tx) + v101 * tx;
            let c11 = v011 * (1.0 - tx) + v111 * tx;

            let c0 = c00 * (1.0 - ty) + c10 * ty;
            let c1 = c01 * (1.0 - ty) + c11 * ty;

            *slot = c0 * (1.0 - tz) + c1 * tz;
        }
        Some(out)
    }
}

/// Non-uniform axis-aligned grid (equivalent to `vtkRectilinearGrid`).
///
/// The three coordinate vectors describe the grid using one coordinate per
/// logical index on each axis. A point at `[i, j, k]` combines the three axis
/// coordinates, and its point-data tuple follows X-fastest ordering.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RectilinearGrid {
    pub x_coords: Vec<f32>,
    pub y_coords: Vec<f32>,
    pub z_coords: Vec<f32>,
    pub point_data: FieldData,
    pub cell_data: FieldData,
    pub field_data: FieldData,
}

impl RectilinearGrid {
    pub fn dimensions(&self) -> [usize; 3] {
        [self.x_coords.len(), self.y_coords.len(), self.z_coords.len()]
    }

    pub fn num_points(&self) -> usize {
        self.x_coords.len() * self.y_coords.len() * self.z_coords.len()
    }

    pub fn num_cells(&self) -> usize {
        self.x_coords.len().saturating_sub(1).max(1)
            * self.y_coords.len().saturating_sub(1).max(1)
            * self.z_coords.len().saturating_sub(1).max(1)
    }

    #[inline]
    pub fn point_index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.x_coords.len() * (j + self.y_coords.len() * k)
    }

    #[inline]
    pub fn point_coords(&self, i: usize, j: usize, k: usize) -> [f32; 3] {
        [self.x_coords[i], self.y_coords[j], self.z_coords[k]]
    }

    pub fn bounds(&self) -> BoundingBox {
        if self.x_coords.is_empty() || self.y_coords.is_empty() || self.z_coords.is_empty() {
            return BoundingBox::new(Vec3::ZERO, Vec3::ZERO);
        }
        let (xmin, xmax) = min_max_slice(&self.x_coords);
        let (ymin, ymax) = min_max_slice(&self.y_coords);
        let (zmin, zmax) = min_max_slice(&self.z_coords);
        BoundingBox::new(Vec3::new(xmin, ymin, zmin), Vec3::new(xmax, ymax, zmax))
    }

    pub fn all_points(&self) -> Vec<[f32; 3]> {
        let mut pts = Vec::with_capacity(self.num_points());
        for &z in &self.z_coords {
            for &y in &self.y_coords {
                for &x in &self.x_coords {
                    pts.push([x, y, z]);
                }
            }
        }
        pts
    }
}

/// Curvilinear structured grid with explicit 3D point coordinates (equivalent to `vtkStructuredGrid`).
///
/// Supply one explicit point per logical grid position, in X-fastest order.
/// Adjacent logical positions define cells, allowing a structured topology
/// to follow curved or warped physical geometry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StructuredGrid {
    pub dimensions: [usize; 3],
    pub points: Vec<[f32; 3]>,
    pub point_data: FieldData,
    pub cell_data: FieldData,
    pub field_data: FieldData,
}

impl StructuredGrid {
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    pub fn num_cells(&self) -> usize {
        if self.dimensions.contains(&0) {
            return 0;
        }
        self.dimensions[0].saturating_sub(1).max(1)
            * self.dimensions[1].saturating_sub(1).max(1)
            * self.dimensions[2].saturating_sub(1).max(1)
    }

    #[inline]
    pub fn point_index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.dimensions[0] * (j + self.dimensions[1] * k)
    }

    #[inline]
    pub fn point_coords(&self, i: usize, j: usize, k: usize) -> [f32; 3] {
        self.points[self.point_index(i, j, k)]
    }

    pub fn bounds(&self) -> BoundingBox {
        BoundingBox::from_points(&self.points)
    }
}

/// Arbitrary topological mesh of mixed 0D/1D/2D/3D cells (equivalent to `vtkUnstructuredGrid`).
///
/// Use [`Self::push_cell`] to append a cell of a chosen type. Its vertex IDs
/// index the shared point list and must be ordered as required by that type.
/// Cell `i` occupies the half-open connectivity interval
/// `offsets[i]..offsets[i + 1]`. Correct point indices and cell ordering are
/// the caller's responsibility when constructing a grid directly.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UnstructuredGrid {
    pub points: Vec<[f32; 3]>,
    /// Flat vertex connectivity buffer.
    pub connectivity: Vec<u32>,
    /// Offsets array of length `num_cells + 1` into `connectivity`.
    pub offsets: Vec<u32>,
    /// Per-cell topological type.
    pub cell_types: Vec<CellType>,
    pub point_data: FieldData,
    pub cell_data: FieldData,
    pub field_data: FieldData,
}

impl UnstructuredGrid {
    pub fn new() -> Self {
        Self {
            offsets: vec![0],
            ..Default::default()
        }
    }

    /// Appends a single cell to the grid.
    pub fn push_cell(&mut self, cell_type: CellType, vertex_indices: &[u32]) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.connectivity.extend_from_slice(vertex_indices);
        self.offsets.push(self.connectivity.len() as u32);
        self.cell_types.push(cell_type);
    }

    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    pub fn num_cells(&self) -> usize {
        self.cell_types.len()
    }

    /// Returns the point indices slice for `cell_idx`.
    #[inline]
    pub fn cell_points(&self, cell_idx: usize) -> &[u32] {
        let start = self.offsets[cell_idx] as usize;
        let end = self.offsets[cell_idx + 1] as usize;
        &self.connectivity[start..end]
    }

    pub fn bounds(&self) -> BoundingBox {
        BoundingBox::from_points(&self.points)
    }
}

/// Composite hierarchical dataset containing named child datasets (equivalent to `vtkMultiBlockDataSet`).
///
/// Each block has a name and can itself contain child blocks. Use this to retain
/// distinct meshes, pieces or domains in one output. Counts sum across blocks
/// and bounds encompass them. Attribute lookup belongs to each child dataset.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiBlockDataSet {
    pub blocks: Vec<(String, DataSet)>,
}

impl MultiBlockDataSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_block(&mut self, name: impl Into<String>, dataset: DataSet) {
        self.blocks.push((name.into(), dataset));
    }

    pub fn num_points(&self) -> usize {
        self.blocks.iter().map(|(_, d)| d.num_points()).sum()
    }

    pub fn num_cells(&self) -> usize {
        self.blocks.iter().map(|(_, d)| d.num_cells()).sum()
    }

    pub fn bounds(&self) -> BoundingBox {
        let mut bb = BoundingBox::EMPTY;
        for (_, d) in &self.blocks {
            bb.union(d.bounds());
        }
        if bb.is_valid() {
            bb
        } else {
            BoundingBox::new(Vec3::ZERO, Vec3::ZERO)
        }
    }
}

/// Unified scientific dataset enum (equivalent to `vtkDataObject` / `vtkDataSet`).
///
/// Choose the representation that matches how geometry is defined.
///
/// | Variant | Geometry |
/// | --- | --- |
/// | [`Self::PolyData`] | Points, lines, polygon surfaces and triangle strips |
/// | [`Self::ImageData`] | Uniform axis-aligned samples with implicit points |
/// | [`Self::RectilinearGrid`] | Axis-aligned samples with variable spacing |
/// | [`Self::StructuredGrid`] | Regular logical topology with explicit, possibly curved coordinates |
/// | [`Self::UnstructuredGrid`] | Arbitrary connectivity with a type for each cell |
/// | [`Self::MultiBlock`] | Named collection of datasets, possibly nested |
///
/// Use [`Self::point_data`] for values attached to vertices, [`Self::cell_data`]
/// for values attached to elements and [`Self::field_data`] for dataset-wide
/// metadata. On a multiblock container, traverse its children to access arrays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DataSet {
    PolyData(PolyData),
    ImageData(ImageData),
    RectilinearGrid(RectilinearGrid),
    StructuredGrid(StructuredGrid),
    UnstructuredGrid(UnstructuredGrid),
    MultiBlock(MultiBlockDataSet),
}

impl DataSet {
    /// Human-readable dataset type name matching ParaView Information panel.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::PolyData(_) => "Polygonal Mesh (PolyData)",
            Self::ImageData(_) => "Image (Uniform Rectilinear Grid)",
            Self::RectilinearGrid(_) => "Rectilinear Grid",
            Self::StructuredGrid(_) => "Structured (Curvilinear) Grid",
            Self::UnstructuredGrid(_) => "Unstructured Grid",
            Self::MultiBlock(_) => "Multi-block Dataset",
        }
    }

    pub fn num_points(&self) -> usize {
        match self {
            Self::PolyData(d) => d.num_points(),
            Self::ImageData(d) => d.num_points(),
            Self::RectilinearGrid(d) => d.num_points(),
            Self::StructuredGrid(d) => d.num_points(),
            Self::UnstructuredGrid(d) => d.num_points(),
            Self::MultiBlock(d) => d.num_points(),
        }
    }

    pub fn num_cells(&self) -> usize {
        match self {
            Self::PolyData(d) => d.num_cells(),
            Self::ImageData(d) => d.num_cells(),
            Self::RectilinearGrid(d) => d.num_cells(),
            Self::StructuredGrid(d) => d.num_cells(),
            Self::UnstructuredGrid(d) => d.num_cells(),
            Self::MultiBlock(d) => d.num_cells(),
        }
    }

    pub fn bounds(&self) -> BoundingBox {
        match self {
            Self::PolyData(d) => d.bounds(),
            Self::ImageData(d) => d.bounds(),
            Self::RectilinearGrid(d) => d.bounds(),
            Self::StructuredGrid(d) => d.bounds(),
            Self::UnstructuredGrid(d) => d.bounds(),
            Self::MultiBlock(d) => d.bounds(),
        }
    }

    pub fn point_data(&self) -> Option<&FieldData> {
        match self {
            Self::PolyData(d) => Some(&d.point_data),
            Self::ImageData(d) => Some(&d.point_data),
            Self::RectilinearGrid(d) => Some(&d.point_data),
            Self::StructuredGrid(d) => Some(&d.point_data),
            Self::UnstructuredGrid(d) => Some(&d.point_data),
            Self::MultiBlock(_) => None,
        }
    }

    pub fn point_data_mut(&mut self) -> Option<&mut FieldData> {
        match self {
            Self::PolyData(d) => Some(&mut d.point_data),
            Self::ImageData(d) => Some(&mut d.point_data),
            Self::RectilinearGrid(d) => Some(&mut d.point_data),
            Self::StructuredGrid(d) => Some(&mut d.point_data),
            Self::UnstructuredGrid(d) => Some(&mut d.point_data),
            Self::MultiBlock(_) => None,
        }
    }

    pub fn cell_data(&self) -> Option<&FieldData> {
        match self {
            Self::PolyData(d) => Some(&d.cell_data),
            Self::ImageData(d) => Some(&d.cell_data),
            Self::RectilinearGrid(d) => Some(&d.cell_data),
            Self::StructuredGrid(d) => Some(&d.cell_data),
            Self::UnstructuredGrid(d) => Some(&d.cell_data),
            Self::MultiBlock(_) => None,
        }
    }

    pub fn cell_data_mut(&mut self) -> Option<&mut FieldData> {
        match self {
            Self::PolyData(d) => Some(&mut d.cell_data),
            Self::ImageData(d) => Some(&mut d.cell_data),
            Self::RectilinearGrid(d) => Some(&mut d.cell_data),
            Self::StructuredGrid(d) => Some(&mut d.cell_data),
            Self::UnstructuredGrid(d) => Some(&mut d.cell_data),
            Self::MultiBlock(_) => None,
        }
    }

    pub fn field_data(&self) -> Option<&FieldData> {
        match self {
            Self::PolyData(d) => Some(&d.field_data),
            Self::ImageData(d) => Some(&d.field_data),
            Self::RectilinearGrid(d) => Some(&d.field_data),
            Self::StructuredGrid(d) => Some(&d.field_data),
            Self::UnstructuredGrid(d) => Some(&d.field_data),
            Self::MultiBlock(_) => None,
        }
    }

    pub fn field_data_mut(&mut self) -> Option<&mut FieldData> {
        match self {
            Self::PolyData(d) => Some(&mut d.field_data),
            Self::ImageData(d) => Some(&mut d.field_data),
            Self::RectilinearGrid(d) => Some(&mut d.field_data),
            Self::StructuredGrid(d) => Some(&mut d.field_data),
            Self::UnstructuredGrid(d) => Some(&mut d.field_data),
            Self::MultiBlock(_) => None,
        }
    }

    /// Approximate in-memory footprint in bytes for ParaView Information tab.
    pub fn memory_bytes(&self) -> usize {
        let field_bytes = |f: &FieldData| -> usize {
            f.arrays()
                .iter()
                .map(|a| a.data.len() * a.data.scalar_type().byte_size())
                .sum()
        };
        match self {
            Self::PolyData(d) => {
                d.points.len() * 12
                    + d.verts.len() * 4
                    + d.lines.iter().map(|l| l.len() * 4).sum::<usize>()
                    + (d.polys.connectivity().len() + d.polys.offsets().len()) * 4
                    + d.strips.iter().map(|s| s.len() * 4).sum::<usize>()
                    + field_bytes(&d.point_data)
                    + field_bytes(&d.cell_data)
                    + field_bytes(&d.field_data)
            }
            Self::ImageData(d) => {
                field_bytes(&d.point_data) + field_bytes(&d.cell_data) + field_bytes(&d.field_data)
            }
            Self::RectilinearGrid(d) => {
                (d.x_coords.len() + d.y_coords.len() + d.z_coords.len()) * 4
                    + field_bytes(&d.point_data)
                    + field_bytes(&d.cell_data)
                    + field_bytes(&d.field_data)
            }
            Self::StructuredGrid(d) => {
                d.points.len() * 12
                    + field_bytes(&d.point_data)
                    + field_bytes(&d.cell_data)
                    + field_bytes(&d.field_data)
            }
            Self::UnstructuredGrid(d) => {
                d.points.len() * 12
                    + d.connectivity.len() * 4
                    + d.offsets.len() * 4
                    + d.cell_types.len()
                    + field_bytes(&d.point_data)
                    + field_bytes(&d.cell_data)
                    + field_bytes(&d.field_data)
            }
            Self::MultiBlock(mb) => mb.blocks.iter().map(|(_, b)| b.memory_bytes()).sum(),
        }
    }

    pub fn as_poly_data(&self) -> Option<&PolyData> {
        if let Self::PolyData(p) = self {
            Some(p)
        } else {
            None
        }
    }

    pub fn as_image_data(&self) -> Option<&ImageData> {
        if let Self::ImageData(i) = self {
            Some(i)
        } else {
            None
        }
    }

    pub fn as_unstructured_grid(&self) -> Option<&UnstructuredGrid> {
        if let Self::UnstructuredGrid(u) = self {
            Some(u)
        } else {
            None
        }
    }
}

impl From<PolyData> for DataSet {
    fn from(value: PolyData) -> Self {
        Self::PolyData(value)
    }
}

impl From<ImageData> for DataSet {
    fn from(value: ImageData) -> Self {
        Self::ImageData(value)
    }
}

impl From<RectilinearGrid> for DataSet {
    fn from(value: RectilinearGrid) -> Self {
        Self::RectilinearGrid(value)
    }
}

impl From<StructuredGrid> for DataSet {
    fn from(value: StructuredGrid) -> Self {
        Self::StructuredGrid(value)
    }
}

impl From<UnstructuredGrid> for DataSet {
    fn from(value: UnstructuredGrid) -> Self {
        Self::UnstructuredGrid(value)
    }
}

impl From<MultiBlockDataSet> for DataSet {
    fn from(value: MultiBlockDataSet) -> Self {
        Self::MultiBlock(value)
    }
}

fn min_max_slice(vals: &[f32]) -> (f32, f32) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in vals {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}
