//! Geometry-weighted integration of point and cell fields.

use glam::DVec3;
use paraviz_core::dataset::triangulate_polygon;
use paraviz_core::{
    ArrayData, CellType, DataArray, DataSet, FieldData, Filter, PipelineError, PolyData,
};
use serde::{Deserialize, Serialize};

/// Integrates the highest-dimensional cells and their point and cell fields.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct IntegrateVariablesFilter {
    /// Divides integrated cell attributes by the total measure.
    pub divide_cell_data_by_volume: bool,
}

impl IntegrateVariablesFilter {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Filter for IntegrateVariablesFilter {
    fn name(&self) -> &str {
        "IntegrateVariablesFilter"
    }

    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError> {
        let dimension = topological_dimension(input);
        let mut sums = Integral::default();
        sums.integrate(input, dimension)?;
        let center = if sums.measure > 0.0 {
            (sums.centroid / sums.measure).as_vec3().to_array()
        } else {
            input.bounds().center().to_array()
        };
        let mut out = PolyData::new();
        out.points.push(center);
        out.verts.push(0);
        out.point_data = sums.points.finish(1.0);
        let divisor = if self.divide_cell_data_by_volume && sums.measure > 0.0 {
            sums.measure
        } else {
            1.0
        };
        out.cell_data = sums.cells.finish(divisor);
        out.cell_data.set_scalars(DataArray::scalars_f64(
            ["Count", "Length", "Area", "Volume"][dimension as usize],
            vec![sums.measure],
        ));
        Ok(DataSet::PolyData(out))
    }
}

fn grid_dimension(dimensions: [usize; 3]) -> u8 {
    if dimensions.contains(&0) {
        return 0;
    }
    dimensions.into_iter().filter(|&size| size > 1).count() as u8
}

fn topological_dimension(dataset: &DataSet) -> u8 {
    match dataset {
        DataSet::PolyData(data) if !data.polys.is_empty() || !data.strips.is_empty() => 2,
        DataSet::PolyData(data) if !data.lines.is_empty() => 1,
        DataSet::PolyData(_) => 0,
        DataSet::ImageData(data) => grid_dimension(data.dimensions),
        DataSet::RectilinearGrid(data) => grid_dimension(data.dimensions()),
        DataSet::StructuredGrid(data) => grid_dimension(data.dimensions),
        DataSet::UnstructuredGrid(data) => data
            .cell_types
            .iter()
            .map(|kind| kind.dimension())
            .max()
            .unwrap_or(0),
        DataSet::MultiBlock(data) => data
            .blocks
            .iter()
            .map(|(_, block)| topological_dimension(block))
            .max()
            .unwrap_or(0),
    }
}

#[derive(Default)]
struct FieldIntegral(Vec<(String, Vec<f64>)>);

impl FieldIntegral {
    fn add(&mut self, field: &FieldData, tuples: &[usize], measure: f64) {
        let weight = measure / tuples.len() as f64;
        for array in field.arrays() {
            if tuples.iter().any(|&tuple| tuple >= array.num_tuples()) {
                continue;
            }
            let components = array.num_components;
            let index = self
                .0
                .iter()
                .position(|(name, values)| name == &array.name && values.len() == components);
            let sum = if let Some(index) = index {
                &mut self.0[index].1
            } else {
                self.0.push((array.name.clone(), vec![0.0; components]));
                &mut self.0.last_mut().unwrap().1
            };
            for &tuple in tuples {
                for (component, total) in sum.iter_mut().enumerate() {
                    *total += array.data.get_f64(tuple * components + component) * weight;
                }
            }
        }
    }

    fn finish(self, divisor: f64) -> FieldData {
        let mut field = FieldData::new();
        for (name, mut values) in self.0 {
            for value in &mut values {
                *value /= divisor;
            }
            field.add_array(DataArray::new(name, values.len(), ArrayData::F64(values)));
        }
        field
    }
}

#[derive(Default)]
struct Integral {
    measure: f64,
    centroid: DVec3,
    points: FieldIntegral,
    cells: FieldIntegral,
}

struct Primitive<'a> {
    point_data: &'a FieldData,
    cell_data: &'a FieldData,
    cell: usize,
}

impl Integral {
    fn add(&mut self, data: &Primitive<'_>, points: &[usize], measure: f64, center: DVec3) {
        if measure <= 0.0 || !measure.is_finite() || !center.is_finite() {
            return;
        }
        self.measure += measure;
        self.centroid += center * measure;
        self.points.add(data.point_data, points, measure);
        self.cells.add(data.cell_data, &[data.cell], measure);
    }

    fn simplex<const N: usize>(
        &mut self,
        data: &Primitive<'_>,
        points: [usize; N],
        coords: [DVec3; N],
    ) {
        let measure = match coords.as_slice() {
            [a] if a.is_finite() => 1.0,
            [a, b] => a.distance(*b),
            [a, b, c] => (*b - *a).cross(*c - *a).length() * 0.5,
            [a, b, c, d] => (*b - *a).dot((*c - *a).cross(*d - *a)).abs() / 6.0,
            _ => 0.0,
        };
        self.add(
            data,
            &points,
            measure,
            coords.into_iter().sum::<DVec3>() / N as f64,
        );
    }

    fn explicit<const N: usize>(
        &mut self,
        data: &Primitive<'_>,
        points: &[[f32; 3]],
        indices: [u32; N],
    ) -> Result<(), PipelineError> {
        let indices = indices.map(|value| value as usize);
        let mut coords = [DVec3::ZERO; N];
        for (coord, id) in coords.iter_mut().zip(indices) {
            let value = points.get(id).ok_or_else(|| {
                PipelineError::ExecutionFailed("Invalid point index in Integrate Variables".into())
            })?;
            *coord = DVec3::from_array(value.map(f64::from));
        }
        self.simplex(data, indices, coords);
        Ok(())
    }

    fn integrate(&mut self, set: &DataSet, dimension: u8) -> Result<(), PipelineError> {
        if topological_dimension(set) != dimension {
            return Ok(());
        }
        match set {
            DataSet::MultiBlock(blocks) => {
                for (_, block) in &blocks.blocks {
                    self.integrate(block, dimension)?;
                }
            }
            DataSet::PolyData(mesh) => {
                let mut cell = Primitive {
                    point_data: &mesh.point_data,
                    cell_data: &mesh.cell_data,
                    cell: 0,
                };
                if dimension == 0 {
                    for &index in &mesh.verts {
                        self.explicit(&cell, &mesh.points, [index])?;
                        cell.cell += 1;
                    }
                } else if dimension == 1 {
                    cell.cell = mesh.verts.len();
                    for line in &mesh.lines {
                        for segment in line.windows(2) {
                            self.explicit(&cell, &mesh.points, [segment[0], segment[1]])?;
                        }
                        cell.cell += 1;
                    }
                } else {
                    cell.cell = mesh.verts.len() + mesh.lines.len();
                    let mut triangles = Vec::new();
                    for poly in &mesh.polys {
                        triangulate_polygon(&mesh.points, poly, &mut triangles);
                        for triangle in triangles.drain(..) {
                            self.explicit(&cell, &mesh.points, triangle)?;
                        }
                        cell.cell += 1;
                    }
                    for strip in &mesh.strips {
                        for w in strip.windows(3) {
                            self.explicit(&cell, &mesh.points, [w[0], w[1], w[2]])?;
                        }
                        cell.cell += 1;
                    }
                }
            }
            DataSet::UnstructuredGrid(mesh) => {
                let mut cell = Primitive {
                    point_data: &mesh.point_data,
                    cell_data: &mesh.cell_data,
                    cell: 0,
                };
                let mut triangles = Vec::new();
                for (id, &kind) in mesh
                    .cell_types
                    .iter()
                    .enumerate()
                    .filter(|(_, kind)| kind.dimension() == dimension)
                {
                    cell.cell = id;
                    let pts = mesh
                        .offsets
                        .get(id..id + 2)
                        .and_then(|offsets| {
                            mesh.connectivity
                                .get(offsets[0] as usize..offsets[1] as usize)
                        })
                        .ok_or_else(|| {
                            PipelineError::ExecutionFailed(
                                "Invalid cell offsets in Integrate Variables".into(),
                            )
                        })?;
                    match kind {
                        CellType::Vertex | CellType::PolyVertex => {
                            for &index in pts {
                                self.explicit(&cell, &mesh.points, [index])?;
                            }
                        }
                        CellType::QuadraticEdge if pts.len() == 3 => {
                            self.explicit(&cell, &mesh.points, [pts[0], pts[2]])?;
                            self.explicit(&cell, &mesh.points, [pts[2], pts[1]])?;
                        }
                        CellType::Line | CellType::PolyLine => {
                            for segment in pts.windows(2) {
                                self.explicit(&cell, &mesh.points, [segment[0], segment[1]])?;
                            }
                        }
                        CellType::TriangleStrip => {
                            for w in pts.windows(3) {
                                self.explicit(&cell, &mesh.points, [w[0], w[1], w[2]])?;
                            }
                        }
                        CellType::Pixel if pts.len() == 4 => {
                            self.explicit(&cell, &mesh.points, [pts[0], pts[1], pts[3]])?;
                            self.explicit(&cell, &mesh.points, [pts[0], pts[3], pts[2]])?;
                        }
                        CellType::Triangle | CellType::Polygon | CellType::Quad => {
                            triangulate_polygon(&mesh.points, pts, &mut triangles);
                            for triangle in triangles.drain(..) {
                                self.explicit(&cell, &mesh.points, triangle)?;
                            }
                        }
                        _ if dimension == 3
                            && (!kind.is_higher_order() || kind == CellType::QuadraticTetra) =>
                        {
                            let tetrahedra = kind.tetrahedra();
                            if tetrahedra.is_empty()
                                || tetrahedra.iter().flatten().any(|&index| index >= pts.len())
                            {
                                return Err(unsupported_cell(kind));
                            }
                            for tetra in tetrahedra {
                                self.explicit(&cell, &mesh.points, tetra.map(|index| pts[index]))?;
                            }
                        }
                        _ => return Err(unsupported_cell(kind)),
                    }
                }
            }
            DataSet::ImageData(grid) => self.grid(set, grid.dimensions, false, |i| {
                DVec3::from_array(std::array::from_fn(|axis| {
                    grid.origin[axis] + i[axis] as f64 * grid.spacing[axis]
                }))
            }),
            DataSet::RectilinearGrid(grid) => {
                self.grid(set, grid.dimensions(), false, |[i, j, k]| {
                    DVec3::new(
                        grid.x_coords[i] as f64,
                        grid.y_coords[j] as f64,
                        grid.z_coords[k] as f64,
                    )
                })
            }
            DataSet::StructuredGrid(grid) => {
                if grid
                    .dimensions
                    .into_iter()
                    .try_fold(1usize, usize::checked_mul)
                    != Some(grid.points.len())
                {
                    return Err(PipelineError::ExecutionFailed(
                        "Structured grid dimensions do not match point count".into(),
                    ));
                }
                self.grid(set, grid.dimensions, true, |[i, j, k]| {
                    DVec3::from_array(grid.points[grid.point_index(i, j, k)].map(f64::from))
                });
            }
        }
        Ok(())
    }

    fn grid(
        &mut self,
        dataset: &DataSet,
        dimensions: [usize; 3],
        curved: bool,
        point: impl Fn([usize; 3]) -> DVec3,
    ) {
        if dimensions.contains(&0) {
            return;
        }
        let [nx, ny, _] = dimensions;
        let [cx, cy, cz] = dimensions.map(|size| (size - 1).max(1));
        let axes: Vec<_> = (0..3).filter(|&axis| dimensions[axis] > 1).collect();
        let corners = 1 << axes.len();
        let parity_tets = curved.then(|| {
            [
                CellType::Voxel.tetrahedra_with_parity(false),
                CellType::Voxel.tetrahedra_with_parity(true),
            ]
        });
        let mut cell = Primitive {
            point_data: dataset.point_data().unwrap(),
            cell_data: dataset.cell_data().unwrap(),
            cell: 0,
        };
        for k in 0..cz {
            for j in 0..cy {
                for i in 0..cx {
                    let mut indexes = [0; 8];
                    let mut coords = [DVec3::ZERO; 8];
                    for corner in 0..corners {
                        let mut at = [i, j, k];
                        for (bit, &axis) in axes.iter().enumerate() {
                            at[axis] += (corner >> bit) & 1;
                        }
                        indexes[corner] = at[0] + nx * (at[1] + ny * at[2]);
                        coords[corner] = point(at);
                    }
                    if !curved {
                        let delta = (coords[corners - 1] - coords[0]).abs();
                        let measure = axes.iter().map(|&axis| delta[axis]).product();
                        self.add(
                            &cell,
                            &indexes[..corners],
                            measure,
                            (coords[corners - 1] + coords[0]) * 0.5,
                        );
                    } else {
                        match axes.len() {
                            0 => self.simplex(&cell, [indexes[0]], [coords[0]]),
                            1 => self.simplex(
                                &cell,
                                [indexes[0], indexes[1]],
                                [coords[0], coords[1]],
                            ),
                            2 => {
                                for tri in [[0, 1, 3], [0, 3, 2]] {
                                    self.simplex(
                                        &cell,
                                        tri.map(|n| indexes[n]),
                                        tri.map(|n| coords[n]),
                                    );
                                }
                            }
                            _ => {
                                for tet in &parity_tets.as_ref().unwrap()[(i + j + k) % 2] {
                                    self.simplex(
                                        &cell,
                                        tet.map(|n| indexes[n]),
                                        tet.map(|n| coords[n]),
                                    );
                                }
                            }
                        }
                    }
                    cell.cell += 1;
                }
            }
        }
    }
}

fn unsupported_cell(kind: CellType) -> PipelineError {
    PipelineError::ExecutionFailed(format!("Cannot integrate cell type {kind:?}"))
}
