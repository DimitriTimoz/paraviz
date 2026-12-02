//! Procedural polygonal geometric sources (`SphereSource`, `CubeSource`, `ConeSource`,
//! `CylinderSource`, `PlaneSource`, `LineSource`, `ArrowSource`).

use glam::{Quat, Vec3};
use paraviz_core::{ArrayData, DataArray, DataSet, PipelineError, PolyData, Source};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Procedural UV sphere source (equivalent to `vtkSphereSource`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SphereSource {
    pub center: [f32; 3],
    pub radius: f32,
    pub theta_resolution: usize,
    pub phi_resolution: usize,
}

impl Default for SphereSource {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            radius: 0.5,
            theta_resolution: 8,
            phi_resolution: 8,
        }
    }
}

impl SphereSource {
    pub fn build(&self) -> PolyData {
        let n_theta = self.theta_resolution.max(3);
        let n_phi = self.phi_resolution.max(3);
        let c = Vec3::from_array(self.center);
        let r = self.radius;

        // vtkSphereSource layout: single points at the +Z/-Z poles, then
        // (phi_resolution - 2) rings of theta_resolution points (no seam
        // duplicate), all cells triangles.
        let mut points: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        points.push((c + Vec3::new(0.0, 0.0, r)).to_array());
        normals.push([0.0, 0.0, 1.0]);
        points.push((c + Vec3::new(0.0, 0.0, -r)).to_array());
        normals.push([0.0, 0.0, -1.0]);
        let pole_top = 0u32;
        let pole_bot = 1u32;

        let n_rings = n_phi.saturating_sub(2);
        let ring_start = points.len() as u32;
        for j in 1..=n_rings {
            let phi = PI * j as f32 / (n_phi - 1) as f32;
            let (sin_phi, cos_phi) = phi.sin_cos();
            for i in 0..n_theta {
                let theta = TAU * i as f32 / n_theta as f32;
                let n = Vec3::new(sin_phi * theta.cos(), sin_phi * theta.sin(), cos_phi);
                points.push((c + n * r).to_array());
                normals.push(n.to_array());
            }
        }
        let ring = |j: usize| ring_start + (j - 1) as u32 * n_theta as u32;

        let mut polys = paraviz_core::CellList::new();
        polys.reserve_exact_triangles(2 * n_theta * n_rings.max(1));
        for i in 0..n_theta {
            let i1 = (i + 1) % n_theta;
            polys.push_triangle([pole_top, ring(1) + i as u32, ring(1) + i1 as u32]);
        }
        for j in 1..n_rings {
            for i in 0..n_theta {
                let i1 = (i + 1) % n_theta;
                let a = ring(j) + i as u32;
                let b = ring(j) + i1 as u32;
                let cc = ring(j + 1) + i1 as u32;
                let d = ring(j + 1) + i as u32;
                polys.push_triangle([a, b, cc]);
                polys.push_triangle([a, cc, d]);
            }
        }
        if n_rings >= 1 {
            for i in 0..n_theta {
                let i1 = (i + 1) % n_theta;
                polys.push_triangle([
                    ring(n_rings) + i as u32,
                    ring(n_rings) + i1 as u32,
                    pole_bot,
                ]);
            }
        }

        let mut pd = PolyData {
            points,
            polys,
            ..Default::default()
        };
        pd.point_data
            .set_normals(DataArray::vectors_f32("Normals", normals));
        pd
    }
}

impl Source for SphereSource {
    fn name(&self) -> &str {
        "SphereSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}

/// Procedural axis-aligned box / cube source (equivalent to `vtkCubeSource`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CubeSource {
    pub center: [f32; 3],
    pub lengths: [f32; 3],
}

impl Default for CubeSource {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            lengths: [1.0, 1.0, 1.0],
        }
    }
}

impl CubeSource {
    pub fn build(&self) -> PolyData {
        let hx = self.lengths[0] * 0.5;
        let hy = self.lengths[1] * 0.5;
        let hz = self.lengths[2] * 0.5;
        let c = Vec3::from_array(self.center);

        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([1.0, 0.0, 0.0], [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]]),
            ([-1.0, 0.0, 0.0], [[-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz], [-hx, -hy, -hz]]),
            ([0.0, 1.0, 0.0], [[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]]),
            ([0.0, -1.0, 0.0], [[-hx, -hy, hz], [-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz]]),
            ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
            ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
        ];

        let mut points = Vec::with_capacity(24);
        let mut normals = Vec::with_capacity(24);
        let mut face_ids = Vec::with_capacity(24);
        let mut polys = Vec::with_capacity(12);

        for (fid, (n, corners)) in faces.iter().enumerate() {
            let base = points.len() as u32;
            for corner in corners {
                points.push((c + Vec3::from_array(*corner)).to_array());
                normals.push(*n);
                face_ids.push(fid as f32);
            }
            polys.push(vec![base, base + 1, base + 2]);
            polys.push(vec![base, base + 2, base + 3]);
        }

        let mut pd = PolyData {
            points,
            polys: polys.into(),
            ..Default::default()
        };
        pd.point_data
            .set_normals(DataArray::vectors_f32("Normals", normals));
        pd.point_data
            .set_scalars(DataArray::scalars_f32("FaceId", face_ids));
        pd
    }
}

impl Source for CubeSource {
    fn name(&self) -> &str {
        "CubeSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}

/// Procedural cone source (equivalent to `vtkConeSource`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConeSource {
    pub center: [f32; 3],
    pub direction: [f32; 3],
    pub height: f32,
    pub radius: f32,
    pub resolution: usize,
    pub capping: bool,
}

impl Default for ConeSource {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            direction: [1.0, 0.0, 0.0],
            height: 1.0,
            radius: 0.5,
            resolution: 6,
            capping: true,
        }
    }
}

impl ConeSource {
    pub fn build(&self) -> PolyData {
        let res = self.resolution.max(3);
        let dir = Vec3::from_array(self.direction).normalize_or(Vec3::X);
        let rot = Quat::from_rotation_arc(Vec3::X, dir);
        let center = Vec3::from_array(self.center);

        let apex = center + rot * Vec3::new(self.height * 0.5, 0.0, 0.0);

        let mut points = Vec::new();
        let mut polys = Vec::new();

        let apex_idx = 0u32;
        points.push(apex.to_array());

        for i in 0..res {
            let ang = (i as f32 / res as f32) * TAU;
            let local = Vec3::new(-self.height * 0.5, self.radius * ang.cos(), self.radius * ang.sin());
            points.push((center + rot * local).to_array());
        }

        for i in 0..res {
            let b0 = 1 + i as u32;
            let b1 = 1 + ((i + 1) % res) as u32;
            polys.push(vec![apex_idx, b0, b1]);
        }

        if self.capping {
            // base cap as a single n-gon (shares the base ring, no center point)
            polys.push((1..=res as u32).collect());
        }

        PolyData {
            points,
            polys: polys.into(),
            ..Default::default()
        }
    }
}

impl Source for ConeSource {
    fn name(&self) -> &str {
        "ConeSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}

/// Procedural cylinder source aligned along Y axis by default (equivalent to `vtkCylinderSource`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CylinderSource {
    pub center: [f32; 3],
    pub height: f32,
    pub radius: f32,
    pub resolution: usize,
    pub capping: bool,
}

impl Default for CylinderSource {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            height: 1.0,
            radius: 0.5,
            resolution: 6,
            capping: true,
        }
    }
}

impl CylinderSource {
    pub fn build(&self) -> PolyData {
        let res = self.resolution.max(3);
        let c = Vec3::from_array(self.center);
        let hy = self.height * 0.5;

        let mut points = Vec::new();
        let mut normals = Vec::new();
        let mut tcoords = Vec::new();
        let mut polys = Vec::new();

        // side wall: bottom + top ring (interleaved), side quads
        for i in 0..res {
            let ang = (i as f32 / res as f32) * TAU;
            let x = self.radius * ang.cos();
            let z = self.radius * ang.sin();
            points.push((c + Vec3::new(x, -hy, z)).to_array());
            points.push((c + Vec3::new(x, hy, z)).to_array());
            normals.push([ang.cos(), 0.0, ang.sin()]);
            normals.push([ang.cos(), 0.0, ang.sin()]);
            let u = (2.0 * i as f32 / res as f32 - 1.0).abs(); // matches vtkCylinderSource TCoords
            tcoords.push(u);
            tcoords.push(0.0);
            tcoords.push(u);
            tcoords.push(1.0);
        }

        for i in 0..res {
            let next = (i + 1) % res;
            let b0 = (2 * i) as u32;
            let t0 = (2 * i + 1) as u32;
            let b1 = (2 * next) as u32;
            let t1 = (2 * next + 1) as u32;
            polys.push(vec![b0, b1, t1, t0]);
        }

        if self.capping {
            // caps duplicate the ring points and are single n-gons; their
            // TCoords are the (x, z) coordinates (vtkCylinderSource behavior)
            let bot_ring = points.len() as u32;
            for i in 0..res {
                let ang = (i as f32 / res as f32) * TAU;
                let x = self.radius * ang.cos();
                let z = self.radius * ang.sin();
                points.push((c + Vec3::new(x, -hy, z)).to_array());
                normals.push([0.0, -1.0, 0.0]);
                tcoords.push(x);
                tcoords.push(z);
            }
            let top_ring = points.len() as u32;
            for i in 0..res {
                let ang = (i as f32 / res as f32) * TAU;
                let x = self.radius * ang.cos();
                let z = self.radius * ang.sin();
                points.push((c + Vec3::new(x, hy, z)).to_array());
                normals.push([0.0, 1.0, 0.0]);
                tcoords.push(x);
                tcoords.push(z);
            }
            polys.push((bot_ring..bot_ring + res as u32).rev().collect());
            polys.push((top_ring..top_ring + res as u32).collect());
        }

        let mut pd = PolyData {
            points,
            polys: polys.into(),
            ..Default::default()
        };
        pd.point_data
            .set_normals(DataArray::vectors_f32("Normals", normals));
        pd.point_data
            .add_array(DataArray::new("TCoords", 2, ArrayData::F32(tcoords)));
        pd
    }
}

impl Source for CylinderSource {
    fn name(&self) -> &str {
        "CylinderSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}

/// Procedural subdivided plane source (equivalent to `vtkPlaneSource`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaneSource {
    pub origin: [f32; 3],
    pub point1: [f32; 3],
    pub point2: [f32; 3],
    pub x_resolution: usize,
    pub y_resolution: usize,
}

impl Default for PlaneSource {
    fn default() -> Self {
        Self {
            origin: [-0.5, -0.5, 0.0],
            point1: [0.5, -0.5, 0.0],
            point2: [-0.5, 0.5, 0.0],
            x_resolution: 1,
            y_resolution: 1,
        }
    }
}

impl PlaneSource {
    pub fn build(&self) -> PolyData {
        let nx = self.x_resolution.max(1);
        let ny = self.y_resolution.max(1);
        let o = Vec3::from_array(self.origin);
        let u_vec = Vec3::from_array(self.point1) - o;
        let v_vec = Vec3::from_array(self.point2) - o;
        let normal = u_vec.cross(v_vec).normalize_or(Vec3::Z).to_array();

        let mut points = Vec::with_capacity((nx + 1) * (ny + 1));
        let mut normals = Vec::with_capacity((nx + 1) * (ny + 1));
        let mut tex = Vec::with_capacity((nx + 1) * (ny + 1));
        let mut polys = Vec::with_capacity(nx * ny);

        for j in 0..=ny {
            let v = j as f32 / ny as f32;
            for i in 0..=nx {
                let u = i as f32 / nx as f32;
                let p = o + u_vec * u + v_vec * v;
                points.push(p.to_array());
                normals.push(normal);
                tex.push(u);
                tex.push(v);
            }
        }

        let row = nx + 1;
        for j in 0..ny {
            for i in 0..nx {
                let a = (j * row + i) as u32;
                let b = (j * row + i + 1) as u32;
                let c = ((j + 1) * row + i + 1) as u32;
                let d = ((j + 1) * row + i) as u32;
                polys.push(vec![a, b, c, d]);
            }
        }

        let mut pd = PolyData {
            points,
            polys: polys.into(),
            ..Default::default()
        };
        pd.point_data
            .set_normals(DataArray::vectors_f32("Normals", normals));
        pd.point_data
            .add_array(DataArray::new("TextureCoordinates", 2, ArrayData::F32(tex)));
        pd
    }
}

impl Source for PlaneSource {
    fn name(&self) -> &str {
        "PlaneSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}

/// Procedural line segment source (equivalent to `vtkLineSource`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineSource {
    pub point1: [f32; 3],
    pub point2: [f32; 3],
    pub resolution: usize,
}

impl Default for LineSource {
    fn default() -> Self {
        Self {
            point1: [-0.5, 0.0, 0.0],
            point2: [0.5, 0.0, 0.0],
            resolution: 6,
        }
    }
}

impl LineSource {
    pub fn build(&self) -> PolyData {
        let n = self.resolution.max(1);
        let p1 = Vec3::from_array(self.point1);
        let p2 = Vec3::from_array(self.point2);
        let mut points = Vec::with_capacity(n + 1);
        let mut line = Vec::with_capacity(n + 1);
        let mut tcoords = Vec::with_capacity((n + 1) * 2);
        for i in 0..=n {
            let t = i as f32 / n as f32;
            points.push(p1.lerp(p2, t).to_array());
            line.push(i as u32);
            tcoords.push(t);
            tcoords.push(0.0);
        }
        let mut pd = PolyData {
            points,
            lines: vec![line],
            ..Default::default()
        };
        pd.point_data.add_array(DataArray::new(
            "Texture Coordinates",
            2,
            ArrayData::F32(tcoords),
        ));
        pd
    }
}

impl Source for LineSource {
    fn name(&self) -> &str {
        "LineSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}

/// Procedural 3D arrow source pointing along +X from origin `(0,0,0)` to `(1,0,0)`
/// (equivalent to `vtkArrowSource`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrowSource {
    pub tip_length: f32,
    pub tip_radius: f32,
    pub tip_resolution: usize,
    pub shaft_radius: f32,
    pub shaft_resolution: usize,
}

impl Default for ArrowSource {
    fn default() -> Self {
        Self {
            tip_length: 0.35,
            tip_radius: 0.10,
            tip_resolution: 6,
            shaft_radius: 0.03,
            shaft_resolution: 6,
        }
    }
}

impl ArrowSource {
    pub fn build(&self) -> PolyData {
        let shaft_len = (1.0 - self.tip_length).max(0.05);
        let s_res = self.shaft_resolution.max(4);
        let t_res = self.tip_resolution.max(4);

        let mut points = Vec::new();
        let mut polys = Vec::new();

        // Shaft cylinder from x = 0 to x = shaft_len
        for i in 0..s_res {
            let ang = (i as f32 / s_res as f32) * TAU;
            let y = self.shaft_radius * ang.cos();
            let z = self.shaft_radius * ang.sin();
            points.push([0.0, y, z]);
            points.push([shaft_len, y, z]);
        }
        for i in 0..s_res {
            let next = (i + 1) % s_res;
            let a = (2 * i) as u32;
            let b = (2 * i + 1) as u32;
            let c = (2 * next + 1) as u32;
            let d = (2 * next) as u32;
            polys.push(vec![a, d, c]);
            polys.push(vec![a, c, b]);
        }

        // Tip cone from x = shaft_len to x = 1.0
        let tip_base_start = points.len() as u32;
        for i in 0..t_res {
            let ang = (i as f32 / t_res as f32) * TAU;
            let y = self.tip_radius * ang.cos();
            let z = self.tip_radius * ang.sin();
            points.push([shaft_len, y, z]);
        }
        let apex_idx = points.len() as u32;
        points.push([1.0, 0.0, 0.0]);
        let cap_idx = points.len() as u32;
        points.push([shaft_len, 0.0, 0.0]);

        for i in 0..t_res {
            let next = (i + 1) % t_res;
            let b0 = tip_base_start + i as u32;
            let b1 = tip_base_start + next as u32;
            polys.push(vec![apex_idx, b1, b0]);
            polys.push(vec![cap_idx, b0, b1]);
        }

        let mut pd = PolyData {
            points,
            polys: polys.into(),
            ..Default::default()
        };
        let _ = &mut pd;
        pd
    }
}

impl Source for ArrowSource {
    fn name(&self) -> &str {
        "ArrowSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}

/// Procedural annular disk source in the XY plane (equivalent to `vtkDiskSource`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiskSource {
    pub inner_radius: f32,
    pub outer_radius: f32,
    pub radial_resolution: usize,
    pub circum_resolution: usize,
}

impl Default for DiskSource {
    fn default() -> Self {
        Self {
            inner_radius: 0.5,
            outer_radius: 1.0,
            radial_resolution: 8,
            circum_resolution: 8,
        }
    }
}

impl DiskSource {
    pub fn build(&self) -> PolyData {
        let nr = self.radial_resolution.max(1);
        let nc = self.circum_resolution.max(3);
        let r0 = self.inner_radius.max(0.0);
        let r1 = self.outer_radius.max(r0 + 1e-4);

        let mut points = Vec::with_capacity((nr + 1) * nc);
        let mut polys = Vec::with_capacity(nr * nc);

        for ir in 0..=nr {
            let t = ir as f32 / nr as f32;
            let r = r0 + (r1 - r0) * t;
            for ic in 0..nc {
                let ang = (ic as f32 / nc as f32) * TAU;
                points.push([r * ang.cos(), r * ang.sin(), 0.0]);
            }
        }

        for ir in 0..nr {
            for ic in 0..nc {
                let next = (ic + 1) % nc;
                let a = (ir * nc + ic) as u32;
                let b = (ir * nc + next) as u32;
                let c = ((ir + 1) * nc + next) as u32;
                let d = ((ir + 1) * nc + ic) as u32;
                polys.push(vec![a, b, c, d]);
            }
        }

        PolyData {
            points,
            polys: polys.into(),
            ..Default::default()
        }
    }
}

impl Source for DiskSource {
    fn name(&self) -> &str {
        "DiskSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}

/// Procedural parametric torus source with smooth analytical normals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TorusSource {
    pub center: [f32; 3],
    pub major_radius: f32,
    pub minor_radius: f32,
    pub major_resolution: usize,
    pub minor_resolution: usize,
}

impl Default for TorusSource {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            major_radius: 0.7,
            minor_radius: 0.25,
            major_resolution: 48,
            minor_resolution: 24,
        }
    }
}

impl TorusSource {
    pub fn build(&self) -> PolyData {
        let nu = self.major_resolution.max(6);
        let nv = self.minor_resolution.max(6);
        let c = Vec3::from_array(self.center);

        let mut points = Vec::with_capacity(nu * nv);
        let mut normals = Vec::with_capacity(nu * nv);
        let mut scalars = Vec::with_capacity(nu * nv);
        let mut polys = Vec::with_capacity(nu * nv * 2);

        for iu in 0..nu {
            let u = (iu as f32 / nu as f32) * TAU;
            let cu = u.cos();
            let su = u.sin();
            for iv in 0..nv {
                let v = (iv as f32 / nv as f32) * TAU;
                let cv = v.cos();
                let sv = v.sin();
                let n = Vec3::new(cu * cv, su * cv, sv);
                let p = c + Vec3::new(
                    (self.major_radius + self.minor_radius * cv) * cu,
                    (self.major_radius + self.minor_radius * cv) * su,
                    self.minor_radius * sv,
                );
                points.push(p.to_array());
                normals.push(n.to_array());
                scalars.push((u * 2.0).sin() * 0.5 + sv * 0.5);
            }
        }

        for iu in 0..nu {
            let iu_next = (iu + 1) % nu;
            for iv in 0..nv {
                let iv_next = (iv + 1) % nv;
                let a = (iu * nv + iv) as u32;
                let b = (iu_next * nv + iv) as u32;
                let c_idx = (iu_next * nv + iv_next) as u32;
                let d = (iu * nv + iv_next) as u32;
                polys.push(vec![a, b, c_idx]);
                polys.push(vec![a, c_idx, d]);
            }
        }

        let mut pd = PolyData {
            points,
            polys: polys.into(),
            ..Default::default()
        };
        pd.point_data
            .set_normals(DataArray::vectors_f32("Normals", normals));
        pd.point_data
            .set_scalars(DataArray::scalars_f32("Harmonic", scalars));
        pd
    }
}

impl Source for TorusSource {
    fn name(&self) -> &str {
        "TorusSource"
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok(DataSet::PolyData(self.build()))
    }
}
