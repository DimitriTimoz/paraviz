//! WebGPU Compute Marching Cubes engine (`GpuContourEngine`) extracting watertight
//! isosurfaces directly on the GPU from [`ImageData`] scalar grids into [`PolyData`].

use crate::fxhash::FxHashMap;
use crate::renderer::RenderError;
use bytemuck::{Pod, Zeroable};
use paraviz_core::{ArrayData, DataArray, ImageData, PolyData};
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct McUniforms {
    dims: [u32; 4],
    origin: [f32; 4],
    spacing: [f32; 4],
    cell_start: [u32; 4],
    cell_size: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMcVertex {
    position_scalar: [f32; 4],
    normal: [f32; 3],
    boundary_edge: u32,
}

const WORKGROUP: [u32; 3] = [32, 2, 1];
const VERTEX_BYTES: u64 = size_of::<GpuMcVertex>() as u64;
const TRIANGLE_BYTES: u64 = size_of::<[u32; 3]>() as u64;
const POINT_EDGE_BYTES: u64 = size_of::<[u32; 3]>() as u64;

#[derive(Clone, Copy)]
struct CellRegion {
    start: [u32; 3],
    size: [u32; 3],
}

impl CellRegion {
    fn split(self) -> Option<[Self; 2]> {
        let axis = (0..3).max_by_key(|&axis| self.size[axis]).unwrap();
        let half = self.size[axis] / 2;
        if half == 0 {
            return None;
        }
        let mut a = self;
        let mut b = self;
        a.size[axis] = half;
        b.start[axis] += half;
        b.size[axis] -= half;
        Some([a, b])
    }
    fn dimensions(self) -> [u32; 3] {
        self.size.map(|extent| extent + 1)
    }

    fn cells(self) -> u64 {
        self.size.into_iter().map(u64::from).product()
    }

    fn edge_bytes(self) -> u64 {
        self.dimensions()
            .into_iter()
            .map(u64::from)
            .product::<u64>()
            * POINT_EDGE_BYTES
    }
}

struct ContourMesh {
    poly: PolyData,
    normals: Vec<f32>,
    scalars: Vec<f32>,
    boundary_vertices: FxHashMap<u32, u32>,
    remap: Vec<u32>,
}

impl ContourMesh {
    fn append(&mut self, vertices: &[GpuMcVertex], triangles: &[[u32; 3]], tiled: bool) {
        self.poly.points.reserve(vertices.len());
        self.normals.reserve(vertices.len() * 3);
        self.scalars.reserve(vertices.len());
        self.poly.polys.reserve_triangles(triangles.len());

        if tiled && !self.poly.points.is_empty() {
            // Only edges tangent to an internal tile face can occur in two tiles.
            self.remap.clear();
            self.remap.reserve(vertices.len());
            for vertex in vertices {
                let id = self.poly.points.len() as u32;
                if vertex.boundary_edge != 0 {
                    let existing = self
                        .boundary_vertices
                        .entry(vertex.boundary_edge)
                        .or_insert(id);
                    if *existing != id {
                        self.remap.push(*existing);
                        continue;
                    }
                }
                self.remap.push(id);
                let [x, y, z, scalar] = vertex.position_scalar;
                self.poly.points.push([x, y, z]);
                self.normals.extend_from_slice(&vertex.normal);
                self.scalars.push(scalar);
            }
            for triangle in triangles {
                self.poly
                    .polys
                    .push_triangle(triangle.map(|id| self.remap[id as usize]));
            }
        } else {
            for (id, vertex) in vertices.iter().enumerate() {
                if tiled && vertex.boundary_edge != 0 {
                    self.boundary_vertices
                        .insert(vertex.boundary_edge, id as u32);
                }
                let [x, y, z, scalar] = vertex.position_scalar;
                self.poly.points.push([x, y, z]);
                self.normals.extend_from_slice(&vertex.normal);
                self.scalars.push(scalar);
            }
            self.poly.polys.extend_triangles(triangles);
        }
    }
}

pub(crate) fn contour_device_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    if adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu {
        adapter.features() & wgpu::Features::MAPPABLE_PRIMARY_BUFFERS
    } else {
        wgpu::Features::empty()
    }
}

/// GPU Marching Cubes contour engine using two WebGPU compute passes.
pub struct GpuContourEngine {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgl: wgpu::BindGroupLayout,
    vertex_pipeline: wgpu::ComputePipeline,
    triangle_pipeline: wgpu::ComputePipeline,
    cases: wgpu::Buffer,
}

impl GpuContourEngine {
    /// Initializes a standalone headless [`GpuContourEngine`].
    pub fn new_headless() -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|_| RenderError::NoAdapter)?;

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("paraviz-compute-device"),
                required_features: contour_device_features(&adapter),
                required_limits: wgpu::Limits::default(),
                experimental_features: Default::default(),
                memory_hints: Default::default(),
                trace: Default::default(),
            }))?;

        Ok(Self::from_device(Arc::new(device), Arc::new(queue)))
    }

    /// Creates a [`GpuContourEngine`] sharing an existing WebGPU `Device` and `Queue`.
    pub fn from_device(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("paraviz-mc-compute-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("compute_contour.wgsl").into()),
        });
        let entries = std::array::from_fn::<_, 7, _>(|binding| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if binding == 0 || binding == 2 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: binding == 1,
                    }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("paraviz-mc-bgl"),
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("paraviz-mc-pipeline-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let vertex_pipeline = pipeline("emit_vertices");
        let triangle_pipeline = pipeline("emit_triangles");

        // Pack each case into 15 four-bit edge IDs and a four-bit triangle count.
        // The shader reads two cases per aligned 16-byte uniform array element.
        let packed_cases = TRI_TABLE.map(|edges| {
            let mut packed = [0u32; 2];
            let mut corners = 0;
            for (i, edge) in edges.into_iter().take_while(|&edge| edge >= 0).enumerate() {
                packed[i / 8] |= (edge as u32) << ((i % 8) * 4);
                corners += 1;
            }
            packed[1] |= (corners / 3) << 28;
            packed
        });
        let cases = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("paraviz-mc-cases"),
            contents: bytemuck::cast_slice(&packed_cases),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        Self {
            device,
            queue,
            bgl,
            vertex_pipeline,
            triangle_pipeline,
            cases,
        }
    }

    fn upload_scalar_buffer(&self, arr: &DataArray) -> wgpu::Buffer {
        let converted;
        let values = if let ArrayData::F32(values) = &arr.data
            && arr.num_components == 1
        {
            values
        } else {
            converted = arr.to_scalar_f32(None);
            &converted
        };
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("paraviz-mc-scalars"),
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    /// Extracts an isosurface at `iso_value` from `image` (`field_name` or active scalars if empty)
    /// using GPU Marching Cubes, returning a welded [`PolyData`] with smooth normals
    /// and interpolated scalar values.
    pub fn contour_imagedata(
        &self,
        image: &ImageData,
        field_name: &str,
        iso_value: f64,
    ) -> Result<PolyData, RenderError> {
        let [nx, ny, nz] = image.dimensions;
        if nx < 2 || ny < 2 || nz < 2 {
            return Ok(PolyData::new());
        }

        let arr = if field_name.is_empty() {
            image.point_data.active_scalars_array()
        } else {
            image.point_data.get(field_name)
        };
        let arr = arr
            .ok_or_else(|| RenderError::Contour(format!("Missing scalar array '{field_name}'")))?;
        let limits = self.device.limits();
        let binding_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        // Share one staging buffer for vertex and triangle data.
        let output_bytes = binding_bytes.min(limits.max_buffer_size / 2);
        let max_capacity = [VERTEX_BYTES, TRIANGLE_BYTES]
            .map(|stride| (output_bytes / stride).min(u64::from(u32::MAX / 3)) as u32);
        if max_capacity.contains(&0) {
            return Err(RenderError::Contour(
                "GPU storage limit is too small for Marching Cubes".into(),
            ));
        }
        let point_count = [nx, ny, nz]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| RenderError::Contour("Grid point count overflow".into()))?;
        if point_count != arr.num_tuples()
            || point_count > (u32::MAX / 3) as usize
            || point_count as u64 > binding_bytes / 4
        {
            return Err(RenderError::Contour(
                "Invalid scalar count or volume exceeds the GPU storage binding limit".into(),
            ));
        }
        let iso_value = iso_value as f32;
        if !iso_value.is_finite() {
            return Err(RenderError::Contour(
                "Isovalue must be finite in GPU precision".into(),
            ));
        }
        let scalar_buf = self.upload_scalar_buffer(arr);
        let root = CellRegion {
            start: [0; 3],
            size: [(nx - 1) as u32, (ny - 1) as u32, (nz - 1) as u32],
        };
        // Prefer contiguous Z slabs. Divide the depth evenly so the scratch
        // buffer can be shared across slabs with minimal unused space.
        let plane_bytes = nx as u64 * ny as u64 * POINT_EDGE_BYTES;
        let slab_depth = (binding_bytes / plane_bytes)
            .saturating_sub(1)
            .min(u64::from(
                limits
                    .max_compute_workgroups_per_dimension
                    .saturating_sub(1),
            ))
            .min(u64::from(root.size[2])) as u32;
        let mut pending = if slab_depth == 0 {
            vec![root]
        } else {
            let depth = root.size[2].div_ceil(root.size[2].div_ceil(slab_depth));
            (0..root.size[2])
                .step_by(depth as usize)
                .rev()
                .map(|z| CellRegion {
                    start: [0, 0, z],
                    size: [root.size[0], root.size[1], depth.min(root.size[2] - z)],
                })
                .collect()
        };
        let mut mesh = ContourMesh {
            poly: PolyData::new(),
            normals: Vec::new(),
            scalars: Vec::new(),
            boundary_vertices: FxHashMap::default(),
            remap: Vec::new(),
        };

        let mut edges = None;
        while let Some(region) = pending.pop() {
            let points = region.dimensions();
            if region.edge_bytes() > binding_bytes
                || region.cells() > u64::from(u32::MAX / 5)
                || points.into_iter().zip(WORKGROUP).any(|(n, group)| {
                    n.div_ceil(group) > limits.max_compute_workgroups_per_dimension
                })
            {
                pending.extend(region.split().ok_or_else(|| {
                    RenderError::Contour("GPU storage or dispatch limit exceeded".into())
                })?);
                continue;
            }

            // Every referenced edge ID is rewritten by the first pass, so the
            // scratch buffer does not need to be cleared between tiles.
            let edge_bytes = region.edge_bytes();
            if edges
                .as_ref()
                .is_none_or(|buffer: &wgpu::Buffer| buffer.size() < edge_bytes)
            {
                edges = Some(self.buffer(
                    "paraviz-mc-point-edges",
                    edge_bytes,
                    wgpu::BufferUsages::STORAGE,
                ));
            }
            let edges = edges.as_ref().unwrap();
            // Grow to the measured output size for dense inputs or split again
            // if one buffer would exceed the binding limit.
            let cells = region.cells();
            let initial = [cells.div_ceil(10), cells.div_ceil(5)];
            let mut capacity =
                std::array::from_fn(|i| initial[i].min(u64::from(max_capacity[i])) as u32);
            let uniforms = McUniforms {
                dims: [nx as u32, ny as u32, nz as u32, 0],
                origin: [
                    image.origin[0] as f32,
                    image.origin[1] as f32,
                    image.origin[2] as f32,
                    0.0,
                ],
                spacing: [
                    image.spacing[0] as f32,
                    image.spacing[1] as f32,
                    image.spacing[2] as f32,
                    iso_value,
                ],
                cell_start: [region.start[0], region.start[1], region.start[2], 0],
                cell_size: [region.size[0], region.size[1], region.size[2], 0],
            };
            let tiled = region.size != root.size;
            loop {
                let counts = self.dispatch(
                    &uniforms,
                    &scalar_buf,
                    edges,
                    region,
                    capacity,
                    |vertices, triangles| {
                        mesh.append(vertices, triangles, tiled);
                    },
                )?;
                if counts[0] <= capacity[0] && counts[1] <= capacity[1] {
                    break;
                }
                if counts[0] > max_capacity[0] || counts[1] > max_capacity[1] {
                    pending.extend(region.split().ok_or_else(|| {
                        RenderError::Contour("GPU contour exceeded output capacity".into())
                    })?);
                    break;
                }
                capacity = std::array::from_fn(|i| capacity[i].max(counts[i]));
            }
        }
        if mesh.poly.polys.is_empty() {
            return Ok(PolyData::new());
        }
        mesh.poly
            .point_data
            .set_scalars(DataArray::scalars_f32(&arr.name, mesh.scalars));
        mesh.poly.point_data.set_normals(DataArray::new(
            "Normals",
            3,
            ArrayData::F32(mesh.normals),
        ));
        Ok(mesh.poly)
    }

    fn dispatch(
        &self,
        uniforms: &McUniforms,
        scalars: &wgpu::Buffer,
        edges: &wgpu::Buffer,
        region: CellRegion,
        capacity: [u32; 2],
        append: impl FnOnce(&[GpuMcVertex], &[[u32; 3]]),
    ) -> Result<[u32; 2], RenderError> {
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("paraviz-mc-uniform"),
                contents: bytemuck::bytes_of(uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let counts = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("paraviz-mc-counts"),
                contents: bytemuck::bytes_of(&[0u32; 2]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let direct_map = self
            .device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let output = wgpu::BufferUsages::STORAGE
            | if direct_map {
                wgpu::BufferUsages::MAP_READ
            } else {
                wgpu::BufferUsages::COPY_SRC
            };
        let vertices = self.buffer(
            "paraviz-mc-vertices",
            u64::from(capacity[0]) * VERTEX_BYTES,
            output,
        );
        let triangles = self.buffer(
            "paraviz-mc-triangles",
            u64::from(capacity[1]) * TRIANGLE_BYTES,
            output,
        );
        let entries = [
            &uniform,
            scalars,
            &self.cases,
            &counts,
            edges,
            &vertices,
            &triangles,
        ]
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("paraviz-mc-bg"),
            layout: &self.bgl,
            entries: &entries,
        });

        let readback = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let count_staging = self.buffer("paraviz-mc-count-staging", 8, readback);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for (pipeline, dimensions) in [
            (&self.vertex_pipeline, region.dimensions()),
            (&self.triangle_pipeline, region.size),
        ] {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let [x, y, z] = std::array::from_fn(|i| dimensions[i].div_ceil(WORKGROUP[i]));
            pass.dispatch_workgroups(x, y, z);
        }
        encoder.copy_buffer_to_buffer(&counts, 0, &count_staging, 0, 8);
        self.queue.submit(Some(encoder.finish()));
        let written = self.with_mapped_buffer::<[u32; 2], _>(&count_staging, |counts| counts[0])?;
        if written[1] == 0 || written[0] > capacity[0] || written[1] > capacity[1] {
            return Ok(written);
        }

        if direct_map {
            self.with_mapped_buffer::<GpuMcVertex, _>(&vertices, |vertices| {
                self.with_mapped_buffer::<[u32; 3], _>(&triangles, |triangles| {
                    append(
                        &vertices[..written[0] as usize],
                        &triangles[..written[1] as usize],
                    );
                })
            })??;
            return Ok(written);
        }

        let vertex_bytes = u64::from(written[0]) * VERTEX_BYTES;
        let triangle_bytes = u64::from(written[1]) * TRIANGLE_BYTES;
        let staging = self.buffer(
            "paraviz-mc-mesh-staging",
            vertex_bytes + triangle_bytes,
            readback,
        );
        let mut copy = self.device.create_command_encoder(&Default::default());
        copy.copy_buffer_to_buffer(&vertices, 0, &staging, 0, vertex_bytes);
        copy.copy_buffer_to_buffer(&triangles, 0, &staging, vertex_bytes, triangle_bytes);
        self.queue.submit(Some(copy.finish()));
        self.with_mapped_buffer::<u8, _>(&staging, |bytes| {
            let (vertices, triangles) = bytes.split_at(vertex_bytes as usize);
            append(
                bytemuck::cast_slice(vertices),
                bytemuck::cast_slice(triangles),
            );
        })?;
        Ok(written)
    }

    fn buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    fn with_mapped_buffer<T: Pod, R>(
        &self,
        staging: &wgpu::Buffer,
        use_buffer: impl FnOnce(&[T]) -> R,
    ) -> Result<R, RenderError> {
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::DevicePoll(format!("{e:?}")))?;
        rx.recv()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?
            .map_err(|e| RenderError::BufferMap(format!("{e:?}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RenderError::BufferMap(format!("{e:?}")))?;
        let result = bytemuck::try_cast_slice(&mapped)
            .map(use_buffer)
            .map_err(|error| RenderError::BufferMap(error.to_string()));
        drop(mapped);
        staging.unmap();
        result
    }
}

#[rustfmt::skip]
const TRI_TABLE: [[i32; 16]; 256] = [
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
