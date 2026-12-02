struct McUniforms {
    dims: vec4<u32>,
    origin: vec4<f32>,
    spacing: vec4<f32>,
    cell_start: vec4<u32>,
    cell_size: vec4<u32>,
};

struct Vertex {
    position_scalar: vec4<f32>,
    normal: vec3<f32>,
    boundary_edge: u32,
};

struct Counts {
    vertices: atomic<u32>,
    triangles: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: McUniforms;
@group(0) @binding(1) var<storage, read> scalars: array<f32>;
@group(0) @binding(2) var<uniform> cases: array<vec4<u32>, 128>;
@group(0) @binding(3) var<storage, read_write> counts: Counts;
@group(0) @binding(4) var<storage, read_write> point_edges: array<u32>;
@group(0) @binding(5) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(6) var<storage, read_write> indices: array<u32>;

const AXES = array<vec3<u32>, 3>(vec3<u32>(1, 0, 0), vec3<u32>(0, 1, 0), vec3<u32>(0, 0, 1));

fn pt_index(i: u32, j: u32, k: u32) -> u32 {
    return i + u.dims.x * (j + u.dims.y * k);
}

fn local_point_id(p: vec3<u32>) -> u32 {
    let n = u.cell_size.xyz + vec3<u32>(1u);
    return p.x + n.x * (p.y + n.y * p.z);
}

fn pt_coords(p: vec3<u32>) -> vec3<f32> {
    return u.origin.xyz + vec3<f32>(p) * u.spacing.xyz;
}

fn sample_grad_normal(i: u32, j: u32, k: u32) -> vec3<f32> {
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;

    let ix0 = select(i - 1u, 0u, i == 0u);
    let ix1 = min(i + 1u, nx - 1u);
    let iy0 = select(j - 1u, 0u, j == 0u);
    let iy1 = min(j + 1u, ny - 1u);
    let iz0 = select(k - 1u, 0u, k == 0u);
    let iz1 = min(k + 1u, nz - 1u);

    let dx_denom = max(f32(ix1 - ix0) * u.spacing.x, 1e-6);
    let dy_denom = max(f32(iy1 - iy0) * u.spacing.y, 1e-6);
    let dz_denom = max(f32(iz1 - iz0) * u.spacing.z, 1e-6);

    let gx = (scalars[pt_index(ix1, j, k)] - scalars[pt_index(ix0, j, k)]) / dx_denom;
    let gy = (scalars[pt_index(i, iy1, k)] - scalars[pt_index(i, iy0, k)]) / dy_denom;
    let gz = (scalars[pt_index(i, j, iz1)] - scalars[pt_index(i, j, iz0)]) / dz_denom;

    let g = vec3<f32>(gx, gy, gz);
    let len = length(g);
    if (len > 1e-8) {
        return g / len;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

// Each lattice point owns its three positive-axis edges. A second dispatch
// reads their vertex IDs once all edges have been written.
@compute @workgroup_size(32, 2, 1)
fn emit_vertices(@builtin(global_invocation_id) local: vec3<u32>) {
    if (any(local > u.cell_size.xyz)) {
        return;
    }
    let p = local + u.cell_start.xyz;
    let global_id = pt_index(p.x, p.y, p.z);
    let stride = vec3<u32>(1u, u.dims.x, u.dims.x * u.dims.y);
    let local_id = local_point_id(local);
    let iso = u.spacing.w;
    let a = scalars[global_id];
    let below = a < iso;
    var crossings = vec3<bool>(false);
    var next = vec3<f32>(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        if (local[axis] < u.cell_size[axis]) {
            next[axis] = scalars[global_id + stride[axis]];
            crossings[axis] = below != (next[axis] < iso);
        }
    }
    if (!any(crossings)) {
        return;
    }

    var slot = atomicAdd(&counts.vertices, u32(crossings.x) + u32(crossings.y) + u32(crossings.z));
    let position = pt_coords(p);
    let normal = sample_grad_normal(p.x, p.y, p.z);
    let low_boundary = local == vec3<u32>(0u) & (u.cell_start.xyz != vec3<u32>(0u));
    let high_boundary = local == u.cell_size.xyz & (p + vec3<u32>(1u) < u.dims.xyz);
    for (var axis = 0u; axis < 3u; axis++) {
        if (!crossings[axis]) {
            continue;
        }
        point_edges[local_id * 3u + axis] = slot;
        if (slot < arrayLength(&vertices)) {
            let neighbor = p + AXES[axis];
            let b = next[axis];
            let denom = b - a;
            var t = 0.5;
            if (abs(denom) > 1e-12) {
                t = clamp((iso - a) / denom, 0.0, 1.0);
            }
            let n_mix = mix(normal, sample_grad_normal(neighbor.x, neighbor.y, neighbor.z), t);
            let n_len = length(n_mix);
            let n = select(vec3<f32>(0.0, 0.0, 1.0), n_mix / n_len, n_len > 1e-8);
            let on_boundary = (low_boundary | high_boundary) & (AXES[axis] == vec3<u32>(0u));
            let key = select(0u, global_id * 3u + axis + 1u, any(on_boundary));
            vertices[slot] = Vertex(vec4<f32>(mix(position, pt_coords(neighbor), t), mix(a, b, t)), n, key);
        }
        slot++;
    }
}

@compute @workgroup_size(32, 2, 1)
fn emit_triangles(@builtin(global_invocation_id) local: vec3<u32>) {
    if (any(local >= u.cell_size.xyz)) {
        return;
    }
    let p = local + u.cell_start.xyz;
    let first = pt_index(p.x, p.y, p.z);
    let y = u.dims.x;
    let z = y * u.dims.y;
    let iso = u.spacing.w;
    let a = vec4<bool>(
        scalars[first] < iso, scalars[first + 1u] < iso,
        scalars[first + y + 1u] < iso, scalars[first + y] < iso,
    );
    let b = vec4<bool>(
        scalars[first + z] < iso, scalars[first + z + 1u] < iso,
        scalars[first + z + y + 1u] < iso, scalars[first + z + y] < iso,
    );
    let cube = u32(a.x) | (u32(a.y) << 1u) | (u32(a.z) << 2u) | (u32(a.w) << 3u)
             | (u32(b.x) << 4u) | (u32(b.y) << 5u) | (u32(b.z) << 6u) | (u32(b.w) << 7u);
    let pair = cases[cube / 2u];
    let packed = select(pair.xy, pair.zw, cube % 2u != 0u);
    let count = packed.y >> 28u;
    if (count == 0u) {
        return;
    }
    let slot = atomicAdd(&counts.triangles, count);
    let local_y = (u.cell_size.x + 1u) * 3u;
    let local_z = local_y * (u.cell_size.y + 1u);
    let base = local_point_id(local) * 3u;
    let edges = array<u32, 12>(
        0u, 4u, local_y, 1u,
        local_z, local_z + 4u, local_z + local_y, local_z + 1u,
        2u, 5u, local_y + 5u, local_y + 2u,
    );
    if (slot + count > arrayLength(&indices) / 3u) {
        return;
    }
    for (var corner = 0u; corner < 3u * count; corner++) {
        let edge = (packed[corner / 8u] >> ((corner % 8u) * 4u)) & 15u;
        indices[slot * 3u + corner] = point_edges[base + edges[edge]];
    }
}
