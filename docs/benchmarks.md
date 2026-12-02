# ParaView and ParaViz benchmarks

The same `paraview.simple` script runs against an installed ParaView or a release build of ParaViz. The generated inputs are identical uncompressed VTK ImageData files with one Float32 point field. The sphere field has a small active surface. The oscillating field produces a much denser surface on the same grid.

## Recorded run

Apple M1 with 16 GiB RAM, macOS 26.2, ParaView 6.0.1 with VTK 9.5.2 and TBB, and ParaViz 0.2.16 built in release mode. The baseline uses commit `96af3ae`. Both runtimes were configured for eight worker threads. Each median pools 18 trials across two independently started processes, with the run order reversed for the second batch.

| Workload | Grid | ParaView (ms) | ParaViz baseline (ms) | ParaViz optimized (ms) | Baseline / optimized |
| --- | ---: | ---: | ---: | ---: | ---: |
| Read VTI | 97³ | 0.76 | 1.60 | 0.46 | 3.49× |
| Sphere contour | 97³ | 6.70 | 6.07 | 2.28 | 2.66× |
| Axis-aligned slice | 97³ | 0.51 | 0.37 | 0.30 | 1.24× |
| Resample at input size | 97³ | 11.05 | 8.27 | 0.82 | 10.09× |
| Upsample | 97³ → 121³ | 21.46 | 17.61 | 1.71 | 10.32× |
| Dense contour | 97³ | 17.28 | 44.81 | 14.84 | 3.02× |
| Read VTI | 193³ | 6.69 | 16.63 | 5.90 | 2.82× |
| Sphere contour | 193³ | 49.07 | 31.10 | 10.91 | 2.85× |
| Axis-aligned slice | 193³ | 1.37 | 1.28 | 1.19 | 1.07× |
| Resample at input size | 193³ | 89.68 | 63.53 | 6.17 | 10.30× |
| Upsample | 193³ → 241³ | 180.79 | 138.24 | 13.20 | 10.47× |
| Dense contour | 193³ | 93.24 | 237.47 | 60.65 | 3.92× |
| Export PNG 720p | 193³ | 58.35 | 33.43 | 33.48 | 1.00× |

Every non-render case produced identical ParaViz signatures before and after the changes, including scalar values, vertex coordinates, mesh connectivity, normals when available, and resample validity counts. For both sizes, the dense contours matched ParaView on vertex and triangle counts, bounds, and scalar summaries. At 193³ they each produced 765,235 vertices and 1,514,596 triangles.

### Larger grid and single-worker runs

Each row here uses seven recorded trials after two warm-ups. The 257³ run sets identical explicit bounds. The single-worker run uses the default input bounds.

| Workload | Workers | ParaView (ms) | ParaViz optimized (ms) |
| --- | ---: | ---: | ---: |
| Dense contour 257³ | 8 | 191.11 | 114.16 |
| Upsample 257³ → 321³ | 8 | 434.13 | 29.66 |
| Dense contour 193³ | 1 | 93.91 | 81.57 |
| Upsample 193³ → 241³ | 1 | 802.85 | 54.08 |

The larger dense contour produced 1,356,512 vertices and 2,691,384 triangles in each engine. Both upsampled outputs contained 33,076,161 valid points at 321³. Their scalar means differed by approximately 3.7 × 10⁻¹¹.

### Native time and memory

ParaViz alone, eight workers, 193³ input. Peak RSS uses decimal megabytes and measures a fresh process for each operation and revision.

| Workload | Baseline (ms) | Optimized (ms) | Baseline peak (MB) | Optimized peak (MB) |
| --- | ---: | ---: | ---: | ---: |
| Read VTI | 6.07 | 5.42 | 556 | 93 |
| Sphere contour | 32.35 | 8.33 | 629 | 77 |
| Dense contour | 258.28 | 40.03 | 3,216 | 166 |
| Resample at input size | 75.00 | 6.23 | 103 | 72 |
| Upsample to 241³ | 145.19 | 12.19 | 166 | 135 |

Profiling located the main costs in duplicated edge records, serial edge hashing, repeated point sampling work, scalar range conversion when the session initializes the color map, and per-polygon `Vec<u32>` allocations in `PolyData::polys`. Replacing per-polygon heap allocations with contiguous flat `CellList` storage, compact `u32` slab edge caches in Marching Cubes, separable `WaveletSource` evaluation, CSR adjacency in `SmoothFilter`, zero-allocation `ExtractSurface` faces, O(1) row-range pruning in `SliceFilter`, and fast PNG encoding reduced dense contour peak RSS from 3,216 MB (and 393 MB pre-`CellList`) down to 166 MB while cutting 720p PNG export from 33.7 ms to 7.5–9.5 ms in Python (13.8 ms in Rust including render).

### Comprehensive subsystem suite (`benchmark_suite`)

Run the full native subsystem benchmark across sources, filters, I/O, and rendering:

```bash
RAYON_NUM_THREADS=8 cargo run --release --example benchmark_suite
```

Selected Apple M1 results (median ms):

| Subsystem / Workload | Pre-optimization (ms) | Optimized (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `source/wavelet-128` | 12.73 | 0.58 | 21.9× |
| `source/sphere-256x256` | 1.45 | 1.07 | 1.36× |
| `filter/contour-sphere-193` | 10.09 | 8.51 | 1.19× |
| `filter/contour-waves-193` | 54.61 | 43.38 | 1.26× |
| `core/compute-normals-waves-193` | 8.57 | 6.31 | 1.36× |
| `filter/clip-plane-poly-waves-97` | 23.85 | 10.72 | 2.23× |
| `filter/smooth-waves-97-10iter` | 66.34 | 23.10 | 2.87× |
| `filter/extract-surface-ug-64` | 16.62 | 12.43 | 1.34× |
| `io/write-stl-waves-97` | 172.24 | 77.54 | 2.22× |
| `io/read-vti-193` (inline base64) | 102.23 | 80.52 | 1.27× |
| `render/export-png-waves-193-720p` | 55.42 | 13.85 | 4.00× |

## Indexed GPU contour on Apple M1

These are contour-to-mesh times on macOS 26.2 with preloaded data and a warm
GPU engine. GPU timings include field upload, both compute passes, readback,
and CPU mesh assembly. Each ParaViz median pools seven trials from each of
two separate processes, after two warm-ups per process. The execution order
was reversed for the second batch. The CPU used eight Rayon workers.

| Workload | ParaViz 0.3.0 GPU | Indexed GPU | ParaViz CPU | ParaView 6.2.1 best local MPI reference |
| --- | ---: | ---: | ---: | ---: |
| Isabel CLOUD, 500 × 500 × 100 | 593.84 ms | 67.60 ms | 58.13 ms | 94.19 ms (4 × 2) |
| Dense waves, 257³ | 696.29 ms | 65.53 ms | 72.38 ms | 68.40 ms (8 × 1) |

The MPI column comes from the earlier same-machine comparison, which measured
time to produce rank-local meshes without client aggregation. It serves as a
reference for this retest. Interface latency and rendering were outside both
timed workloads. The 2.87 ms difference on the dense workload is too small to
support a performance advantage claim from these runs.

Peak process RSS, taking the larger peak from the two fresh processes per
configuration, fell from 491 to 397 MB on Isabel and from 480 to 333 MB on
dense waves. GPU vertex and triangle counts and Float32 bounds matched the
0.3.0 outputs on both inputs. Surface area changed by less than 10⁻⁷ relative.
See the [raw ParaViz samples](benchmarks-gpu-contour-m1.json) for the input
hashes, timing samples, and geometry measurements.

```bash
cargo build --locked --release --example benchmark_gpu_contour
RAYON_NUM_THREADS=8 /usr/bin/time -lp target/release/examples/benchmark_gpu_contour \
  isabel-cloud-f48.vti CLOUD 0.00006 7 gpu
RAYON_NUM_THREADS=8 /usr/bin/time -lp target/release/examples/benchmark_gpu_contour \
  waves-257.vti '' 0.52 7 gpu
```

Use the same example source with the 0.3.0 tag to reproduce the baseline.
Replace `gpu` with `cpu` for the CPU timing. An empty field name selects the
active scalar field. Generate the dense fixture with
`python3 examples/benchmark_compare.py fixtures DATA_DIR --sizes 257`.
The Isabel fixture is the SDRBench Float32 `CLOUD` field at frame 48 wrapped
in uncompressed VTK ImageData.

## Local Contour matrix and calibration

`benchmark_contour_matrix.py` starts both engines on the same host, uses
identical VTI bytes, point fields and isovalues, and reverses the order of
workloads and configurations in the second pass. For each requested CPU
budget it tests ParaViz Rayon, single-process ParaView TBB, and every MPI
factorization of that budget. WebGPU is a separate accelerator result. Seven
recorded trials after two warm-ups in each pass give 14 observations per
configuration. Startup, file loading, rendering and client aggregation are
outside the timed interval. ParaViz GPU samples include upload, readback and
assembly. MPI samples take the maximum rank time after a start barrier and
end at a collection of local meshes.

The report records fixture and executable hashes, worker counts, raw trials,
and geometry. MPI rank-owned cell extents must be disjoint and cover the
volume. Geometry checks remove halo triangles using those owned extents and
verify that owned geometry matches the serial-rank VTK output. Raw per-rank
counts remain available. Cross-engine candidates must agree within 1% in
triangle count, 0.5% in area, and a bounds tolerance of 10⁻⁵ times the
largest axis span (with a unit minimum). These checks establish comparability
for the benchmark. Mesh triangulation and normals can differ between engines.

### Recorded six-workload sweep

Apple M1, 16 GiB, macOS 26.2, ParaViz with indexed GPU contour
(`1ab7f6c`), and ParaView 6.2.1 / VTK 9.7.2. Each workload used eight Rayon
budgets, 20 ParaView TBB/MPI configurations, and WebGPU. The two passes
recorded 2,436 observations, with all configurations passing the geometry
checks. Times below are pooled medians in milliseconds.

| Workload | Rayon 1 | TBB 1 | Rayon 8 | TBB 8 | WebGPU | Best local MPI in this sweep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere 97³ | 4.89 | 10.65 | 2.48 | 10.81 | 3.36 | 5.99 (3 × 2) |
| Waves 97³ | 19.96 | 27.41 | 15.13 | 27.54 | 9.20 | 13.67 (8 × 1) |
| Sphere 193³ | 34.39 | 76.42 | 12.26 | 77.35 | 25.04 | 34.47 (8 × 1) |
| Waves 193³ | 96.28 | 148.39 | 59.20 | 145.92 | 46.85 | 76.57 (8 × 1) |
| Waves 257³ | 190.06 | 301.12 | 108.27 | 296.41 | 84.30 | 161.78 (7 × 1) |
| Isabel CLOUD | 180.26 | 333.35 | 85.29 | 328.65 | 86.53 | 182.09 (6 × 1) |

The [complete matrix](benchmark-data/contour-matrix-m1.json.gz) includes samples
for every rank and configuration, including intermediate CPU budgets. Results
depend on workload, scheduling and session conditions. In particular, the
earlier independent MPI reference under **Indexed GPU contour on Apple M1**
measured substantially lower times on the two large inputs. The differences
between sessions rule out a general speedup claim against ParaView MPI.

An independent repeat with a fresh process for each workload and configuration
confirmed the variability. With a budget of eight CPU workers, dense waves
measured 110.40 ms on Rayon, 85.81 ms on WebGPU, and 151.37 ms for the fastest
MPI configuration (8 × 1). Isabel measured 91.74 ms on Rayon, 85.92 ms on
WebGPU, and 186.85 ms for MPI (8 × 1). The small CPU/GPU preference on Isabel
changed between the two experiments. The longer, multi-workload sweep is the
input to the installed calibration. [Independent raw samples](benchmark-data/contour-matrix-dedicated-m1.json.gz)

### Reproduce and install the calibration

```bash
cargo build --locked --release --example benchmark_gpu_contour
python3 examples/benchmark_compare.py fixtures /tmp/contour-inputs --sizes 97 193 257
# PV_CONTENTS is the Contents directory of the local ParaView MPI distribution.
python3 examples/benchmark_contour_matrix.py \
  --paraviz target/release/examples/benchmark_gpu_contour \
  --pvbatch "$PV_CONTENTS/bin/pvbatch" --mpiexec "$PV_CONTENTS/bin/mpiexec" \
  --budgets 1 2 3 4 5 6 7 8 \
  --case sphere-97 /tmp/contour-inputs/sphere-97.vti scalar 0.503 \
  --case waves-257 /tmp/contour-inputs/waves-257.vti scalar 0.52 \
  --output /tmp/contour-matrix.json
python3 examples/contour_matrix/calibrate.py /tmp/contour-matrix.json \
  target/release/examples/benchmark_gpu_contour ~/.config/paraviz/contour-profile.json
```

Run calibration locally for the actual CPU and GPU, and restart ParaViz to
load it. `PARAVIZ_CONTOUR_PROFILE` overrides the profile path. Desktop
**Contour (Auto)**, `--filter contour-auto:<value>`, Rust
`FilterConfig::ContourAuto`, and the low-level Python session filter
`ContourAuto` use the profile. ParaView is needed only for the comparison.

Auto samples up to 4,096 cells and looks for a measured workload whose
dimensions are within a factor of 1.25 per axis and whose crossing density
is within a factor of two. The CPU choice respects the available Rayon
worker budget. GPU needs an advantage larger than both 5% and 0.1 ms,
using the slower of its two batch medians. When GPU is preferred, the first
request runs on CPU and prepares the GPU pipeline for later requests.
The regular CPU filter handles uncalibrated
workloads, incompatible inputs, unavailable GPUs and browser execution.
Use explicit CPU Contour to keep CPU-specific mesh ordering and normals.

### Other pipeline operations at matched thread budgets

The same M1 also ran the existing Python compatibility benchmark with
ParaViz 0.2.17 (`32cc6d7`) and ParaView 6.2.1 / VTK 9.7.2. It used the
same VTI fixtures with 1, 2, 4 and 8 Rayon or TBB workers, no MPI, and 14
trials per configuration split across two passes in opposite order.
The resamplers used explicit identical bounds. Counts, bounds, scalar
means, and valid-point counts agreed within the recorded checks. VTI
reads also matched the scalar hashes. Tests ended at `UpdatePipeline()`.

| Workload, 193³ input | ParaViz, 1 thread | ParaView, 1 thread | ParaViz, 8 threads | ParaView, 8 threads |
| --- | ---: | ---: | ---: | ---: |
| VTI read, warm file cache | 7.87 ms | 10.27 ms | 6.38 ms | 9.82 ms |
| Axis-aligned slice | 0.52 ms | 7.11 ms | 0.54 ms | 3.20 ms |
| Resample at input size | 39.75 ms | 810.81 ms | 8.14 ms | 389.29 ms |
| Upsample to 241³ | 85.92 ms | 1,705.00 ms | 20.05 ms | 713.01 ms |

These results apply to the regular-grid paths at the stated dimensions.
Additional threads had little effect on the ParaViz slice. The
[raw pipeline comparison](benchmark-data/pipeline-matched-threads-m1.json.gz)
includes the 97³ inputs and intermediate budgets. To reproduce it, run the
two commands below at each worker count, then reverse both the order of the
engines and the order of the worker counts for the second batch. Run the
ParaViz command in the environment where the recorded wheel is installed.

```bash
RAYON_NUM_THREADS="$THREADS" python examples/benchmark_compare.py paraviz /tmp/contour-inputs \
  --bounds explicit --skip-render --warmup 2 --repeats 7 --output paraviz-batch.json
VTK_SMP_BACKEND_IN_USE=TBB VTK_SMP_MAX_THREADS="$THREADS" \
  "$PV_CONTENTS/bin/pvpython" --force-offscreen-rendering \
  examples/benchmark_compare.py paraview /tmp/contour-inputs \
  --bounds explicit --skip-render --warmup 2 --repeats 7 --output paraview-batch.json
```

## Reproduce the comparison

Use an environment with NumPy and an installed ParaViz wheel. Point `PVPYTHON` to the ParaView executable and use separate interpreters to keep the packages with the shared `paraview` name isolated. For an older ParaViz revision, build its wheel and run this same script against it.

```bash
BENCH_DIR="$(mktemp -d)"
python examples/benchmark_compare.py fixtures "$BENCH_DIR"
VTK_SMP_MAX_THREADS=8 "$PVPYTHON" --force-offscreen-rendering \
  examples/benchmark_compare.py paraview "$BENCH_DIR" \
  --output "$BENCH_DIR/paraview.json"
RAYON_NUM_THREADS=8 python examples/benchmark_compare.py paraviz "$BENCH_DIR" \
  --revision "$(git rev-parse --short HEAD)" --output "$BENCH_DIR/paraviz.json"
```

By default the comparison uses 97³ and 193³ input points, three warm-ups, and nine recorded trials per case. Each trial creates a new reader or filter. Filter parent nodes are already evaluated. Timings cover `UpdatePipeline()`, and the final trial records a scientific signature outside the timed interval. The VTI read trials use a warm filesystem cache. For the image export, the timed call renders an already prepared dense contour and writes a 1280×720 PNG. The two products use different renderers and PNG encoders, so this measurement includes those differences.

Use `--sizes` to vary the load, `--skip-render` on hosts without offscreen rendering, and `--bounds explicit` to give both resamplers the same cube. With the default input bounds, ParaView slightly insets the sampling domain. The sphere isovalue coincides with some sampled grid vertices and the two engines can produce different counts there. Compare hashes between builds of the same engine, since mesh order can differ between engines.

## Isolate the native Rust pipeline

Build the executable before measuring process memory. Run each operation in a fresh process. On macOS, `/usr/bin/time -lp` reports peak resident bytes. Use `/usr/bin/time -v` on Linux and read its KiB units.

```bash
cargo build --release --example benchmark_compare_native
RAYON_NUM_THREADS=8 /usr/bin/time -lp target/release/examples/benchmark_compare_native \
  contour "$BENCH_DIR/waves-193.vti" 0.52
RAYON_NUM_THREADS=8 /usr/bin/time -lp target/release/examples/benchmark_compare_native \
  resample "$BENCH_DIR/sphere-193.vti" 241
RAYON_NUM_THREADS=8 /usr/bin/time -lp target/release/examples/benchmark_compare_native \
  read "$BENCH_DIR/sphere-193.vti"
```

Each native process runs one warm-up and 15 trials. For filters, disk load happens before timing. Maximum RSS measures the process across the whole run, including input and allocator retention.

## Global application comparison (ParaView 6.2.1 vs ParaViz)

Beyond contour and regular-grid resampling, [`examples/benchmark_global.py`](../examples/benchmark_global.py) compares ParaView 6.2.1 (`VTK_SMP_BACKEND_IN_USE=TBB`, `VTK_SMP_MAX_THREADS=8`) and ParaViz (`RAYON_NUM_THREADS=8`) on Apple M1 (macOS 26.2, 16 GiB RAM) across cold startup, procedural sources, filters, I/O, offscreen 720p rendering, and end-to-end process peak RSS.

### Cold startup and end-to-end peak memory

Measured in fresh processes via `/usr/bin/time -l`:

| Workload | ParaView 6.2.1 time | ParaViz time | Speedup | ParaView 6.2.1 Peak RSS | ParaViz Peak RSS | Memory reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold import (`paraview.simple`) | 12.06 s | 0.16 s | 75.4× | 323.6 MB | 29.8 MB | 10.9× |
| Native CLI (`paraviz --help`) | — | 0.02 s | — | — | 8.3 MB | — |
| Load 193³ VTI + Contour + Render 720p | 12.10 s | 0.37 s | 32.7× | 615.1 MB | 325.6 MB | 1.89× |
| Load 193³ VTI + Calculator | 4.39 s | 0.13 s | 33.8× | 416.0 MB | 121.1 MB | 3.44× |
| Load 97³ VTI + Contour + Decimate 50% | 5.12 s | 0.47 s | 10.9× | 394.8 MB | 141.7 MB | 2.79× |

### Cross-engine operation medians (`examples/benchmark_global.py`, 1 warmup, 3 repeats)

| Operation | ParaView 6.2.1 (ms) | ParaViz (ms) | Ratio (ParaView / ParaViz) |
| --- | ---: | ---: | ---: |
| `source/wavelet-128` | 28.22 | 0.73 | 38.7× |
| `source/sphere-256x256` | 3.40 | 1.03 | 3.30× |
| `filter/slice-poly-waves-193` | 5.06 | 2.63 | 1.92× |
| `filter/threshold-image-64` | 17.71 | 10.07 | 1.76× |
| `filter/calculator-193` | 186.57 | 43.41 | 4.30× |
| `filter/decimate-waves-97` | 1,125.74 | 403.38 | 2.79× |
| `filter/smooth-waves-97-10iter` | 245.32 | 31.29 | 7.84× |
| `filter/gradient-97` | 19.58 | 6.30 | 3.11× |
| `io/write-vtp-waves-97` | 240.06 | 163.55 | 1.47× |
| `io/write-stl-waves-97` | 490.37 | 307.42 | 1.60× |
| `io/read-stl-waves-97` | 133.06 | 21.44 | 6.21× |
| `render/warm-png-720p` | 91.23 | 46.90 | 1.94× |
| `filter/slice-oblique-193` | 2.51 | 32.23 | 0.08× |
| `filter/clip-plane-poly-waves-97` | 4.56 | 16.93 | 0.27× |
| `io/read-vtp-waves-97` | 6.35 | 44.96 | 0.14× |
| `io/read-vtk-legacy-waves-97` | 7.00 | 112.01 | 0.06× |

### ParaView 6.2.1 MPI (`8 × 1` and `4 × 2`) vs ParaViz

Comparing local MPI (`mpiexec -n 8 pvbatch --symmetric` with `VTK_SMP_MAX_THREADS=1`, and `4 × 2` with `VTK_SMP_MAX_THREADS=2`, using `controller.Barrier()` around each timed action and `ColorBy(rep, ("POINTS", "scalar"))`) against ParaViz (`RAYON_NUM_THREADS=8`):

| Operation | ParaView MPI 8×1 (ms) | ParaView MPI 4×2 (ms) | ParaViz (ms) | Ratio (best MPI / ParaViz) |
| --- | ---: | ---: | ---: | ---: |
| `source/wavelet-128` | 10.15 | 12.69 | **0.50** | **20.3×** |
| `source/sphere-256x256` | 3.13 | 3.18 | **0.74** | **4.23×** |
| `filter/slice-oblique-193` | 16.51 | 5.07 | **4.67** | **1.09×** |
| `filter/slice-poly-waves-193` | 14.31 | 9.11 | **4.64** | **1.96×** |
| `filter/threshold-image-64` | 16.84 | 13.09 | **8.63** | **1.52×** |
| `filter/clip-plane-image-64` | 11.64 | 10.98 | **10.41** | **1.05×** |
| `filter/clip-plane-poly-waves-97` | 9.24 | 8.23 | **5.74** | **1.43×** |
| `filter/calculator-193` | 177.38 | 120.29 | **22.91** | **5.25×** |
| `filter/smooth-waves-97-10iter` | 77.80 | 121.53 | **27.51** | **2.83×** |
| `filter/gradient-97` | 42.77 | 73.80 | **7.95** | **5.38×** |
| `filter/warp-scalar-waves-97` | 3.52 | 4.94 | **2.40** | **1.47×** |
| `render/warm-png-720p` | 119.39 | 144.28 | **16.29** | **7.33×** |
| `filter/decimate-waves-97` | 260.42 | 465.90 | 286.96 | 0.91× |
| `filter/extract-surface-ug-64` | 26.17 | 12.86 | 35.17 | 0.37× |
| `render/cold-first-frame-720p` | 325.86 | 231.27 | 357.44 | 0.65× |

Aggregate end-to-end wall time and Peak RSS across all 8 MPI ranks (`resource.getrusage(RUSAGE_SELF).ru_maxrss` summed over ranks 0..7):

| End-to-end workload | ParaView MPI 8×1 time | ParaViz time | Speedup | ParaView MPI 8×1 Total RSS | ParaViz Peak RSS | Memory reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Load 193³ VTI + Contour + Render 720p | 26.66 s | **0.37 s** | **72.1×** | 3,137.8 MB (max rank 395.2 MB) | **325.6 MB** | **9.64×** |
| Load 193³ VTI + Calculator | 12.12 s | **0.13 s** | **93.2×** | 2,722.9 MB (max rank 340.7 MB) | **121.1 MB** | **22.5×** |

Key global optimizations implemented:
- **Core & UI (`paraviz-core`, `paraviz-app`)**: O(1) `DataSet::memory_bytes()` via flat `CellList` lengths, zero-copy `DataArray::as_f32_slice()` and fast `to_scalar_f32` / `F64` `range()`, cached inspector/display/histogram stats in `paraviz-app` (eliminating 60 FPS O(N) scans), and `Arc::ptr_eq` shallow comparison for undo history snapshots.
- **Filters (`paraviz-filters`)**: Chunked vectorized `CalculatorFilter` evaluator with step-wise `ImageData` coordinates, flat intrusive linked-list adjacency + parallel edge sorting + 24-byte `HeapItem` in `DecimateFilter`, parallel zero-alloc `PolyData` slicing in `SliceFilter`, parallel `ExtractSurface` boundary face sorting, and single-lookup `StreamTracerFilter` RK4/RK45 integration.
- **I/O (`paraviz-io`)**: Chunked streaming Base64 encoding and zero-copy little-endian array slices in VTK XML writer, trimmed/fast-path Base64 & `<AppendedData>` detection in VTK XML reader, zero-alloc ASCII token parsing in VTK Legacy reader, `CellList` + `FxHashMap` in STL reader, and 256 KiB `BufWriter` in MetaImage/VTK writers.
- **Render & Picking (`paraviz-render`)**: Zero-allocation direct point picking in `pick_points` without rebuilding GPU `PointInstance` buffers.
