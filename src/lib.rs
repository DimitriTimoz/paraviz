//! ParaViz: Kitware ParaView rewritten in Rust using WebGPU (`wgpu`).
//!
//! # Architecture
//! - [`core`] (`paraviz-core`): Scientific data model (`DataArray`, `FieldData`, `CellType`,
//!   `PolyData`, `ImageData`, `RectilinearGrid`, `StructuredGrid`, `UnstructuredGrid`,
//!   `MultiBlockDataSet`), colormaps, transfer functions, and demand-driven `PipelineGraph`.
//! - [`sources`] (`paraviz-sources`): Procedural geometric & analytical sources (`SphereSource`,
//!   `CubeSource`, `ConeSource`, `CylinderSource`, `PlaneSource`, `LineSource`, `ArrowSource`,
//!   `DiskSource`, `TorusSource`, `WaveletSource`, `VectorFieldSource`, `SuperquadricSource`,
//!   `GyroidSource`, `PointCloudSource`).
//! - [`filters`] (`paraviz-filters`): Parallel (`rayon`) scientific visualization filters
//!   (`ExtractSurface`, `ContourFilter`, `SliceFilter`, `ClipFilter`, `ThresholdFilter`,
//!   `IsoVolumeFilter`, `StreamTracerFilter`, `TubeFilter`, `GlyphFilter`, `WarpByVectorFilter`,
//!   `WarpByScalarFilter`, `GradientFilter`, `CalculatorFilter`, `SmoothFilter`, `DecimateFilter`,
//!   `Delaunay2DFilter`, `Delaunay3DFilter`, `ResampleToImageFilter`, `ResampleWithDatasetFilter`,
//!   `IntegrateVariablesFilter`, `ExtractBlockFilter`, `TemporalStatisticsFilter`,
//!   `TransformFilter`, `ProbeOverLineFilter`, `FeatureEdgesFilter`, `ConnectivityFilter`,
//!   `ShrinkFilter`, `CellCentersFilter`, `ReflectFilter`, `GenerateNormalsFilter`,
//!   `ElevationFilter`, `TriangulateFilter`, `ExtractEdgesFilter`, `CleanPolyDataFilter`,
//!   `AppendDatasetsFilter`).
//! - [`io`] (`paraviz-io`): Legacy VTK (`.vtk`), VTK XML (`.vtp`, `.vti`, `.vtu`, `.vtr`, `.vts`,
//!   `.vtm`, `.pvd`, `.pvtp`, `.pvti`, `.pvtu`, `.pvtr`, `.pvts`), `.stl`, `.obj`, `.ply`, `.csv`/`.tsv`,
//!   binary glTF 2.0 (`.glb`), raw 3D volumes (`.raw`), NIfTI-1 (`.nii`, `.nii.gz`),
//!   NRRD (`.nrrd`, `.nhdr`), MetaImage (`.mhd`, `.mha`), EnSight Gold (`.case`), XDMF (`.xdmf`),
//!   and OpenFOAM `polyMesh` readers/writers.
//! - [`render`] (`paraviz-render`): WebGPU (`wgpu`) rendering engine supporting `Surface`,
//!   single-pass barycentric `SurfaceWithEdges`, `Wireframe`, `Points` (sphere impostors),
//!   `PointGaussian`, 3D `Volume` raymarching (`R32Float` + IGN jittering), `Outline`,
//!   4x MSAA, Eye-Dome Lighting (`EDL`), 3D raycast picking (`pick_scene`), GPU Compute Marching
//!   Cubes (`GpuContourEngine`), 3D `ViewportWidget` overlays, and 3D Orientation Axes Gizmo.
//! - [`session`] (`ParaViz`): Ergonomic high-level Rust API for building pipelines, styling
//!   actors, saving/loading state, generating Rust traces, and headless PNG/RGBA rendering.
//!
//! # Choose an entry point
//!
//! - Use [`ParaViz`] for a full session with named nodes, simulation time, display styles,
//!   scene export and persistence. Start with [`prelude`] for the common imports.
//! - Use [`core::PipelineGraph`] when embedding a pipeline without a camera or renderer.
//!   To run one algorithm against a dataset you already own, call [`core::Filter::apply`].
//! - Use [`io::read_dataset`] and [`io::write_dataset`] to read or convert a dataset in
//!   one operation. Use [`ParaViz::open`] for a file that should remain a live pipeline input.
//! - Use [`render::RenderScene`] and [`render::WebGpuRenderer`] when your application
//!   manages dataset lifetimes and the render target itself.
//!
//! # How a session works
//!
//! A source produces a [`core::DataSet`]. A filter consumes the output of one or more
//! existing nodes. Registration returns a session-local [`core::NodeId`], which you
//! pass to later operations. [`ParaViz::evaluate`] computes just the requested node
//! and its dependencies at the current simulation time and returns shared data.
//! Rendering evaluates all visible nodes. A hidden node can still supply data to
//! any downstream filter.
//!
//! A dataset contains geometry and attributes. An attribute has one tuple per point
//! or per cell, depending on its association. A three-component velocity field can
//! be shown by magnitude or by a selected component. Changing an actor's colormap
//! edits its display style and leaves the attribute values intact.
//!
//! # Quick start
//!
//! This example hides the source so the image contains only the contour. It uses
//! serializable configurations so the pipeline can also be saved and reopened.
//!
//! ```no_run
//! use paraviz::prelude::*;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let mut pv = ParaViz::new();
//!     let wav = pv.add_source_cfg("Wavelet", SourceConfig::Wavelet(WaveletSource::default()))?;
//!     let iso = pv.add_filter_cfg(
//!         "Contour",
//!         wav,
//!         FilterConfig::Contour(ContourFilter::new("RTData", vec![120.0, 180.0])),
//!     )?;
//!     pv.hide(wav);
//!     pv.show(iso)
//!         .representation(Representation::SurfaceWithEdges)
//!         .colormap(ColorMapPreset::Viridis)
//!         .color_by_point("RTData");
//!     pv.camera_preset(CameraPreset::Isometric)?;
//!     pv.render_png("wavelet.png", 1280, 720)?;
//!     Ok(())
//! }
//! ```
//!
//! # Inspect data without rendering
//!
//! This example runs on the CPU and needs neither files nor a WebGPU adapter.
//!
//! ```
//! use paraviz::prelude::*;
//!
//! let mut session = ParaViz::new();
//! let node = session.add_source("Wave", WaveletSource::default());
//! let data = session.evaluate(node)?;
//! let scalars = data.point_data().and_then(|fields| fields.get("RTData")).unwrap();
//! assert_eq!(scalars.num_tuples(), data.num_points());
//! let (min, max) = scalars.range(None);
//! assert!(min < max);
//! # Ok::<(), paraviz::SessionError>(())
//! ```
//!
//! # Save a pipeline
//!
//! [`ParaViz::save_state_json`] captures configured algorithms, the scene and in-memory
//! inputs. File-backed sources keep path references. On native targets,
//! `ParaViz::save_project` can also embed the inputs for offline use. Use
//! [`ParaViz::export_dataset`] to write scientific data independently of the session,
//! or [`ParaViz::render_png`] to save a view for presentation.

pub use paraviz_core as core;
pub use paraviz_filters as filters;
pub use paraviz_io as io;
pub use paraviz_render as render;
pub use paraviz_sources as sources;

pub mod auto_contour;
pub mod demos;
pub mod embedded_source;
#[cfg(not(target_arch = "wasm32"))]
pub mod project;
pub mod session;
pub mod temporal_probe;

pub use demos::DemoPreset;
#[cfg(not(target_arch = "wasm32"))]
pub use project::ProjectSaveMode;
pub use session::{
    DisplayHandle, FilterConfig, InMemorySource, ParaViz, PipelineState, SessionError, SessionNode,
    SourceConfig,
};

/// Common imports for building, inspecting, styling and exporting a pipeline.
///
/// Import submodules directly when you need format-specific I/O, explicit array
/// storage types or low-level renderer controls.
pub mod prelude {
    pub use crate::core::{
        AttributeAssociation, BoundingBox, CellType, ColorMap, ColorMapPreset, DataArray, DataSet,
        FieldData, Filter, ImageData, MultiBlockDataSet, MultiInputFilter, NodeId, OpacityPoint, PipelineGraph,
        PolyData, RectilinearGrid, Source, StructuredGrid, TransferFunction, UnstructuredGrid,
    };
    pub use crate::demos::DemoPreset;
    pub use crate::filters::{
        append_datasets, compute_histogram, interpolate_datasets, AddTimeStepsFilter,
        AppendDatasetsFilter, CalculatorFilter, CellCentersFilter, CellDataToPointDataFilter,
        CleanPolyDataFilter, ClipFilter, ConnectivityFilter, ContourFilter, DecimateFilter,
        Delaunay2DFilter, Delaunay3DFilter, ElevationFilter, ExtractBlockFilter,
        ExtractEdgesFilter, ExtractSurface, FeatureEdgesFilter, GenerateNormalsFilter, GlyphFilter,
        GlyphShape, GradientFilter, HistogramResult, ImplicitFunction, IntegrateVariablesFilter,
        IntegrationDirection, Integrator, IsoVolumeFilter, PointDataToCellDataFilter,
        ProbeOverLineFilter, ReflectFilter, ReflectPlane, ResampleToImageFilter,
        ResampleWithDatasetFilter, ScaleMode, SeedSource, ShrinkFilter, SliceFilter, SmoothFilter,
        SmoothingMethod, StreamTracerFilter, StreamTracerWithCustomSource,
        TemporalStatisticsFilter, ThresholdFilter, TransformFilter, TriangulateFilter, TubeFilter,
        WarpByScalarFilter, WarpByVectorFilter,
    };
    pub use crate::io::{
        encode_animated_gif_bytes, encode_html_viewer, inspect_exodus_time_steps,
        inspect_vtkhdf_time_steps, read_cgns, read_dataset, read_ensight_case, read_exodus,
        read_exodus_at_time, read_metaimage, read_nifti, read_nrrd, read_openfoam,
        read_pvd_series, read_raw_volume, read_vtkhdf, read_vtkhdf_at_time, read_xdmf,
        write_animated_gif, write_dataset, write_glb, write_html_viewer, write_metaimage,
        write_nifti, write_pvd_series, DatasetReader, PvdSeriesSource, RawEndian, RawScalarType,
        RawVolumeDescriptor, VtkFileSource,
    };
    pub use crate::render::{
        pick_scene, ActorStyle, Camera, CameraPreset, ColorBy, GpuContourEngine, PickResult,
        RenderScene, Representation, ScalarBarConfig, SceneActor, SceneSettings,
        ViewportAnnotation, ViewportWidget, WebGpuRenderer,
    };
    #[cfg(not(target_arch = "wasm32"))]
    pub use crate::project::ProjectSaveMode;
    pub use crate::session::{FilterConfig, ParaViz, SessionError, SourceConfig};
    pub use crate::temporal_probe::{TemporalProbe, TemporalProbeRequest, TemporalProbeResult, TemporalSample};
    pub use crate::sources::{
        ArrowSource, ConeSource, CubeSource, CylinderSource, DiskSource, GyroidSource, LineSource,
        PlaneSource, PointCloudSource, SphereSource, SuperquadricSource, TorusSource,
        VectorFieldKind, VectorFieldSource, WaveletSource,
    };
}
