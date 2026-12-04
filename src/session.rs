//! High-level stateful ParaView-style pipeline, scene, and rendering session API.

use crate::embedded_source::EmbeddedSource;
use crate::temporal_probe::{TemporalProbe, TemporalProbeRequest};
use paraviz_core::{
    ColorMap, ColorMapPreset, DataSet, Filter, NodeId, PipelineError, PipelineGraph,
    PipelineInfo, Source, TransferFunction,
};
use paraviz_filters::{
    AddTimeStepsFilter, AppendDatasetsFilter, CalculatorFilter, CellCentersFilter,
    CellDataToPointDataFilter, CleanPolyDataFilter, ClipFilter, ConnectivityFilter, ContourFilter,
    DecimateFilter, Delaunay2DFilter, Delaunay3DFilter, ElevationFilter, ExtractBlockFilter,
    ExtractEdgesFilter, ExtractSurface, FeatureEdgesFilter, GenerateNormalsFilter, GlyphFilter,
    GradientFilter, IntegrateVariablesFilter, IsoVolumeFilter, PointDataToCellDataFilter,
    ProbeOverLineFilter, ReflectFilter, ResampleToImageFilter, ResampleWithDatasetFilter,
    ShrinkFilter, SliceFilter, SmoothFilter, StreamTracerFilter, StreamTracerWithCustomSource,
    TemporalStatisticsFilter, ThresholdFilter, TransformFilter, TriangulateFilter, TubeFilter,
    WarpByScalarFilter, WarpByVectorFilter,
};
use paraviz_io::{
    DatasetReader, IoError, PvdSeriesSource, RawVolumeDescriptor, VtkFileSource, read_dataset,
    read_raw_volume, write_dataset, write_glb, write_html_viewer, write_html_viewer_ab,
};
use paraviz_render::{
    pick_scene, ActorStyle, Camera, CameraPreset, ColorBy, GpuContourEngine, PickResult,
    RenderError, RenderScene, Representation, SceneActor, SceneSettings, ViewportWidget,
    WebGpuRenderer,
};
use paraviz_sources::{
    ArrowSource, ConeSource, CubeSource, CylinderSource, DiskSource, GyroidSource, LineSource,
    PlaneSource, PointCloudSource, SphereSource, SuperquadricSource, TorusSource,
    VectorFieldSource, WaveletSource,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

/// Unified error type for high-level [`ParaViz`] operations.
#[derive(Debug, Error)]
pub enum SessionError {
    #[error("Pipeline error: {0}")]
    Pipeline(#[from] PipelineError),

    #[error("I/O error: {0}")]
    Io(#[from] IoError),

    #[error("WebGPU render error: {0}")]
    Render(#[from] RenderError),

    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("Cannot save node '{0}': evaluate this custom node first")]
    UnsavedCustomNode(String),

    #[error("Node {0:?} not found in session")]
    MissingNode(NodeId),
}

/// Wrapper turning an in-memory [`DataSet`] into a pipeline [`Source`].
#[derive(Debug, Clone)]
pub struct InMemorySource {
    pub label: String,
    pub dataset: Arc<DataSet>,
}

impl Source for InMemorySource {
    fn name(&self) -> &str {
        &self.label
    }

    fn request_information(&self) -> PipelineInfo {
        PipelineInfo {
            bounds: Some(self.dataset.bounds()),
            ..Default::default()
        }
    }

    fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
        Ok((*self.dataset).clone())
    }

    fn execute_arc(&self, _time: f64) -> Result<Arc<DataSet>, PipelineError> {
        Ok(Arc::clone(&self.dataset))
    }
}

/// Recipe for a reproducible source or reader.
///
/// Pass it to [`ParaViz::add_source_cfg`] to create a node, or to
/// [`ParaViz::update_source_cfg`] to change an existing node while keeping its
/// identity and downstream links. The session keeps the recipe for state saves.
/// For an already constructed dataset use [`ParaViz::add_dataset`]. Custom
/// algorithms can implement [`Source`] and use [`ParaViz::add_source`].
///
/// `File` chooses a reader automatically. For explicit reader selection or
/// attribute filtering, use `FileWithReader`. For each association, `None`
/// selects every array and `Some(vec![])` selects none. XDMF skips disabled
/// attributes at read time. Other readers may load them before filtering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SourceConfig {
    Sphere(SphereSource),
    Cube(CubeSource),
    Cone(ConeSource),
    Cylinder(CylinderSource),
    Plane(PlaneSource),
    Line(LineSource),
    Arrow(ArrowSource),
    Disk(DiskSource),
    Torus(TorusSource),
    Wavelet(WaveletSource),
    VectorField(VectorFieldSource),
    Superquadric(SuperquadricSource),
    Gyroid(GyroidSource),
    PointCloud(PointCloudSource),
    File(PathBuf),
    FileWithReader {
        path: PathBuf,
        reader: DatasetReader,
        /// ParaView `PointArrayStatus`: only these point arrays are loaded (`None` = all).
        #[serde(default)]
        point_arrays: Option<Vec<String>>,
        /// ParaView `CellArrayStatus`: only these cell arrays are loaded (`None` = all).
        #[serde(default)]
        cell_arrays: Option<Vec<String>>,
    },
    PvdSeries(PathBuf),
    Embedded(EmbeddedSource),
}

fn is_pvd_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("pvd"))
}

impl SourceConfig {
    /// Human-readable default label for the pipeline browser.
    pub fn default_label(&self) -> String {
        match self {
            Self::Sphere(_) => "Sphere".into(),
            Self::Cube(_) => "Cube".into(),
            Self::Cone(_) => "Cone".into(),
            Self::Cylinder(_) => "Cylinder".into(),
            Self::Plane(_) => "Plane".into(),
            Self::Line(_) => "Line".into(),
            Self::Arrow(_) => "Arrow".into(),
            Self::Disk(_) => "Disk".into(),
            Self::Torus(_) => "Torus".into(),
            Self::Wavelet(_) => "Wavelet".into(),
            Self::VectorField(_) => "VectorField".into(),
            Self::Superquadric(_) => "Superquadric".into(),
            Self::Gyroid(_) => "Gyroid".into(),
            Self::PointCloud(_) => "PointCloud".into(),
            Self::Embedded(_) => "Embedded Dataset".into(),
            Self::File(p) | Self::FileWithReader { path: p, .. } | Self::PvdSeries(p) => p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Dataset")
                .to_string(),
        }
    }

    /// Instantiates a boxed [`Source`] from this configuration.
    pub fn build_source(&self) -> Result<Box<dyn Source>, SessionError> {
        let src: Box<dyn Source> = match self {
            Self::Sphere(s) => Box::new(s.clone()),
            Self::Cube(s) => Box::new(s.clone()),
            Self::Cone(s) => Box::new(s.clone()),
            Self::Cylinder(s) => Box::new(s.clone()),
            Self::Plane(s) => Box::new(s.clone()),
            Self::Line(s) => Box::new(s.clone()),
            Self::Arrow(s) => Box::new(s.clone()),
            Self::Disk(s) => Box::new(s.clone()),
            Self::Torus(s) => Box::new(s.clone()),
            Self::Wavelet(s) => Box::new(s.clone()),
            Self::VectorField(s) => Box::new(s.clone()),
            Self::Superquadric(s) => Box::new(s.clone()),
            Self::Gyroid(s) => Box::new(s.clone()),
            Self::PointCloud(s) => Box::new(s.clone()),
            Self::File(p) if is_pvd_path(p) => Box::new(PvdSeriesSource::new(p)?),
            Self::File(p) => Box::new(VtkFileSource::new(p)),
            Self::FileWithReader {
                path,
                reader,
                point_arrays,
                cell_arrays,
            } if matches!(reader, DatasetReader::Auto | DatasetReader::VtkXml)
                && is_pvd_path(path) =>
            {
                Box::new(PvdSeriesSource::with_selection(
                    path,
                    point_arrays.clone(),
                    cell_arrays.clone(),
                )?)
            }
            Self::FileWithReader {
                path,
                reader,
                point_arrays,
                cell_arrays,
            } => Box::new(VtkFileSource::with_selection(
                path,
                *reader,
                point_arrays.clone(),
                cell_arrays.clone(),
            )),
            Self::PvdSeries(p) => Box::new(PvdSeriesSource::new(p)?),
            Self::Embedded(source) => {
                source.validate()?;
                Box::new(source.clone())
            }
        };
        Ok(src)
    }

    /// Deserializes a [`SourceConfig`] from JSON (used by saved states and Rust traces).
    pub fn from_json(json: impl AsRef<str>) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json.as_ref())
    }
}

/// Recipe for a built-in pipeline filter.
///
/// Use [`ParaViz::add_filter_cfg`] to attach it to an input node, or
/// [`ParaViz::update_filter_cfg`] to replace a recipe in place. Each variant
/// holds the typed parameters of the corresponding algorithm. The session
/// can serialize those parameters and reconstruct the live connections.
///
/// Filters typically differ in which dataset variants and attribute associations
/// they accept. Registration links nodes. Evaluation resolves array names and
/// determines whether the input data can be processed. Multi-input helpers such
/// as [`ParaViz::resample_with_dataset`] take each input as a separate node ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FilterConfig {
    ExtractSurface(ExtractSurface),
    Contour(ContourFilter),
    ContourAuto(ContourFilter),
    Slice(SliceFilter),
    Clip(ClipFilter),
    Threshold(ThresholdFilter),
    StreamTracer(StreamTracerFilter),
    Tube(TubeFilter),
    Glyph(GlyphFilter),
    WarpByVector(WarpByVectorFilter),
    WarpByScalar(WarpByScalarFilter),
    Gradient(GradientFilter),
    Calculator(CalculatorFilter),
    Smooth(SmoothFilter),
    Transform(TransformFilter),
    CellDataToPointData(CellDataToPointDataFilter),
    PointDataToCellData(PointDataToCellDataFilter),
    ProbeOverLine(ProbeOverLineFilter),
    FeatureEdges(FeatureEdgesFilter),
    Connectivity(ConnectivityFilter),
    Shrink(ShrinkFilter),
    CellCenters(CellCentersFilter),
    Reflect(ReflectFilter),
    GenerateNormals(GenerateNormalsFilter),
    Elevation(ElevationFilter),
    Triangulate(TriangulateFilter),
    ExtractEdges(ExtractEdgesFilter),
    CleanPolyData(CleanPolyDataFilter),
    AppendDatasets(AppendDatasetsFilter),
    IntegrateVariables(IntegrateVariablesFilter),
    Decimate(DecimateFilter),
    Delaunay2D(Delaunay2DFilter),
    Delaunay3D(Delaunay3DFilter),
    IsoVolume(IsoVolumeFilter),
    ResampleToImage(ResampleToImageFilter),
    ExtractBlock(ExtractBlockFilter),
    TemporalStatistics(TemporalStatisticsFilter),
    AddTimeSteps(AddTimeStepsFilter),
}

impl FilterConfig {
    /// Human-readable default label for the pipeline browser.
    pub fn default_label(&self) -> &'static str {
        match self {
            Self::ExtractSurface(_) => "ExtractSurface",
            Self::Contour(_) => "Contour",
            Self::ContourAuto(_) => "ContourAuto",
            Self::Slice(_) => "Slice",
            Self::Clip(_) => "Clip",
            Self::Threshold(_) => "Threshold",
            Self::StreamTracer(_) => "StreamTracer",
            Self::Tube(_) => "Tube",
            Self::Glyph(_) => "Glyph",
            Self::WarpByVector(_) => "WarpByVector",
            Self::WarpByScalar(_) => "WarpByScalar",
            Self::Gradient(_) => "Gradient",
            Self::Calculator(_) => "Calculator",
            Self::Smooth(_) => "Smooth",
            Self::Transform(_) => "Transform",
            Self::CellDataToPointData(_) => "CellDataToPointData",
            Self::PointDataToCellData(_) => "PointDataToCellData",
            Self::ProbeOverLine(_) => "ProbeOverLine",
            Self::FeatureEdges(_) => "FeatureEdges",
            Self::Connectivity(_) => "Connectivity",
            Self::Shrink(_) => "Shrink",
            Self::CellCenters(_) => "CellCenters",
            Self::Reflect(_) => "Reflect",
            Self::GenerateNormals(_) => "GenerateNormals",
            Self::Elevation(_) => "Elevation",
            Self::Triangulate(_) => "Triangulate",
            Self::ExtractEdges(_) => "ExtractEdges",
            Self::CleanPolyData(_) => "CleanPolyData",
            Self::AppendDatasets(_) => "AppendDatasets",
            Self::IntegrateVariables(_) => "IntegrateVariables",
            Self::Decimate(_) => "Decimate",
            Self::Delaunay2D(_) => "Delaunay2D",
            Self::Delaunay3D(_) => "Delaunay3D",
            Self::IsoVolume(_) => "IsoVolume",
            Self::ResampleToImage(_) => "ResampleToImage",
            Self::ExtractBlock(_) => "ExtractBlock",
            Self::TemporalStatistics(_) => "TemporalStatistics",
            Self::AddTimeSteps(_) => "AddTimeSteps",
        }
    }

    /// Instantiates a boxed [`Filter`] from this configuration.
    pub fn build_filter(&self) -> Box<dyn Filter> {
        match self {
            Self::ExtractSurface(f) => Box::new(f.clone()),
            Self::Contour(f) => Box::new(f.clone()),
            #[cfg(not(target_arch = "wasm32"))]
            Self::ContourAuto(f) => Box::new(crate::auto_contour::AutoContourFilter::new(f.clone())),
            #[cfg(target_arch = "wasm32")]
            Self::ContourAuto(f) => Box::new(f.clone()),
            Self::Slice(f) => Box::new(f.clone()),
            Self::Clip(f) => Box::new(f.clone()),
            Self::Threshold(f) => Box::new(f.clone()),
            Self::StreamTracer(f) => Box::new(f.clone()),
            Self::Tube(f) => Box::new(f.clone()),
            Self::Glyph(f) => Box::new(f.clone()),
            Self::WarpByVector(f) => Box::new(f.clone()),
            Self::WarpByScalar(f) => Box::new(f.clone()),
            Self::Gradient(f) => Box::new(f.clone()),
            Self::Calculator(f) => Box::new(f.clone()),
            Self::Smooth(f) => Box::new(f.clone()),
            Self::Transform(f) => Box::new(f.clone()),
            Self::CellDataToPointData(f) => Box::new(f.clone()),
            Self::PointDataToCellData(f) => Box::new(f.clone()),
            Self::ProbeOverLine(f) => Box::new(f.clone()),
            Self::FeatureEdges(f) => Box::new(f.clone()),
            Self::Connectivity(f) => Box::new(f.clone()),
            Self::Shrink(f) => Box::new(f.clone()),
            Self::CellCenters(f) => Box::new(f.clone()),
            Self::Reflect(f) => Box::new(f.clone()),
            Self::GenerateNormals(f) => Box::new(f.clone()),
            Self::Elevation(f) => Box::new(f.clone()),
            Self::Triangulate(f) => Box::new(f.clone()),
            Self::ExtractEdges(f) => Box::new(f.clone()),
            Self::CleanPolyData(f) => Box::new(f.clone()),
            Self::AppendDatasets(f) => Box::new(f.clone()),
            Self::IntegrateVariables(f) => Box::new(f.clone()),
            Self::Decimate(f) => Box::new(f.clone()),
            Self::Delaunay2D(f) => Box::new(f.clone()),
            Self::Delaunay3D(f) => Box::new(f.clone()),
            Self::IsoVolume(f) => Box::new(f.clone()),
            Self::ResampleToImage(f) => Box::new(f.clone()),
            Self::ExtractBlock(f) => Box::new(f.clone()),
            Self::TemporalStatistics(f) => Box::new(f.clone()),
            Self::AddTimeSteps(f) => Box::new(f.clone()),
        }
    }

    /// Deserializes a [`FilterConfig`] from JSON (used by saved states and Rust traces).
    pub fn from_json(json: impl AsRef<str>) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json.as_ref())
    }
}

/// Kind of a node stored in [`ParaViz`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum NodeKindConfig {
    Source(Option<SourceConfig>),
    Filter {
        input: NodeIdSerialized,
        config: Option<FilterConfig>,
    },
}

/// Helper alias for serializing node indices cleanly.
pub type NodeIdSerialized = u64;

/// Metadata and display state for a single pipeline node.
///
/// [`Self::dataset`] reads the stored output without running the pipeline.
/// Use [`ParaViz::evaluate`] to obtain the output at the active time. Modify
/// algorithm parameters through the session's configuration methods so its
/// dependency graph and output caches are updated together.
#[derive(Debug, Clone)]
pub struct SessionNode {
    pub id: NodeId,
    pub name: String,
    pub parent: Option<NodeId>,
    pub source_config: Option<SourceConfig>,
    pub filter_config: Option<FilterConfig>,
    pub style: ActorStyle,
    pub cached_dataset: Option<Arc<DataSet>>,
    pub time_steps: Vec<f64>,
    auto_styled: bool,
    in_memory_dataset: Option<Arc<DataSet>>,
    multi_filter_config: Option<MultiFilterConfig>,
}

impl SessionNode {
    /// Returns the most recently evaluated [`DataSet`] for this node, if available.
    pub fn dataset(&self) -> Option<&Arc<DataSet>> {
        self.cached_dataset.as_ref()
    }
}

/// A mutable handle to a single node's presentation.
///
/// [`ParaViz::show`] makes the node visible. [`ParaViz::display`] provides the
/// same handle while retaining its current visibility. Methods take and return
/// the handle for chaining. They change how the scene renders the node's output
/// while leaving its algorithms and data intact.
///
/// ```
/// use paraviz::prelude::*;
///
/// let mut session = ParaViz::new();
/// let node = session.add_source("Wavelet", WaveletSource::default());
/// session.hide(node);
/// session.display(node)?
///     .representation(Representation::Surface)
///     .color_by_point("RTData")
///     .colormap(ColorMapPreset::Inferno)
///     .scalar_range(50.0, 200.0);
/// assert!(!session.node(node)?.style.visible);
/// # Ok::<(), paraviz::SessionError>(())
/// ```
pub struct DisplayHandle<'a> {
    node: &'a mut SessionNode,
}

impl<'a> DisplayHandle<'a> {
    /// Sets whether this node is included in the scene. Hidden outputs can still feed filters.
    pub fn visible(self, visible: bool) -> Self {
        self.node.style.visible = visible;
        self
    }

    /// Chooses how the output is drawn. For example, use `Wireframe` for edges or
    /// `Volume` to raymarch a compatible image dataset.
    pub fn representation(self, repr: Representation) -> Self {
        self.node.style.representation = repr;
        self
    }

    /// Uses a built-in colormap for scalar-colored geometry and the volume transfer function.
    pub fn colormap(self, preset: ColorMapPreset) -> Self {
        let cm = ColorMap::from_preset(preset);
        self.node.style.colormap = cm.clone();
        self.node.style.volume_tf.color_map = cm;
        self
    }

    /// Sets a custom color ramp for geometry and volume rendering while retaining the scalar range.
    pub fn custom_colormap(self, colormap: ColorMap) -> Self {
        self.node.style.colormap = colormap.clone();
        self.node.style.volume_tf.color_map = colormap;
        self
    }

    /// Maps a named point array through the colormap. Multi-component tuples use their magnitude.
    pub fn color_by_point(self, array: impl Into<String>) -> Self {
        self.node.style.color_by = ColorBy::PointScalar {
            array: array.into(),
            component: None,
        };
        self.node.auto_styled = true;
        self
    }

    /// Maps one zero-based component of a point array, such as component `2` of XYZ velocity.
    pub fn color_by_point_component(self, array: impl Into<String>, component: usize) -> Self {
        self.node.style.color_by = ColorBy::PointScalar {
            array: array.into(),
            component: Some(component),
        };
        self.node.auto_styled = true;
        self
    }

    /// Maps a named cell array. Each cell has one tuple, and vectors use their magnitude.
    pub fn color_by_cell(self, array: impl Into<String>) -> Self {
        self.node.style.color_by = ColorBy::CellScalar {
            array: array.into(),
            component: None,
        };
        self.node.auto_styled = true;
        self
    }

    /// Colors a node by a single component of a cell array.
    pub fn color_by_cell_component(self, array: impl Into<String>, component: usize) -> Self {
        self.node.style.color_by = ColorBy::CellScalar {
            array: array.into(),
            component: Some(component),
        };
        self.node.auto_styled = true;
        self
    }

    /// Sets a constant RGBA color in the nominal `0.0..=1.0` range, replacing scalar coloring.
    pub fn solid_color(self, rgba: [f32; 4]) -> Self {
        self.node.style.color_by = ColorBy::Solid(rgba);
        self.node.auto_styled = true;
        self
    }

    /// Sets fixed color bounds for the colormap and volume transfer function. This disables
    /// [`Self::auto_range`]. Use the same bounds on several nodes or time steps when colors
    /// must be directly comparable.
    pub fn scalar_range(self, min: f64, max: f64) -> Self {
        self.node.style.auto_range = false;
        self.node.style.scalar_range = (min, max);
        self.node.style.volume_tf.scalar_range = (min, max);
        self
    }

    /// Controls whether the displayed scalar range follows the data. Disable it to retain
    /// fixed bounds, such as those supplied by [`Self::scalar_range`].
    pub fn auto_range(self, enabled: bool) -> Self {
        self.node.style.auto_range = enabled;
        self
    }

    /// Sets overall actor opacity, clamped to `0.0..=1.0`.
    pub fn opacity(self, opacity: f32) -> Self {
        self.node.style.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// Sets the screen-space point size, with a minimum of one pixel.
    pub fn point_size(self, size: f32) -> Self {
        self.node.style.point_size = size.max(1.0);
        self
    }

    /// Sets the screen-space line width, with a minimum of half a pixel.
    pub fn line_width(self, width: f32) -> Self {
        self.node.style.line_width = width.max(0.5);
        self
    }

    /// Sets the RGBA color of the edge overlay for `SurfaceWithEdges`.
    pub fn edge_color(self, rgba: [f32; 4]) -> Self {
        self.node.style.edge_color = rgba;
        self
    }

    /// Sets the edge-overlay thickness, with a minimum of a quarter pixel.
    pub fn edge_width(self, width: f32) -> Self {
        self.node.style.edge_width = width.max(0.25);
        self
    }

    /// Replaces the volume-specific color and opacity transfer function.
    pub fn volume_tf(self, tf: TransferFunction) -> Self {
        self.node.style.volume_tf = tf;
        self
    }

    /// Sets the raymarch step scale with a minimum of `0.05`. Smaller steps sample more
    /// frequently, which can resolve finer structure at greater rendering cost.
    pub fn volume_step_size(self, step: f32) -> Self {
        self.node.style.volume_step_size = step.max(0.05);
        self
    }

    /// Hides a named or slash-pathed block inside a `MultiBlockDataSet`.
    pub fn hide_block(self, block: impl Into<String>) -> Self {
        self.node.style.hidden_blocks.insert(block.into());
        self
    }

    /// Shows a previously hidden block inside a `MultiBlockDataSet`.
    pub fn show_block(self, block: impl AsRef<str>) -> Self {
        self.node.style.hidden_blocks.remove(block.as_ref());
        self
    }

    /// Sets a solid RGBA color override on a named or slash-pathed block in a `MultiBlockDataSet`.
    pub fn block_color(self, block: impl Into<String>, rgba: [f32; 4]) -> Self {
        self.node.style.block_colors.insert(block.into(), rgba);
        self
    }

    /// Removes any per-block color override for `block`.
    pub fn clear_block_color(self, block: impl AsRef<str>) -> Self {
        self.node.style.block_colors.remove(block.as_ref());
        self
    }
}

/// Serializable configuration for the built-in filters with multiple live inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MultiFilterConfig {
    AppendDatasets,
    ResampleWithDataset,
    StreamTracerWithCustomSource(StreamTracerFilter),
}

impl MultiFilterConfig {
    fn build_filter(&self) -> Box<dyn paraviz_core::MultiInputFilter> {
        match self {
            Self::AppendDatasets => Box::new(AppendDatasetsFilter::new()),
            Self::ResampleWithDataset => Box::new(ResampleWithDatasetFilter),
            Self::StreamTracerWithCustomSource(config) => {
                Box::new(StreamTracerWithCustomSource::new(config.clone()))
            }
        }
    }
}

/// Base directory used by relative file references in a project saved to disk.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ProjectPathBase {
    ProjectDirectory,
}

/// Serializable snapshot of a [`ParaViz`] pipeline, styles, and camera.
///
/// The generic dataset type `D` allows owned [`DataSet`] values or shared
/// [`Arc<DataSet>`] values. References between serialized nodes use IDs stored
/// in this snapshot. Loading reconstructs links using IDs in the new session.
/// The renderer and GPU buffers are created independently of the snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineState<D = DataSet, C = SourceConfig> {
    pub nodes: Vec<SerializedNode<D, C>>,
    pub camera: Camera,
    pub settings: SceneSettings,
    pub time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_probe: Option<(u64, TemporalProbeRequest)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_path_base: Option<ProjectPathBase>,
}

impl<D, C> PipelineState<D, C> {
    pub(crate) fn validate_size(&self) -> Result<(), SessionError> {
        const MAX_SESSION_NODES: usize = 10_000;
        if self.nodes.len() > MAX_SESSION_NODES {
            return Err(PipelineError::ExecutionFailed(format!(
                "Session exceeds maximum node count of {MAX_SESSION_NODES}"
            )).into());
        }
        Ok(())
    }
}

/// One serialized node, including its creation recipe or static output.
///
/// `parent` records a single input. For built-in multi-input filters, `inputs`
/// is the ordered list required to rebuild the connections. A node without a
/// serializable recipe stores its captured output in `custom_dataset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(bound(deserialize = "D: Deserialize<'de>, C: Deserialize<'de>"))]
pub struct SerializedNode<D = DataSet, C = SourceConfig> {
    pub id: u64,
    pub name: String,
    pub parent: Option<u64>,
    pub source: Option<C>,
    pub filter: Option<FilterConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_dataset: Option<D>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_filter: Option<MultiFilterConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_styled: Option<bool>,
    pub style: ActorStyle,
}

/// A scientific visualization session containing a pipeline and its presentation.
///
/// Register inputs and filters to build the graph, then evaluate the outputs you
/// need. Each node has a session-local [`NodeId`] and a display style. Rust
/// session nodes start visible. Hide intermediate nodes to render only the
/// outputs you want, while continuing to use those nodes as filter inputs.
///
/// [`Self::new`] supports CPU-only data work without a GPU. Rendering through
/// [`Self::render_png`] or [`Self::render_rgba`] creates a headless renderer
/// when needed. [`Self::headless`] makes adapter discovery an explicit setup step.
pub struct ParaViz {
    graph: PipelineGraph,
    nodes: Vec<SessionNode>,
    /// Camera used for rendering and pixel-coordinate picking.
    pub camera: Camera,
    /// Scene-wide appearance and overlay settings.
    pub settings: SceneSettings,
    /// Optional world-space guides included when a scene is built.
    pub widgets: Vec<ViewportWidget>,
    /// Optional world-space point to highlight in the rendered scene.
    pub selection_highlight: Option<[f32; 3]>,
    /// Current requested simulation time. Use [`Self::set_time`] to change it
    /// and clear previously evaluated session outputs.
    pub time: f64,
    /// Probe selection saved with the session. Use [`Self::prepare_temporal_probe`] to run it.
    pub temporal_probe: Option<(NodeId, TemporalProbeRequest)>,
    renderer: Option<WebGpuRenderer>,
}

impl Default for ParaViz {
    fn default() -> Self {
        Self::new()
    }
}

impl ParaViz {
    /// Creates an empty [`ParaViz`] session (WebGPU is initialized lazily on first render).
    pub fn new() -> Self {
        Self {
            graph: PipelineGraph::new(),
            nodes: Vec::new(),
            camera: Camera::default(),
            settings: SceneSettings::default(),
            widgets: Vec::new(),
            selection_highlight: None,
            time: 0.0,
            temporal_probe: None,
            renderer: None,
        }
    }

    /// Creates a [`ParaViz`] session and eagerly initializes the headless WebGPU renderer.
    pub fn headless() -> Result<Self, SessionError> {
        let mut s = Self::new();
        s.renderer = Some(WebGpuRenderer::new_headless()?);
        Ok(s)
    }

    /// Adds a custom [`Source`] node to the pipeline.
    ///
    /// Registration requests lightweight metadata. The first call to [`Self::evaluate`]
    /// for this node runs the source. When saving a session, an evaluated custom source
    /// can be captured as a static dataset. Use [`Self::add_source_cfg`] to save a built-in
    /// source as a live recipe with its parameters.
    pub fn add_source(&mut self, label: impl Into<String>, source: impl Source + 'static) -> NodeId {
        let name = label.into();
        let info = source.request_information();
        let id = self.graph.add_source(name.clone(), Box::new(source));
        self.nodes.push(SessionNode {
            id,
            name,
            parent: None,
            source_config: None,
            filter_config: None,
            style: ActorStyle::default(),
            cached_dataset: None,
            time_steps: info.time_steps,
            auto_styled: false,
            in_memory_dataset: None,
            multi_filter_config: None,
        });
        id
    }

    /// Adds a configurable [`SourceConfig`] node to the pipeline.
    ///
    /// Returns the new node ID. File readers can inspect metadata during registration.
    /// The output arrays are materialized on demand when the node is evaluated.
    pub fn add_source_cfg(
        &mut self,
        label: impl Into<String>,
        config: SourceConfig,
    ) -> Result<NodeId, SessionError> {
        let src = config.build_source()?;
        let info = src.request_information();
        let name = label.into();
        let id = self.graph.add_source(name.clone(), src);
        let mut style = ActorStyle::default();
        if matches!(config, SourceConfig::PointCloud(_)) {
            style.representation = Representation::Points;
        } else if matches!(config, SourceConfig::Wavelet(_) | SourceConfig::Gyroid(_)) {
            style.representation = Representation::Surface;
        }
        self.nodes.push(SessionNode {
            id,
            name,
            parent: None,
            source_config: Some(config),
            filter_config: None,
            style,
            cached_dataset: None,
            time_steps: info.time_steps,
            auto_styled: false,
            in_memory_dataset: None,
            multi_filter_config: None,
        });
        Ok(id)
    }

    /// Wraps an in-memory dataset as a pipeline source node.
    pub fn add_dataset(&mut self, label: impl Into<String>, dataset: DataSet) -> NodeId {
        self.add_shared_dataset(label, Arc::new(dataset))
    }

    /// Adds an immutable shared dataset without copying its arrays.
    ///
    /// Use this when an application already stores a dataset in an `Arc`. The node
    /// keeps a reference to it and supplies the same dataset at any requested time.
    pub fn add_shared_dataset(
        &mut self,
        label: impl Into<String>,
        dataset: Arc<DataSet>,
    ) -> NodeId {
        let name = label.into();
        let src = InMemorySource {
            label: name.clone(),
            dataset: Arc::clone(&dataset),
        };
        let id = self.add_source(name, src);
        self.nodes.last_mut().unwrap().in_memory_dataset = Some(dataset);
        id
    }

    /// Opens a scientific file (`.vtk`, `.vtp`, `.vti`, `.vtu`, `.vtr`, `.vts`, `.vtm`, `.pvd`, `.xdmf`, `.xmf`, `.stl`, `.obj`, `.ply`, `.csv`, etc.).
    pub fn open(&mut self, path: impl AsRef<Path>) -> Result<NodeId, SessionError> {
        self.open_with_reader(path, DatasetReader::Auto)
    }

    /// Opens a scientific file using an explicit [`DatasetReader`] (or [`DatasetReader::Auto`]).
    pub fn open_with_reader(
        &mut self,
        path: impl AsRef<Path>,
        reader: DatasetReader,
    ) -> Result<NodeId, SessionError> {
        let path = path.as_ref().to_path_buf();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let cfg = if ext == "pvd" && matches!(reader, DatasetReader::Auto | DatasetReader::VtkXml) {
            SourceConfig::PvdSeries(path)
        } else if reader == DatasetReader::Auto {
            SourceConfig::File(path)
        } else {
            SourceConfig::FileWithReader {
                path,
                reader,
                point_arrays: None,
                cell_arrays: None,
            }
        };
        let label = cfg.default_label();
        self.add_source_cfg(label, cfg)
    }

    /// Registers a file source whose dataset was already loaded (for example on a background worker thread)
    /// without re-reading from disk on the first evaluation.
    pub fn open_preloaded(
        &mut self,
        path: impl AsRef<Path>,
        reader: DatasetReader,
        dataset: DataSet,
        time_steps: Vec<f64>,
    ) -> Result<NodeId, SessionError> {
        let path = path.as_ref().to_path_buf();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let cfg = if ext == "pvd" && matches!(reader, DatasetReader::Auto | DatasetReader::VtkXml) {
            SourceConfig::PvdSeries(path)
        } else if reader == DatasetReader::Auto {
            SourceConfig::File(path)
        } else {
            SourceConfig::FileWithReader {
                path,
                reader,
                point_arrays: None,
                cell_arrays: None,
            }
        };
        let label = cfg.default_label();
        let src = cfg.build_source()?;
        let id = self.graph.add_source(label.clone(), src);
        let arc = Arc::new(dataset);
        self.graph.seed_cached_output(id, arc.clone(), self.time)?;
        let mut style = ActorStyle::default();
        auto_select_color_by(&mut style, &arc);
        if matches!(arc.as_ref(), DataSet::ImageData(_)) {
            style.representation = Representation::Outline;
        }
        self.nodes.push(SessionNode {
            id,
            name: label,
            parent: None,
            source_config: Some(cfg),
            filter_config: None,
            style,
            cached_dataset: Some(arc),
            time_steps,
            auto_styled: true,
            in_memory_dataset: None,
            multi_filter_config: None,
        });
        Ok(id)
    }

    /// Adds a custom [`Filter`] node connected to `input`.
    ///
    /// The input must be an existing node from this session. Registration creates
    /// the connection immediately. The filter runs later when its output is requested.
    /// Use [`Self::add_filter_cfg`] for a built-in filter that should remain editable
    /// when loaded from saved state.
    pub fn add_filter(
        &mut self,
        label: impl Into<String>,
        input: NodeId,
        filter: impl Filter + 'static,
    ) -> Result<NodeId, SessionError> {
        let name = label.into();
        let id = self.graph.add_filter(name.clone(), input, Box::new(filter))?;
        self.nodes.push(SessionNode {
            id,
            name,
            parent: Some(input),
            source_config: None,
            filter_config: None,
            style: ActorStyle::default(),
            cached_dataset: None,
            time_steps: Vec::new(),
            auto_styled: false,
            in_memory_dataset: None,
            multi_filter_config: None,
        });
        Ok(id)
    }

    /// Adds a configurable [`FilterConfig`] node connected to `input`.
    ///
    /// The resulting node has its own style and can itself become a filter input.
    /// Array and geometry errors are usually reported when the pipeline is evaluated.
    pub fn add_filter_cfg(
        &mut self,
        label: impl Into<String>,
        input: NodeId,
        config: FilterConfig,
    ) -> Result<NodeId, SessionError> {
        let flt = config.build_filter();
        let name = label.into();
        let id = self.graph.add_filter(name.clone(), input, flt)?;
        let mut style = ActorStyle::default();
        if matches!(config, FilterConfig::StreamTracer(_)) {
            style.representation = Representation::Wireframe;
        }
        let time_steps = match &config {
            FilterConfig::AddTimeSteps(f) => f.time_values(),
            _ => Vec::new(),
        };
        self.nodes.push(SessionNode {
            id,
            name,
            parent: Some(input),
            source_config: None,
            filter_config: Some(config),
            style,
            cached_dataset: None,
            time_steps,
            auto_styled: false,
            in_memory_dataset: None,
            multi_filter_config: None,
        });
        Ok(id)
    }

    /// Updates an existing configurable source node and invalidates downstream caches.
    ///
    /// Preserves the node ID, label and downstream connections. Source metadata such as
    /// time steps is refreshed, and affected outputs are recomputed on demand.
    pub fn update_source_cfg(
        &mut self,
        id: NodeId,
        config: SourceConfig,
    ) -> Result<(), SessionError> {
        let src = config.build_source()?;
        let info = src.request_information();
        self.graph.update_source(id, src)?;
        let node = self.node_mut(id)?;
        node.source_config = Some(config);
        node.parent = None;
        node.filter_config = None;
        node.in_memory_dataset = None;
        node.multi_filter_config = None;
        node.time_steps = info.time_steps;
        self.invalidate_subtree(id);
        Ok(())
    }

    /// Prepares an isolated trial evaluation of a filter configuration.
    /// The caller can commit the configuration and seed the result after evaluation succeeds.
    pub fn prepare_filter_evaluation(
        &self,
        id: NodeId,
        config: &FilterConfig,
    ) -> Result<PipelineGraph, SessionError> {
        let mut graph = self.graph.fork_upstream(id)?;
        if let Some(parent) = self.graph.parent(id)
            && let Some(data) = self.node(parent)?.dataset()
        {
            graph.seed_cached_output(parent, Arc::clone(data), self.time)?;
        }
        graph.update_filter(id, config.build_filter())?;
        Ok(graph)
    }

    /// Updates an existing configurable filter node and invalidates downstream caches.
    ///
    /// Keeps the existing input and node ID. Use [`Self::prepare_filter_evaluation`] to
    /// try an edit in a separate graph before changing the live pipeline.
    pub fn update_filter_cfg(
        &mut self,
        id: NodeId,
        config: FilterConfig,
    ) -> Result<(), SessionError> {
        let flt = config.build_filter();
        self.graph.update_filter(id, flt)?;
        let node = self.node_mut(id)?;
        node.time_steps = match &config {
            FilterConfig::AddTimeSteps(f) => f.time_values(),
            _ => Vec::new(),
        };
        node.filter_config = Some(config);
        self.invalidate_subtree(id);
        Ok(())
    }

    fn invalidate_subtree(&mut self, root: NodeId) {
        let mut invalidated = std::collections::HashSet::from([root]);
        // Session nodes are stored in topological order.
        for node in &mut self.nodes {
            if invalidated.contains(&node.id)
                || self.graph.inputs(node.id).iter().any(|id| invalidated.contains(id))
            {
                node.cached_dataset = None;
                invalidated.insert(node.id);
            }
        }
    }

    /// Removes `id` and any downstream dependent nodes.
    ///
    /// Returns every removed ID, including any multi-input filter that depended on an
    /// affected node. Other upstream inputs are retained.
    pub fn remove_node(&mut self, id: NodeId) -> Vec<NodeId> {
        let removed = self.graph.remove_node(id);
        self.nodes.retain(|n| !removed.contains(&n.id));
        if self.temporal_probe.as_ref().is_some_and(|(id, _)| removed.contains(id)) {
            self.temporal_probe = None;
        }
        removed
    }

    /// Makes `id` visible and returns a fluent [`DisplayHandle`] to configure its style.
    ///
    /// # Panics
    ///
    /// Panics if `id` is absent from the session. Use [`Self::display`] for a fallible
    /// lookup, and call [`DisplayHandle::visible`] explicitly when needed.
    pub fn show(&mut self, id: NodeId) -> DisplayHandle<'_> {
        self.display(id)
            .expect("NodeId not found in ParaViz::show")
            .visible(true)
    }

    /// Returns a handle to style a node without changing its visibility.
    pub fn display(&mut self, id: NodeId) -> Result<DisplayHandle<'_>, SessionError> {
        self.node_mut(id).map(|node| DisplayHandle { node })
    }

    /// Hides `id` in the 3D scene without removing it from the pipeline.
    pub fn hide(&mut self, id: NodeId) {
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == id) {
            node.style.visible = false;
        }
    }

    /// Sets the active simulation time step.
    ///
    /// `time` uses the units supplied by the data. Use [`Self::all_time_steps`] to choose
    /// an advertised time. This call clears session outputs on a time change. Readers
    /// and temporal filters decide how a subsequent evaluation handles the request.
    pub fn set_time(&mut self, time: f64) {
        if (self.time - time).abs() > 1e-12 {
            self.time = time;
            for n in &mut self.nodes {
                n.cached_dataset = None;
            }
        }
    }

    /// Collects all unique time steps advertised by pipeline sources.
    pub fn all_time_steps(&self) -> Vec<f64> {
        let mut ts: Vec<f64> = self
            .nodes
            .iter()
            .flat_map(|n| n.time_steps.iter().copied())
            .collect();
        ts.sort_by(|a, b| a.total_cmp(b));
        ts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        ts
    }

    /// Creates an independent probe over time steps advertised by the node or its inputs.
    pub fn prepare_temporal_probe(
        &self,
        node: NodeId,
        request: TemporalProbeRequest,
    ) -> Result<TemporalProbe, SessionError> {
        if request.field.is_empty() || request.position.iter().any(|value| !value.is_finite()) {
            return Err(PipelineError::ExecutionFailed(
                "Temporal probe requires a field name and finite coordinates".into(),
            ).into());
        }
        let upstream = self.graph.upstream_nodes(node)?;
        let mut times: Vec<_> = self.nodes.iter()
            .filter(|entry| upstream.contains(&entry.id))
            .flat_map(|entry| entry.time_steps.iter().copied())
            .filter(|time| time.is_finite())
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        if times.is_empty() {
            return Err(PipelineError::ExecutionFailed(
                "The selected node has no advertised time steps".into(),
            ).into());
        }
        Ok(TemporalProbe { graph: self.graph.fork_upstream(node)?, node, times, request })
    }

    /// Evaluates a single node on demand at the current `time`.
    ///
    /// Upstream dependencies are evaluated as needed, including those hidden from the
    /// scene. The graph reuses valid cached results for the same time. The returned
    /// `Arc` owns a shared reference, so you can keep it while editing the pipeline or
    /// selecting a different frame. No GPU is required.
    pub fn evaluate(&mut self, id: NodeId) -> Result<Arc<DataSet>, SessionError> {
        let ds = self.graph.update(id, self.time)?;
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == id) {
            if !node.auto_styled {
                auto_select_color_by(&mut node.style, &ds);
                node.auto_styled = true;
            }
            node.cached_dataset = Some(ds.clone());
        }
        Ok(ds)
    }

    /// Seeds a pre-evaluated dataset (for example from a background worker) for `id` at `time`,
    /// avoiding synchronous re-execution on the main UI thread.
    pub fn seed_evaluated(
        &mut self,
        id: NodeId,
        dataset: Arc<DataSet>,
        time: f64,
    ) -> Result<(), SessionError> {
        self.invalidate_subtree(id);
        self.graph.seed_cached_output(id, dataset.clone(), time)?;
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == id) {
            if !node.auto_styled {
                auto_select_color_by(&mut node.style, &dataset);
                node.auto_styled = true;
            }
            node.cached_dataset = Some(dataset);
        }
        Ok(())
    }

    /// Evaluates all visible nodes in the pipeline.
    ///
    /// This is useful to prepare a scene or surface errors before drawing. The graph
    /// may still run a hidden input if a visible node depends on it.
    pub fn update_visible(&mut self) -> Result<(), SessionError> {
        let visible_ids: Vec<NodeId> = self
            .nodes
            .iter()
            .filter(|n| n.style.visible)
            .map(|n| n.id)
            .collect();
        for id in visible_ids {
            let _ = self.evaluate(id)?;
        }
        Ok(())
    }

    /// Evaluates all nodes in the pipeline.
    pub fn update_all(&mut self) -> Result<(), SessionError> {
        let ids: Vec<NodeId> = self.nodes.iter().map(|n| n.id).collect();
        for id in ids {
            let _ = self.evaluate(id)?;
        }
        Ok(())
    }

    /// Builds a [`RenderScene`] from all evaluated visible nodes.
    ///
    /// Updates the pipeline first, then copies the camera and style settings and
    /// shares each actor's dataset. Pass the scene to a custom renderer, or use
    /// [`Self::render_rgba`] to draw it with the session's headless renderer.
    pub fn build_scene(&mut self) -> Result<RenderScene, SessionError> {
        self.update_visible()?;
        let mut settings = self.settings.clone();
        if settings.show_time_annotation && settings.time_label.is_none() {
            settings.time_label = Some(format!("Time: {:.4}", self.time));
        }
        let mut scene = RenderScene {
            camera: self.camera.clone(),
            actors: Vec::new(),
            settings,
            widgets: self.widgets.clone(),
            selection_highlight: self.selection_highlight,
        };
        for node in &self.nodes {
            if !node.style.visible {
                continue;
            }
            if let Some(ds) = &node.cached_dataset {
                scene.add_actor(SceneActor {
                    id: node.id.0,
                    name: node.name.clone(),
                    dataset: ds.clone(),
                    style: node.style.clone(),
                });
            }
        }
        Ok(scene)
    }

    /// Fits the camera to frame all visible datasets.
    pub fn reset_camera(&mut self) -> Result<(), SessionError> {
        let scene = self.build_scene()?;
        let bounds = scene.bounds();
        self.camera.fit_bounds(&bounds);
        Ok(())
    }

    /// Moves the camera to a standard [`CameraPreset`] framing all visible datasets.
    pub fn camera_preset(&mut self, preset: CameraPreset) -> Result<(), SessionError> {
        let scene = self.build_scene()?;
        let bounds = scene.bounds();
        self.camera.apply_preset(preset, &bounds);
        Ok(())
    }

    /// Sets explicit camera parameters (any `None` field leaves the current value unchanged).
    pub fn set_camera(
        &mut self,
        position: Option<[f32; 3]>,
        focal_point: Option<[f32; 3]>,
        view_up: Option<[f32; 3]>,
        orthographic: Option<bool>,
        ortho_scale: Option<f32>,
        fov_y_deg: Option<f32>,
    ) {
        if let Some(p) = position {
            self.camera.position = glam::Vec3::from_array(p);
        }
        if let Some(t) = focal_point {
            self.camera.target = glam::Vec3::from_array(t);
        }
        if let Some(u) = view_up {
            self.camera.up = glam::Vec3::from_array(u);
        }
        if let Some(ortho) = orthographic {
            self.camera.orthographic = ortho;
        }
        if let Some(scale) = ortho_scale {
            self.camera.ortho_scale = scale;
        }
        if let Some(fov) = fov_y_deg {
            self.camera.fov_y_deg = fov;
        }
    }

    fn ensure_renderer(&mut self) -> Result<&mut WebGpuRenderer, SessionError> {
        if self.renderer.is_none() {
            self.renderer = Some(WebGpuRenderer::new_headless()?);
        }
        Ok(self.renderer.as_mut().unwrap())
    }

    /// Renders the current scene headlessly with WebGPU into an `Rgba8Unorm` byte buffer.
    ///
    /// The buffer contains `width * height * 4` bytes of tightly packed RGBA rows,
    /// starting at the top. Visible nodes are evaluated first. The call can fail
    /// when a pipeline node fails or a compatible graphics adapter is unavailable.
    pub fn render_rgba(&mut self, width: u32, height: u32) -> Result<Vec<u8>, SessionError> {
        let scene = self.build_scene()?;
        let renderer = self.ensure_renderer()?;
        Ok(renderer.render_to_rgba(&scene, width, height)?)
    }

    /// Renders the current scene headlessly with WebGPU and writes a PNG file to `path`.
    ///
    /// Uses the current camera and scene settings at the requested pixel dimensions.
    /// Call [`Self::reset_camera`] or set an explicit camera if you need to frame newly
    /// loaded data. The destination directory must already exist.
    pub fn render_png(
        &mut self,
        path: impl AsRef<Path>,
        width: u32,
        height: u32,
    ) -> Result<(), SessionError> {
        let scene = self.build_scene()?;
        let renderer = self.ensure_renderer()?;
        renderer.render_to_png(&scene, width, height, path)?;
        Ok(())
    }

    /// Renders a 360-degree turntable animation and writes an animated GIF89a file to `path`.
    pub fn render_turntable_gif(
        &mut self,
        path: impl AsRef<Path>,
        width: u32,
        height: u32,
        frames: u32,
        delay_ms: u16,
    ) -> Result<(), SessionError> {
        let count = frames.max(1);
        let saved_cam = self.camera.clone();
        let step_rad = std::f32::consts::TAU / (count as f32);
        let result = self.render_gif_frames(
            path.as_ref(),
            width,
            height,
            count as usize,
            delay_ms,
            |session, frame| {
                if frame > 0 {
                    session.camera.orbit(step_rad, 0.0);
                }
            },
        );
        self.camera = saved_cam;
        result
    }

    /// Renders all advertised pipeline time steps and writes an animated GIF89a file to `path`.
    pub fn render_timeseries_gif(
        &mut self,
        path: impl AsRef<Path>,
        width: u32,
        height: u32,
        delay_ms: u16,
    ) -> Result<(), SessionError> {
        let mut steps = self.all_time_steps();
        let saved_time = self.time;
        if steps.is_empty() {
            steps.push(saved_time);
        }
        let result = self.render_gif_frames(
            path.as_ref(),
            width,
            height,
            steps.len(),
            delay_ms,
            |session, frame| session.set_time(steps[frame]),
        );
        self.set_time(saved_time);
        result
    }

    fn render_gif_frames(
        &mut self,
        path: &Path,
        width: u32,
        height: u32,
        count: usize,
        delay_ms: u16,
        mut prepare: impl FnMut(&mut Self, usize),
    ) -> Result<(), SessionError> {
        use paraviz_io::gif::GifEncoder;
        use std::io::BufWriter;
        let delay_cs = (delay_ms / 10).max(1);
        #[cfg(not(target_arch = "wasm32"))]
        let mut file = {
            let directory = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            tempfile::NamedTempFile::new_in(directory).map_err(IoError::from)?
        };
        #[cfg(not(target_arch = "wasm32"))]
        let output = file.as_file_mut();
        #[cfg(target_arch = "wasm32")]
        let output = std::fs::File::create(path).map_err(IoError::from)?;

        let mut encoder =
            GifEncoder::new(BufWriter::new(output), width, height, delay_cs, count > 1)?;
        for frame in 0..count {
            prepare(self, frame);
            encoder.write_frame(&self.render_rgba(width, height)?)?;
        }
        drop(encoder.finish()?);
        #[cfg(not(target_arch = "wasm32"))]
        file.persist(path)
            .map_err(|error| IoError::from(error.error))?;
        Ok(())
    }

    /// Exports the evaluated dataset of `id` to disk using `paraviz-io`.
    ///
    /// Uses the filename extension to select the writer. The node can be hidden.
    /// Export operates on the scientific data at the current time, with the arrays
    /// supported by that file format. Use [`Self::render_png`] for the visible scene.
    pub fn export_dataset(
        &mut self,
        id: NodeId,
        path: impl AsRef<Path>,
    ) -> Result<(), SessionError> {
        let ds = self.evaluate(id)?;
        write_dataset(path, &ds)?;
        Ok(())
    }

    fn prepare_surface_export(
        &mut self,
        id: NodeId,
        use_node_colormap: bool,
    ) -> Result<(String, paraviz_core::PolyData, Option<ColorMap>, Option<String>), SessionError>
    {
        let ds = self.evaluate(id)?;
        let node = self.node(id)?;
        let name = node.name.clone();
        let style = node.style.clone();
        let poly = match ds.as_ref() {
            DataSet::PolyData(p) => p.clone(),
            other => paraviz_filters::extract_surface(other)?,
        };
        let scalar_name = match &style.color_by {
            ColorBy::PointScalar { array, .. } => Some(array.clone()),
            _ => None,
        };
        let cmap = if use_node_colormap {
            Some(style.colormap)
        } else {
            None
        };
        Ok((name, poly, cmap, scalar_name))
    }

    /// Exports a `PolyData` node (or extracted surface) to a binary glTF 2.0 (`.glb`) file
    /// with optional scalar vertex colors.
    pub fn export_glb(
        &mut self,
        id: NodeId,
        path: impl AsRef<Path>,
        use_node_colormap: bool,
    ) -> Result<(), SessionError> {
        let (_, poly, cmap, scalar_name) = self.prepare_surface_export(id, use_node_colormap)?;
        write_glb(path, &poly, cmap.as_ref(), scalar_name.as_deref())?;
        Ok(())
    }

    /// Exports a `PolyData` node (or extracted surface) to a self-contained interactive
    /// WebGL2 HTML5 3D viewer (`.html`).
    pub fn export_html(
        &mut self,
        id: NodeId,
        path: impl AsRef<Path>,
        use_node_colormap: bool,
    ) -> Result<(), SessionError> {
        let (title, poly, cmap, scalar_name) = self.prepare_surface_export(id, use_node_colormap)?;
        write_html_viewer(path, &poly, &title, cmap.as_ref(), scalar_name.as_deref())?;
        Ok(())
    }

    /// Exports an **A/B comparison** viewer: nodes `id_a` and `id_b` in a single
    /// self-contained `.html` file with one shared (linked) camera, a wipe slider and
    /// a common scalar color-bar legend. Both sides are colored over the union of their
    /// scalar ranges; the scalar array is taken from node A's style (fallback: B's).
    pub fn export_html_ab(
        &mut self,
        id_a: NodeId,
        id_b: NodeId,
        path: impl AsRef<Path>,
        use_node_colormap: bool,
    ) -> Result<(), SessionError> {
        let (name_a, poly_a, cmap_a, scalar_a) =
            self.prepare_surface_export(id_a, use_node_colormap)?;
        let (name_b, poly_b, _cmap_b, scalar_b) =
            self.prepare_surface_export(id_b, use_node_colormap)?;
        let scalar_name = scalar_a.or(scalar_b);
        let cmap = if use_node_colormap { cmap_a } else { None };
        let title = format!("{name_a}  vs  {name_b}");
        write_html_viewer_ab(
            path,
            &poly_a,
            &name_a,
            &poly_b,
            &name_b,
            &title,
            cmap.as_ref(),
            scalar_name.as_deref(),
        )?;
        Ok(())
    }

    /// Loads a raw binary 3D volumetric file as an `ImageData` source node.
    pub fn open_raw_volume(
        &mut self,
        label: impl Into<String>,
        path: impl AsRef<Path>,
        desc: &RawVolumeDescriptor,
    ) -> Result<NodeId, SessionError> {
        let img = read_raw_volume(path, desc)?;
        Ok(self.add_dataset(label, DataSet::ImageData(img)))
    }

    /// Casts a 3D pick ray from pixel `(px, py)` in a `width x height` viewport against visible actors.
    pub fn pick(
        &mut self,
        px: f32,
        py: f32,
        width: u32,
        height: u32,
    ) -> Result<Option<PickResult>, SessionError> {
        let scene = self.build_scene()?;
        Ok(pick_scene(&scene, px, py, width, height))
    }

    /// Extracts an isosurface directly on the GPU via WebGPU Compute Marching Cubes (`GpuContourEngine`)
    /// and adds the resulting `PolyData` to the session as a new node.
    pub fn gpu_contour(
        &mut self,
        label: impl Into<String>,
        input: NodeId,
        field_name: Option<&str>,
        iso_value: f64,
    ) -> Result<NodeId, SessionError> {
        let ds = self.evaluate(input)?;
        let img = ds.as_image_data().ok_or_else(|| {
            PipelineError::ExecutionFailed("GpuContourEngine requires an ImageData dataset".into())
        })?;
        let renderer = self.ensure_renderer()?;
        let engine = GpuContourEngine::from_device(
            Arc::new(renderer.device().clone()),
            Arc::new(renderer.queue().clone()),
        );
        let poly = engine.contour_imagedata(img, field_name.unwrap_or(""), iso_value)?;
        Ok(self.add_dataset(label, DataSet::PolyData(poly)))
    }

    /// Registers a multi-input filter node (e.g. `ResampleWithDataset`, live `AppendDatasets`).
    pub fn add_multi_filter(
        &mut self,
        label: impl Into<String>,
        inputs: Vec<NodeId>,
        filter: Box<dyn paraviz_core::MultiInputFilter>,
    ) -> Result<NodeId, SessionError> {
        let name = label.into();
        let primary_parent = inputs.first().copied();
        let id = self.graph.add_multi_filter(name.clone(), inputs, filter)?;
        self.nodes.push(SessionNode {
            id,
            name,
            parent: primary_parent,
            source_config: None,
            filter_config: None,
            style: ActorStyle::default(),
            cached_dataset: None,
            auto_styled: false,
            in_memory_dataset: None,
            multi_filter_config: None,
            time_steps: Vec::new(),
        });
        Ok(id)
    }

    fn add_multi_filter_cfg(
        &mut self,
        label: impl Into<String>,
        inputs: Vec<NodeId>,
        config: MultiFilterConfig,
    ) -> Result<NodeId, SessionError> {
        let id = self.add_multi_filter(label, inputs, config.build_filter())?;
        self.node_mut(id)?.multi_filter_config = Some(config);
        Ok(id)
    }

    /// Samples `source_node`'s volumetric fields onto `destination_node`'s geometry points.
    pub fn resample_with_dataset(
        &mut self,
        source_node: NodeId,
        destination_node: NodeId,
    ) -> Result<NodeId, SessionError> {
        self.add_multi_filter_cfg(
            "ResampleWithDataset",
            vec![source_node, destination_node],
            MultiFilterConfig::ResampleWithDataset,
        )
    }

    /// Traces streamlines through `field_node`'s vector field using `seed_node`'s points as seeds.
    pub fn stream_tracer_with_custom_source(
        &mut self,
        field_node: NodeId,
        seed_node: NodeId,
        config: StreamTracerFilter,
    ) -> Result<NodeId, SessionError> {
        let id = self.add_multi_filter_cfg(
            "StreamTracerWithCustomSource",
            vec![field_node, seed_node],
            MultiFilterConfig::StreamTracerWithCustomSource(config),
        )?;
        if let Ok(n) = self.node_mut(id) {
            n.style.representation = Representation::Wireframe;
        }
        Ok(id)
    }

    /// Appends multiple live pipeline nodes together into a single combined mesh/grid.
    pub fn append_nodes(&mut self, inputs: Vec<NodeId>) -> Result<NodeId, SessionError> {
        self.add_multi_filter_cfg(
            "AppendDatasets",
            inputs,
            MultiFilterConfig::AppendDatasets,
        )
    }

    /// Returns an immutable slice of all pipeline nodes.
    pub fn nodes(&self) -> &[SessionNode] {
        &self.nodes
    }

    /// Returns a reference to a node by [`NodeId`].
    pub fn node(&self, id: NodeId) -> Result<&SessionNode, SessionError> {
        self.nodes
            .iter()
            .find(|n| n.id == id)
            .ok_or(SessionError::MissingNode(id))
    }

    /// Returns a mutable reference to a node by [`NodeId`].
    pub fn node_mut(&mut self, id: NodeId) -> Result<&mut SessionNode, SessionError> {
        self.nodes
            .iter_mut()
            .find(|n| n.id == id)
            .ok_or(SessionError::MissingNode(id))
    }

    /// Serializes the configurable pipeline nodes, custom in-memory datasets, styles, camera, and settings to JSON.
    ///
    /// Built-in recipes and their links are preserved. File inputs keep their paths.
    /// Custom algorithms without a serializable recipe require a cached result and
    /// are restored as static data. Use [`Self::add_dataset`] to register an existing
    /// dataset for serialization even before its first evaluation.
    pub fn save_state_json(&self) -> Result<String, SessionError> {
        Ok(serde_json::to_string_pretty(
            &self.shared_state_snapshot()?,
        )?)
    }

    /// Captures project state with owned custom datasets.
    pub fn state_snapshot(&self) -> Result<PipelineState, SessionError> {
        self.capture_state(|dataset| (**dataset).clone())
    }

    /// Captures a project snapshot backed by existing immutable dataset allocations.
    ///
    /// Use this to maintain history without duplicating mesh or volume buffers.
    /// Restore it with [`Self::from_shared_state_snapshot`].
    pub fn shared_state_snapshot(&self) -> Result<PipelineState<Arc<DataSet>>, SessionError> {
        self.capture_state(Arc::clone)
    }

    fn capture_state<D>(
        &self,
        capture: impl Fn(&Arc<DataSet>) -> D,
    ) -> Result<PipelineState<D>, SessionError> {
        Ok(PipelineState {
            nodes: self
                .nodes
                .iter()
                .map(|n| {
                    let custom_dataset = if n.source_config.is_none()
                        && n.filter_config.is_none()
                        && n.multi_filter_config.is_none()
                    {
                        let dataset = n.in_memory_dataset.clone()
                            .or_else(|| n.cached_dataset.clone())
                            .or_else(|| self.graph.cached_output(n.id))
                            .ok_or_else(|| SessionError::UnsavedCustomNode(n.name.clone()))?;
                        Some(capture(&dataset))
                    } else {
                        None
                    };
                    let inputs = if n.multi_filter_config.is_some() {
                        self.graph.inputs(n.id).into_iter().map(|id| id.0).collect()
                    } else {
                        Vec::new()
                    };
                    Ok(SerializedNode {
                        id: n.id.0,
                        name: n.name.clone(),
                        parent: n.parent.map(|p| p.0),
                        source: n.source_config.clone(),
                        filter: n.filter_config.clone(),
                        custom_dataset,
                        multi_filter: n.multi_filter_config.clone(),
                        inputs,
                        auto_styled: Some(n.auto_styled),
                        style: n.style.clone(),
                    })
                })
                .collect::<Result<_, SessionError>>()?,
            camera: self.camera.clone(),
            settings: self.settings.clone(),
            time: self.time,
            temporal_probe: self.temporal_probe.clone().map(|(id, request)| (id.0, request)),
            project_path_base: None,
        })
    }

    /// Reconstructs a [`ParaViz`] session from a JSON state produced by [`Self::save_state_json`].
    pub fn load_state_json(json: impl AsRef<str>) -> Result<Self, SessionError> {
        let state = serde_json::from_str(json.as_ref())?;
        Self::from_state_snapshot(state)
    }

    /// Restores a session from a state snapshot with its file paths already resolved.
    pub fn from_state_snapshot(state: PipelineState) -> Result<Self, SessionError> {
        Self::restore_state(state)
    }

    /// Reconstructs a session while sharing a snapshot's immutable datasets.
    pub fn from_shared_state_snapshot(
        state: PipelineState<Arc<DataSet>>,
    ) -> Result<Self, SessionError> {
        Self::restore_state(state)
    }

    fn restore_state<D: Into<Arc<DataSet>>>(state: PipelineState<D>) -> Result<Self, SessionError> {
        const MAX_PIPELINE_DEPTH: usize = 256;
        state.validate_size()?;
        if state.project_path_base.is_some() {
            return Err(IoError::InvalidData(
                "This state has relative datasets. Open the project from its file location.".into()
            ).into());
        }
        let mut pv = Self::new();
        pv.camera = state.camera;
        pv.settings = state.settings;
        pv.time = state.time;

        let mut id_map: HashMap<u64, NodeId> = HashMap::new();
        let mut depth_map: HashMap<u64, usize> = HashMap::new();
        for sn in state.nodes {
            let resolve_inputs = |ids: &[u64]| -> Result<(Vec<NodeId>, usize), SessionError> {
                let mut inputs = Vec::with_capacity(ids.len());
                let mut depth = 0;
                for old_id in ids {
                    inputs.push(*id_map.get(old_id)
                        .ok_or(SessionError::MissingNode(NodeId(*old_id)))?);
                    depth = depth.max(depth_map[old_id] + 1);
                }
                if depth > MAX_PIPELINE_DEPTH {
                    return Err(PipelineError::ExecutionFailed(format!(
                        "Session pipeline depth exceeds limit of {MAX_PIPELINE_DEPTH}"
                    )).into());
                }
                Ok((inputs, depth))
            };
            let (new_id, depth) = if let Some(src) = sn.source {
                (pv.add_source_cfg(sn.name, src)?, 0)
            } else if let Some(config) = sn.multi_filter {
                let (inputs, depth) = resolve_inputs(&sn.inputs)?;
                (pv.add_multi_filter_cfg(sn.name, inputs, config)?, depth)
            } else if let (Some(old_parent), Some(flt)) = (sn.parent, sn.filter) {
                let (inputs, depth) = resolve_inputs(&[old_parent])?;
                (pv.add_filter_cfg(sn.name, inputs[0], flt)?, depth)
            } else if let Some(ds) = sn.custom_dataset {
                (pv.add_shared_dataset(sn.name, ds.into()), 0)
            } else {
                continue;
            };
            if let Ok(node) = pv.node_mut(new_id) {
                node.style = sn.style;
                node.auto_styled = sn.auto_styled.unwrap_or(true);
            }
            id_map.insert(sn.id, new_id);
            depth_map.insert(sn.id, depth);
        }
        pv.temporal_probe = state.temporal_probe.and_then(|(id, request)| {
            id_map.get(&id).copied().map(|id| (id, request))
        });
        Ok(pv)
    }

    /// Generates an executable Rust code snippet reproducing the current pipeline via the `paraviz` API
    /// (equivalent to ParaView's Python Trace).
    ///
    /// The generated PNG export uses the scene's top and bottom background
    /// colors and its background transparency setting.
    pub fn to_rust_trace(&self) -> String {
        fn raw_str(s: &str) -> String {
            let mut hashes = "#".to_string();
            while s.contains(&format!("\"{hashes}")) {
                hashes.push('#');
            }
            format!("r{hashes}\"{s}\"{hashes}")
        }

        let mut out = String::from(
            "use paraviz::prelude::*;\n\nfn main() -> Result<(), Box<dyn std::error::Error>> {\n    let mut pv = ParaViz::new();\n",
        );
        let mut var_names: HashMap<NodeId, String> = HashMap::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            let var = format!("node_{}", idx);
            if let Some(src) = &node.source_config {
                let json = serde_json::to_string(src).unwrap_or_default();
                out.push_str(&format!(
                    "    let {var} = pv.add_source_cfg({:?}, SourceConfig::from_json({})?)?;\n",
                    node.name,
                    raw_str(&json)
                ));
            } else if let (Some(parent), Some(flt)) = (node.parent, &node.filter_config) {
                let pvar = var_names.get(&parent).cloned().unwrap_or_else(|| "node_0".into());
                let json = serde_json::to_string(flt).unwrap_or_default();
                out.push_str(&format!(
                    "    let {var} = pv.add_filter_cfg({:?}, {pvar}, FilterConfig::from_json({})?)?;\n",
                    node.name,
                    raw_str(&json)
                ));
            } else {
                out.push_str(&format!("    // In-memory custom node {:?} (recreate via add_dataset/gpu_contour)\n", node.name));
                continue;
            }
            if node.style.visible {
                out.push_str(&format!(
                    "    pv.show({var})\n        .representation(Representation::{:?})\n",
                    node.style.representation
                ));
                if let Some(preset) = ColorMapPreset::ALL
                    .iter()
                    .find(|p| p.name() == node.style.colormap.name)
                {
                    out.push_str(&format!("        .colormap(ColorMapPreset::{preset:?})\n"));
                }
                match &node.style.color_by {
                    ColorBy::PointScalar { array, component: None } => {
                        out.push_str(&format!("        .color_by_point({array:?})\n"));
                    }
                    ColorBy::PointScalar {
                        array,
                        component: Some(c),
                    } => {
                        out.push_str(&format!(
                            "        .color_by_point_component({array:?}, {c})\n"
                        ));
                    }
                    ColorBy::CellScalar { array, .. } => {
                        out.push_str(&format!("        .color_by_cell({array:?})\n"));
                    }
                    ColorBy::Solid(rgba) => {
                        out.push_str(&format!(
                            "        .solid_color([{:.4}, {:.4}, {:.4}, {:.4}])\n",
                            rgba[0], rgba[1], rgba[2], rgba[3]
                        ));
                    }
                }
                if !node.style.auto_range {
                    out.push_str(&format!(
                        "        .scalar_range({:.6}, {:.6})\n",
                        node.style.scalar_range.0, node.style.scalar_range.1
                    ));
                }
                out.push_str(&format!(
                    "        .opacity({:.3})\n        .line_width({:.2})\n        .point_size({:.2});\n",
                    node.style.opacity, node.style.line_width, node.style.point_size
                ));
            } else {
                out.push_str(&format!("    pv.hide({var});\n"));
            }
            var_names.insert(node.id, var);
        }
        out.push_str(&format!(
            "    pv.camera.position = [{:.4}, {:.4}, {:.4}].into();\n",
            self.camera.position.x, self.camera.position.y, self.camera.position.z
        ));
        out.push_str(&format!(
            "    pv.camera.target = [{:.4}, {:.4}, {:.4}].into();\n",
            self.camera.target.x, self.camera.target.y, self.camera.target.z
        ));
        out.push_str(&format!(
            "    pv.camera.up = [{:.4}, {:.4}, {:.4}].into();\n",
            self.camera.up.x, self.camera.up.y, self.camera.up.z
        ));
        out.push_str(&format!(
            "    pv.camera.fov_y_deg = {:.2};\n",
            self.camera.fov_y_deg
        ));
        out.push_str(&format!(
            "    pv.settings.bg_top = {:?};\n    pv.settings.bg_bottom = {:?};\n    pv.settings.transparent_background = {};\n",
            self.settings.bg_top, self.settings.bg_bottom, self.settings.transparent_background
        ));
        out.push_str(&format!(
            "    pv.settings.edl_enabled = {};\n    pv.settings.msaa_samples = {};\n",
            self.settings.edl_enabled, self.settings.msaa_samples
        ));
        out.push_str("    pv.render_png(\"output.png\", 1280, 720)?;\n    Ok(())\n}\n");
        out
    }

    /// Convenience helper matching [`read_dataset`] without adding to a pipeline.
    pub fn read_file(path: impl AsRef<Path>) -> Result<DataSet, SessionError> {
        Ok(read_dataset(path)?)
    }
}

fn auto_select_color_by(style: &mut ActorStyle, dataset: &DataSet) {
    if let Some(pd) = dataset.point_data() {
        if let Some(arr) = pd.active_scalars_array() {
            style.color_by = ColorBy::PointScalar {
                array: arr.name.clone(),
                component: None,
            };
            let rng = arr.range(None);
            style.scalar_range = rng;
            style.volume_tf.scalar_range = rng;
            return;
        }
        if let Some(arr) = pd.active_vectors_array() {
            style.color_by = ColorBy::PointScalar {
                array: arr.name.clone(),
                component: None,
            };
            let rng = arr.range(None);
            style.scalar_range = rng;
            style.volume_tf.scalar_range = rng;
            return;
        }
    }
    if let Some(cd) = dataset.cell_data()
        && let Some(arr) = cd.active_scalars_array()
    {
        style.color_by = ColorBy::CellScalar {
            array: arr.name.clone(),
            component: None,
        };
        let rng = arr.range(None);
        style.scalar_range = rng;
        style.volume_tf.scalar_range = rng;
    }
}
