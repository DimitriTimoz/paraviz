//! ParaViz parallel scientific visualization filters.
//!
//! Includes surface extraction, Marching Cubes/Tetrahedra contouring, plane slicing,
//! implicit-function clipping, scalar thresholding, RK4/RK45 streamline tracing,
//! parallel-transport tubes, 3D glyphs, vector/scalar warping, gradients/vorticity/Q-criterion,
//! expression calculator, Laplacian/Taubin smoothing, affine transforms, probing,
//! feature edges, connectivity, shrinking, cell centers, reflection, normals generation,
//! elevation scalars, dataset appending, and histograms.
//!
//! # Pick the operation that matches your output
//!
//! | Goal | Filter |
//! | --- | --- |
//! | Find the surface where a field reaches a value | [`ContourFilter`] |
//! | Sample an arbitrary plane through a mesh or volume | [`SliceFilter`] |
//! | Keep one side of a geometric boundary and cut intersected cells | [`ClipFilter`] |
//! | Extract existing cells based on a field range | [`ThresholdFilter`] |
//! | Compute a new point or cell array from an expression | [`CalculatorFilter`] |
//! | Convert between values associated with points and cells | [`CellDataToPointDataFilter`] or [`PointDataToCellDataFilter`] |
//! | Sample a field along a line or onto a new grid | [`ProbeOverLineFilter`] or [`ResampleToImageFilter`] |
//! | Sample fields at the points of another dataset | [`ResampleWithDatasetFilter`] |
//! | Integrate a vector field from seed points | [`StreamTracerFilter`] |
//! | Make a polygonal boundary from a volume mesh | [`ExtractSurface`] |
//! | Integrate values weighted by geometric measure | [`IntegrateVariablesFilter`] |
//!
//! Use [`paraviz_core::Filter::apply`] for a one-off transformation or register
//! the algorithm with [`paraviz_core::PipelineGraph`] when the inputs and results
//! should be evaluated on demand. Check the filter's supported dataset variants
//! and association. An array with the right name in cell data may require
//! conversion before an algorithm that samples point data can use it.

pub mod append;
pub mod calculator;
pub mod cell_centers;
pub mod clean;
pub mod clip;
pub mod connectivity;
pub mod contour;
pub mod decimate;
pub mod delaunay;
pub mod elevation;
pub mod extract_block;
pub mod extract_edges;
pub mod feature_edges;
pub mod glyph;
pub mod gradient;
pub mod histogram;
pub mod integrate;
pub mod isovolume;
pub mod normals;
pub mod probe;
pub mod reflect;
pub mod resample;
pub mod shrink;
pub mod slice;
pub mod smooth;
pub mod streamlines;
pub mod surface;
pub mod temporal;
pub mod threshold;
pub mod transform;
pub mod triangulate;
pub mod tube;
mod util;
pub mod warp;

pub use append::{append_datasets, AppendDatasetsFilter};
pub use calculator::CalculatorFilter;
pub use cell_centers::CellCentersFilter;
pub use clean::CleanPolyDataFilter;
pub use clip::{ClipFilter, ImplicitFunction};
pub use connectivity::ConnectivityFilter;
pub use contour::ContourFilter;
pub use decimate::DecimateFilter;
pub use delaunay::{Delaunay2DFilter, Delaunay3DFilter};
pub use elevation::ElevationFilter;
pub use extract_block::ExtractBlockFilter;
pub use extract_edges::ExtractEdgesFilter;
pub use feature_edges::FeatureEdgesFilter;
pub use glyph::{GlyphFilter, GlyphShape, ScaleMode};
pub use gradient::GradientFilter;
pub use histogram::{compute_histogram, HistogramResult};
pub use integrate::IntegrateVariablesFilter;
pub use isovolume::IsoVolumeFilter;
pub use normals::GenerateNormalsFilter;
pub use probe::{CellDataToPointDataFilter, PointDataToCellDataFilter, ProbeOverLineFilter, sample_point_component};
pub use reflect::{ReflectFilter, ReflectPlane};
pub use resample::{ResampleToImageFilter, ResampleWithDatasetFilter};
pub use shrink::ShrinkFilter;
pub use slice::SliceFilter;
pub use smooth::{SmoothFilter, SmoothingMethod};
pub use streamlines::{
    IntegrationDirection, Integrator, SeedSource, StreamTracerFilter, StreamTracerWithCustomSource,
};
pub use surface::{extract_surface, ExtractSurface};
pub use temporal::{interpolate_datasets, AddTimeStepsFilter, TemporalStatisticsFilter};
pub use threshold::ThresholdFilter;
pub use transform::TransformFilter;
pub use triangulate::TriangulateFilter;
pub use tube::TubeFilter;
pub use warp::{WarpByScalarFilter, WarpByVectorFilter};
