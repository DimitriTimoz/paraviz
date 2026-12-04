//! Procedural geometric and analytical scientific dataset sources for ParaViz
//! (equivalent to ParaView's Sources menu / `vtkSphereSource`, `vtkRTAnalyticSource`, etc.).
//!
//! Geometric generators such as [`SphereSource`] and [`PlaneSource`] create
//! polygonal datasets. Analytical generators such as [`WaveletSource`] and
//! [`VectorFieldSource`] produce sampled fields. Use them to prototype a
//! pipeline without reading files or to generate controlled test data.
//!
//! The built-in sources implement [`paraviz_core::Source`]. Call
//! [`paraviz_core::Source::execute`] for a standalone dataset or add the
//! source to a [`paraviz_core::PipelineGraph`] to evaluate it on demand.
//!
//! ```
//! use paraviz_core::Source;
//! use paraviz_sources::WaveletSource;
//!
//! let source = WaveletSource::with_extent(2);
//! let dataset = source.execute(0.0)?;
//! assert_eq!(dataset.num_points(), 5 * 5 * 5);
//! assert!(dataset.point_data().unwrap().get("RTData").is_some());
//! # Ok::<(), paraviz_core::PipelineError>(())
//! ```

pub mod analytical;
pub mod geometric;

pub use analytical::{
    GyroidSource, PointCloudSource, SuperquadricSource, VectorFieldKind, VectorFieldSource,
    WaveletSource,
};
pub use geometric::{
    ArrowSource, ConeSource, CubeSource, CylinderSource, DiskSource, LineSource, PlaneSource,
    SphereSource, TorusSource,
};
