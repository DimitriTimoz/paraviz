//! ParaViz WebGPU (`wgpu`) scientific visualization rendering engine.
//!
//! Provides camera math, scene/style definitions, WGSL shaders, mesh/volume preparation,
//! 3D raycast picking, GPU compute Marching Cubes contouring, and a cached headless/live
//! [`WebGpuRenderer`] supporting Surface, SurfaceWithEdges, Wireframe, Points (sphere impostors),
//! Volume raymarching, Outline, 3D Viewport Widgets, Eye-Dome Lighting, 4x MSAA, and 3D Axes Gizmo.
//!
//! Build a [`RenderScene`] from a camera, visual settings and [`SceneActor`]s.
//! Each actor holds a shared dataset and controls its own representation and
//! scalar mapping. A renderer caches uploaded geometry by actor ID. Keep IDs
//! stable across frames and unique for actors that share a renderer.
//!
//! Use [`WebGpuRenderer::new_headless`] for offscreen rendering. Read pixels
//! with [`WebGpuRenderer::render_to_rgba`], write a file with
//! [`WebGpuRenderer::render_to_png`], or retain the result on the GPU with
//! [`WebGpuRenderer::render_to_texture`]. If your application already has a
//! WebGPU device and queue, use [`WebGpuRenderer::from_device`] and render to
//! your own color view with [`WebGpuRenderer::render_to_view`].

pub mod camera;
pub mod compute;
mod fxhash;
pub mod legend;
pub mod mesh_prep;
pub mod pick;
pub mod renderer;
pub mod scene;
pub mod shaders;

pub use camera::{Camera, CameraPreset};
pub use compute::GpuContourEngine;
pub use pick::{pick_scene, PickResult};
pub use renderer::{RenderError, WebGpuRenderer};
pub use scene::{
    ActorStyle, ColorBy, RenderScene, Representation, ScalarBarConfig, SceneActor, SceneSettings,
    ViewportAnnotation, ViewportWidget,
};
