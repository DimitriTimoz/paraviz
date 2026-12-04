//! Native project file I/O, relative dataset paths, and self-contained exports.

use crate::embedded_source::EmbeddedFrame;
use crate::session::{
    ParaViz, PipelineState, ProjectPathBase, SerializedNode, SessionError, SourceConfig,
};
use paraviz_core::{BoxedSource, DataSet};
use paraviz_io::{IoError, resolve_safe_path};
use serde::ser::{Error as _, Serialize, SerializeSeq, Serializer};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Controls whether a saved project links to datasets or includes their evaluated data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectSaveMode {
    /// Preserve original readers and use relative paths for files under the project directory.
    Referenced,
    /// Include every advertised time step of each file source in the project JSON.
    Embedded,
}

impl ParaViz {
    /// Writes a native project atomically so an unsuccessful save leaves any existing file intact.
    ///
    /// [`ProjectSaveMode::Referenced`] keeps source paths. Move the project
    /// together with any datasets stored beneath its directory to preserve
    /// relative links. [`ProjectSaveMode::Embedded`] reads every advertised
    /// time step of file sources, which can increase save time and disk usage.
    /// Choose this mode when reopening on a machine without the source files.
    pub fn save_project(
        &self,
        path: impl AsRef<Path>,
        mode: ProjectSaveMode,
    ) -> Result<(), SessionError> {
        let path = project_location(path.as_ref())?;
        let directory = project_directory(&path)?;
        let mut state = self.shared_state_snapshot()?;
        if mode == ProjectSaveMode::Referenced {
            for node in &mut state.nodes {
                let Some(source_path) = node.source.as_mut().and_then(file_path) else {
                    continue;
                };
                let absolute = std::path::absolute(&*source_path).map_err(IoError::from)?;
                let relative = absolute
                    .strip_prefix(directory)
                    .ok()
                    .and_then(portable_relative_path)
                    .filter(|relative| resolve_safe_path(directory, relative).is_ok());
                *source_path = match relative {
                    Some(relative) => {
                        state.project_path_base = Some(ProjectPathBase::ProjectDirectory);
                        PathBuf::from(relative)
                    }
                    None => absolute,
                };
            }
        }

        let mut output = tempfile::NamedTempFile::new_in(directory).map_err(IoError::from)?;
        {
            let mut writer = BufWriter::new(output.as_file_mut());
            match mode {
                ProjectSaveMode::Referenced => serde_json::to_writer_pretty(&mut writer, &state)?,
                ProjectSaveMode::Embedded => {
                    serde_json::to_writer(&mut writer, &embedded_project(state)?)?
                }
            }
            writer.flush().map_err(IoError::from)?;
        }
        output
            .persist(&path)
            .map_err(|error| IoError::from(error.error))?;
        Ok(())
    }

    /// Opens a native project, resolving project-relative sources from the location of the JSON.
    pub fn load_project(path: impl AsRef<Path>) -> Result<Self, SessionError> {
        Self::load_project_with_relocation(path, |_| None)
    }

    /// Opens a project, asking for a replacement when a referenced source has moved.
    /// The callback receives the resolved missing path once per distinct source.
    /// The project's JSON is unchanged until it is explicitly saved again.
    pub fn load_project_with_relocation(
        path: impl AsRef<Path>,
        mut relocate: impl FnMut(&Path) -> Option<PathBuf>,
    ) -> Result<Self, SessionError> {
        let path = project_location(path.as_ref())?;
        let directory = project_directory(&path)?;
        let file = File::open(&path).map_err(IoError::from)?;
        let mut state: PipelineState<Arc<DataSet>> = serde_json::from_reader(BufReader::new(file))?;
        state.validate_size()?;
        let project_relative = state.project_path_base.take().is_some();
        let mut relocated = HashMap::new();
        for node in &mut state.nodes {
            let Some(source_path) = node.source.as_mut().and_then(file_path) else {
                continue;
            };
            let candidate = if project_relative && source_path.is_relative() {
                let relative = source_path.to_str().ok_or_else(|| {
                    IoError::InvalidData("Invalid text in project-relative dataset path".into())
                })?;
                resolve_safe_path(directory, relative)?;
                directory.join(relative)
            } else {
                std::path::absolute(&*source_path).map_err(IoError::from)?
            };
            *source_path = if candidate.try_exists().map_err(IoError::from)? {
                candidate
            } else if let Some(replacement) = relocated.get(&candidate) {
                PathBuf::from(replacement)
            } else {
                let replacement =
                    relocate(&candidate).ok_or_else(|| IoError::MissingFile(candidate.clone()))?;
                let replacement = std::path::absolute(replacement).map_err(IoError::from)?;
                if !replacement.try_exists().map_err(IoError::from)? {
                    return Err(IoError::MissingFile(replacement).into());
                }
                relocated.insert(candidate, replacement.clone());
                replacement
            };
        }
        Self::from_shared_state_snapshot(state)
    }
}

enum SavedSource {
    Config(SourceConfig),
    Embedded {
        source: BoxedSource,
        label: String,
        current_time: f64,
    },
}

#[derive(serde::Serialize)]
struct EmbeddedProjectFrames<'a> {
    frames: FrameSequence<'a>,
}

impl Serialize for SavedSource {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Config(config) => config.serialize(serializer),
            Self::Embedded {
                source,
                label,
                current_time,
            } => serializer.serialize_newtype_variant(
                "SourceConfig",
                0,
                "Embedded",
                &EmbeddedProjectFrames {
                    frames: FrameSequence {
                        source: source.as_ref(),
                        label,
                        current_time: *current_time,
                    },
                },
            ),
        }
    }
}

struct FrameSequence<'a> {
    source: &'a dyn paraviz_core::Source,
    label: &'a str,
    current_time: f64,
}

impl Serialize for FrameSequence<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut times = self.source.request_information().time_steps;
        times.retain(|time| time.is_finite());
        times.sort_by(f64::total_cmp);
        times.dedup();
        let static_source = times.is_empty();
        if static_source {
            times.push(self.current_time);
        }
        let mut seq = serializer.serialize_seq(Some(times.len()))?;
        for at in times {
            let time = (!static_source).then_some(at);
            let dataset = self.source.execute_arc(at).map_err(|error| {
                S::Error::custom(format!(
                    "Cannot embed '{}' at time {at}: {error}",
                    self.label
                ))
            })?;
            seq.serialize_element(&EmbeddedFrame { time, dataset })?;
        }
        seq.end()
    }
}

fn embedded_project(
    state: PipelineState<Arc<DataSet>>,
) -> Result<PipelineState<Arc<DataSet>, SavedSource>, SessionError> {
    let time = state.time;
    let nodes = state
        .nodes
        .into_iter()
        .map(|node| {
            let source = node
                .source
                .map(|mut config| -> Result<SavedSource, SessionError> {
                    if file_path(&mut config).is_some() {
                        Ok(SavedSource::Embedded {
                            source: config.build_source()?,
                            label: node.name.clone(),
                            current_time: time,
                        })
                    } else {
                        Ok(SavedSource::Config(config))
                    }
                })
                .transpose()?;
            Ok::<_, SessionError>(SerializedNode {
                id: node.id,
                name: node.name,
                parent: node.parent,
                source,
                filter: node.filter,
                custom_dataset: node.custom_dataset,
                multi_filter: node.multi_filter,
                inputs: node.inputs,
                auto_styled: node.auto_styled,
                style: node.style,
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(PipelineState {
        nodes,
        camera: state.camera,
        settings: state.settings,
        time,
        temporal_probe: state.temporal_probe,
        project_path_base: state.project_path_base,
    })
}

fn file_path(config: &mut SourceConfig) -> Option<&mut PathBuf> {
    match config {
        SourceConfig::File(path)
        | SourceConfig::FileWithReader { path, .. }
        | SourceConfig::PvdSeries(path) => Some(path),
        _ => None,
    }
}

fn project_location(path: &Path) -> Result<PathBuf, SessionError> {
    Ok(std::path::absolute(path).map_err(IoError::from)?)
}

fn project_directory(path: &Path) -> Result<&Path, SessionError> {
    path.parent()
        .ok_or_else(|| IoError::InvalidData("Project path must name a file".into()).into())
}

fn portable_relative_path(relative: &Path) -> Option<String> {
    let parts: Vec<_> = relative
        .components()
        .map(|component| component.as_os_str().to_str())
        .collect::<Option<_>>()?;
    let path = parts.join("/");
    (!path.is_empty() && path.trim() == path).then_some(path)
}
