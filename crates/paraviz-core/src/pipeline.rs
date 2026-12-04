//! Demand-driven visualization pipeline (equivalent to VTK's `vtkAlgorithm` + `vtkExecutive`).

use crate::dataset::{BoundingBox, DataSet};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

/// A handle to a node inside the [`PipelineGraph`] that assigned it.
///
/// Keep IDs returned by registration. Their numeric values have no meaning
/// across independent graphs, and removing a node invalidates its handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u64);

/// Errors emitted during pipeline registration or execution.
#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("Pipeline node {0:?} does not exist")]
    MissingNode(NodeId),

    #[error("Node {node:?} expects {expected} input(s), got {actual}")]
    InputCountMismatch {
        node: NodeId,
        expected: usize,
        actual: usize,
    },

    #[error("Cycle detected in pipeline graph at {0:?}")]
    CycleDetected(NodeId),

    #[error("Pipeline evaluation cancelled")]
    Cancelled,

    #[error("Filter execution failed: {0}")]
    ExecutionFailed(String),
}

/// Lightweight metadata propagated during the `RequestInformation` pass.
#[derive(Debug, Clone, Default)]
pub struct PipelineInfo {
    /// Available simulation times in the source's native time units.
    pub time_steps: Vec<f64>,
    /// Reference time associated with this metadata.
    pub current_time: f64,
    /// Optional world-space bounds known before executing the source.
    pub bounds: Option<BoundingBox>,
}

/// A producer algorithm with zero inputs, such as a file reader or generator.
///
/// Implement [`Self::request_information`] for inexpensive metadata and
/// [`Self::execute`] for the actual data. A static source can ignore time;
/// a temporal source defines how it maps requested time values to frames.
pub trait Source: Send + Sync {
    /// Human-readable algorithm name.
    fn name(&self) -> &str;

    /// Lightweight metadata request (does not need to allocate heavy buffers).
    fn request_information(&self) -> PipelineInfo {
        PipelineInfo::default()
    }

    /// Executes the source for the requested time step.
    fn execute(&self, time: f64) -> Result<DataSet, PipelineError>;

    /// Zero-copy `Arc<DataSet>` execution path (override for in-memory sources to avoid cloning).
    fn execute_arc(&self, time: f64) -> Result<Arc<DataSet>, PipelineError> {
        self.execute(time).map(Arc::new)
    }
}

/// A transformation algorithm taking one dataset and producing a new output.
///
/// Implement [`Self::apply`] for a single already evaluated input. The caller
/// retains ownership of its input, which can feed several independent filters.
/// Override [`Self::apply_cancellable`] for cancellation within a long-running
/// operation, or [`Self::apply_arc`] when shared input identity enables reusable
/// acceleration structures.
pub trait Filter: Send + Sync {
    /// Human-readable algorithm name.
    fn name(&self) -> &str;

    /// Executes the filter on the given input dataset.
    fn apply(&self, input: &DataSet) -> Result<DataSet, PipelineError>;

    /// Executes with a cancellation token. Long-running filters may poll it during work.
    fn apply_cancellable(
        &self,
        input: &DataSet,
        cancel: &AtomicBool,
    ) -> Result<DataSet, PipelineError> {
        check_cancelled(Some(cancel))?;
        let output = self.apply(input)?;
        check_cancelled(Some(cancel))?;
        Ok(output)
    }

    /// Executes with an `Arc<DataSet>` input so filters can reuse input-keyed acceleration
    /// structures across parameter updates.
    fn apply_arc(
        &self,
        input: &Arc<DataSet>,
        cancel: Option<&AtomicBool>,
    ) -> Result<DataSet, PipelineError> {
        match cancel {
            Some(cancel) => self.apply_cancellable(input.as_ref(), cancel),
            None => self.apply(input.as_ref()),
        }
    }

    /// Whether this filter consumes the upstream source's advertised time series.
    fn uses_time_series(&self) -> bool {
        false
    }

    /// Consumes evaluated frames in time order. The graph supplies one frame for static inputs.
    fn apply_time_series(
        &self,
        _frames: &mut dyn Iterator<Item = Result<Arc<DataSet>, PipelineError>>,
    ) -> Result<DataSet, PipelineError> {
        Err(PipelineError::ExecutionFailed(format!(
            "Filter '{}' does not process time series",
            self.name()
        )))
    }
}

/// A transformation algorithm taking multiple input datasets (e.g., `ResampleWithDataset`,
/// `AppendDatasets`, `StreamTracerWithCustomSource`).
pub trait MultiInputFilter: Send + Sync {
    /// Human-readable algorithm name.
    fn name(&self) -> &str;

    /// Executes the filter on the slice of ordered input datasets.
    fn apply_multi(&self, inputs: &[&DataSet]) -> Result<DataSet, PipelineError>;
}

pub type BoxedSource = Box<dyn Source>;
pub type BoxedFilter = Box<dyn Filter>;
pub type BoxedMultiFilter = Box<dyn MultiInputFilter>;

#[derive(Clone)]
enum NodeKind {
    Source(Arc<dyn Source>),
    Filter {
        filter: Arc<dyn Filter>,
        input: NodeId,
    },
    MultiFilter {
        filter: Arc<dyn MultiInputFilter>,
        inputs: Vec<NodeId>,
    },
}

struct PipelineNodeEntry {
    label: String,
    kind: NodeKind,
    dirty: bool,
    cached_output: Option<Arc<DataSet>>,
    cached_time: Option<f64>,
}

/// A demand-driven directed acyclic graph of sources and filters.
///
/// Registration defines connections. [`Self::update`] executes a target node and
/// only the dependencies that need work. Each node caches its latest output
/// and time. Replacing an algorithm marks the node and its downstream dependents
/// dirty. Hold on to the returned `Arc<DataSet>` if you need an older result.
///
/// Input IDs must refer to existing nodes in this graph. For algorithms with
/// several inputs, registration order in the input list becomes argument order
/// in [`MultiInputFilter::apply_multi`].
///
/// ```
/// use paraviz_core::{DataSet, ImageData, PipelineError, PipelineGraph, Source};
///
/// struct Grid;
/// impl Source for Grid {
///     fn name(&self) -> &str {
///         "grid"
///     }
///
///     fn execute(&self, _time: f64) -> Result<DataSet, PipelineError> {
///         Ok(DataSet::ImageData(ImageData::new([2, 2, 2], [0.0; 3], [1.0; 3])))
///     }
/// }
///
/// let mut graph = PipelineGraph::new();
/// let id = graph.add_source("grid", Box::new(Grid));
/// let output = graph.update(id, 0.0)?;
/// assert_eq!(output.num_points(), 8);
/// let cached = graph.update(id, 0.0)?;
/// assert!(std::sync::Arc::ptr_eq(&output, &cached));
/// # Ok::<(), PipelineError>(())
/// ```
#[derive(Default)]
pub struct PipelineGraph {
    next_id: u64,
    nodes: HashMap<NodeId, PipelineNodeEntry>,
    dependents: HashMap<NodeId, Vec<NodeId>>,
}

impl PipelineGraph {
    /// Creates an empty pipeline graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a source node and returns its [`NodeId`].
    pub fn add_source(&mut self, label: impl Into<String>, source: BoxedSource) -> NodeId {
        self.next_id += 1;
        let id = NodeId(self.next_id);
        self.nodes.insert(
            id,
            PipelineNodeEntry {
                label: label.into(),
                kind: NodeKind::Source(source.into()),
                dirty: true,
                cached_output: None,
                cached_time: None,
            },
        );
        id
    }

    /// Registers a filter node connected to `input`.
    pub fn add_filter(
        &mut self,
        label: impl Into<String>,
        input: NodeId,
        filter: BoxedFilter,
    ) -> Result<NodeId, PipelineError> {
        if !self.nodes.contains_key(&input) {
            return Err(PipelineError::MissingNode(input));
        }
        self.next_id += 1;
        let id = NodeId(self.next_id);
        self.nodes.insert(
            id,
            PipelineNodeEntry {
                label: label.into(),
                kind: NodeKind::Filter { filter: filter.into(), input },
                dirty: true,
                cached_output: None,
                cached_time: None,
            },
        );
        self.dependents.entry(input).or_default().push(id);
        Ok(id)
    }

    /// Registers a multi-input filter node connected to `inputs`.
    pub fn add_multi_filter(
        &mut self,
        label: impl Into<String>,
        inputs: Vec<NodeId>,
        filter: BoxedMultiFilter,
    ) -> Result<NodeId, PipelineError> {
        if inputs.is_empty() {
            return Err(PipelineError::InputCountMismatch {
                node: NodeId(0),
                expected: 1,
                actual: 0,
            });
        }
        for &inp in &inputs {
            if !self.nodes.contains_key(&inp) {
                return Err(PipelineError::MissingNode(inp));
            }
        }
        self.next_id += 1;
        let id = NodeId(self.next_id);
        for &inp in &inputs {
            self.dependents.entry(inp).or_default().push(id);
        }
        self.nodes.insert(
            id,
            PipelineNodeEntry {
                label: label.into(),
                kind: NodeKind::MultiFilter { filter: filter.into(), inputs },
                dirty: true,
                cached_output: None,
                cached_time: None,
            },
        );
        Ok(id)
    }

    /// Replaces a multi-input filter implementation and invalidates downstream caches.
    pub fn update_multi_filter(
        &mut self,
        id: NodeId,
        filter: BoxedMultiFilter,
        new_inputs: Option<Vec<NodeId>>,
    ) -> Result<(), PipelineError> {
        let old_inputs = {
            let entry = self
                .nodes
                .get(&id)
                .ok_or(PipelineError::MissingNode(id))?;
            match &entry.kind {
                NodeKind::MultiFilter { inputs, .. } => inputs.clone(),
                _ => {
                    return Err(PipelineError::ExecutionFailed(
                        "Cannot update non-multi-input node with a multi-input filter".into(),
                    ))
                }
            }
        };
        let inputs = if let Some(ni) = new_inputs {
            if ni.is_empty() {
                return Err(PipelineError::InputCountMismatch {
                    node: id,
                    expected: 1,
                    actual: 0,
                });
            }
            let downstream: HashSet<_> = self.downstream(id).into_iter().collect();
            for &inp in &ni {
                if downstream.contains(&inp) {
                    return Err(PipelineError::CycleDetected(id));
                }
                if !self.nodes.contains_key(&inp) {
                    return Err(PipelineError::MissingNode(inp));
                }
            }
            for &old in &old_inputs {
                if let Some(deps) = self.dependents.get_mut(&old) {
                    deps.retain(|&c| c != id);
                }
            }
            for &inp in &ni {
                self.dependents.entry(inp).or_default().push(id);
            }
            ni
        } else {
            old_inputs
        };
        let entry = self
            .nodes
            .get_mut(&id)
            .ok_or(PipelineError::MissingNode(id))?;
        entry.kind = NodeKind::MultiFilter { filter: filter.into(), inputs };
        self.mark_dirty(id);
        Ok(())
    }

    /// Replaces a source implementation and invalidates downstream caches.
    pub fn update_source(&mut self, id: NodeId, source: BoxedSource) -> Result<(), PipelineError> {
        let inputs = self.inputs(id);
        let entry = self
            .nodes
            .get_mut(&id)
            .ok_or(PipelineError::MissingNode(id))?;
        entry.kind = NodeKind::Source(source.into());
        for input in inputs {
            if let Some(dependents) = self.dependents.get_mut(&input) {
                dependents.retain(|&dependent| dependent != id);
            }
        }
        self.mark_dirty(id);
        Ok(())
    }

    /// Replaces a filter implementation and invalidates downstream caches.
    pub fn update_filter(&mut self, id: NodeId, filter: BoxedFilter) -> Result<(), PipelineError> {
        let entry = self
            .nodes
            .get_mut(&id)
            .ok_or(PipelineError::MissingNode(id))?;
        let input = match &entry.kind {
            NodeKind::Filter { input, .. } => *input,
            NodeKind::Source(_) | NodeKind::MultiFilter { .. } => {
                return Err(PipelineError::ExecutionFailed(
                    "Cannot update source or multi-input node with a single-input filter".into(),
                ))
            }
        };
        entry.kind = NodeKind::Filter { filter: filter.into(), input };
        self.mark_dirty(id);
        Ok(())
    }

    fn downstream(&self, root: NodeId) -> Vec<NodeId> {
        let mut nodes = vec![root];
        let mut visited = HashSet::from([root]);
        let mut index = 0;
        while let Some(node) = nodes.get(index) {
            if let Some(children) = self.dependents.get(node) {
                nodes.extend(children.iter().copied().filter(|id| visited.insert(*id)));
            }
            index += 1;
        }
        nodes
    }

    /// Marks `id` and all transitive downstream dependents as dirty.
    pub fn mark_dirty(&mut self, id: NodeId) {
        for node in self.downstream(id) {
            if let Some(entry) = self.nodes.get_mut(&node) {
                entry.dirty = true;
                entry.cached_output = None;
            }
        }
    }

    /// Removes a node (and recursively detaches/removes any dependents).
    pub fn remove_node(&mut self, id: NodeId) -> Vec<NodeId> {
        let to_remove = self.downstream(id);
        for rem in &to_remove {
            self.nodes.remove(rem);
            self.dependents.remove(rem);
        }
        for children in self.dependents.values_mut() {
            children.retain(|c| !to_remove.contains(c));
        }
        to_remove
    }

    /// Demand-driven execution: evaluates only dirty upstream nodes at `time` and returns cached output.
    pub fn update(&mut self, id: NodeId, time: f64) -> Result<Arc<DataSet>, PipelineError> {
        self.update_recursive(id, time, &mut HashSet::new(), None)
    }

    /// Evaluates a node with cancellation checked between stages and inside supporting filters.
    pub fn update_cancellable(
        &mut self,
        id: NodeId,
        time: f64,
        cancel: &AtomicBool,
    ) -> Result<Arc<DataSet>, PipelineError> {
        self.update_recursive(id, time, &mut HashSet::new(), Some(cancel))
    }

    fn update_recursive(
        &mut self,
        id: NodeId,
        time: f64,
        visiting: &mut HashSet<NodeId>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Arc<DataSet>, PipelineError> {
        check_cancelled(cancel)?;
        let entry = self.nodes.get(&id).ok_or(PipelineError::MissingNode(id))?;
        if !entry.dirty
            && entry.cached_time.is_none_or(|cached| cached == time)
            && let Some(output) = &entry.cached_output
        {
            return Ok(Arc::clone(output));
        }
        if !visiting.insert(id) {
            return Err(PipelineError::CycleDetected(id));
        }

        let mut cached_time = Some(time);
        let arc = match entry.kind.clone() {
            NodeKind::Source(source) => source.execute_arc(time)?,
            NodeKind::Filter { filter, input } if filter.uses_time_series() => {
                let mut times = self.source_times(input)?;
                let result = if times.is_empty() {
                    let mut frames =
                        std::iter::once(self.update_recursive(input, time, visiting, cancel));
                    filter.apply_time_series(&mut frames)?
                } else {
                    cached_time = None;
                    // Evaluate this series independently of the visible frame.
                    let mut fork = self.fork_upstream(input)?;
                    let mut frames = times.drain(..).map(|at| match cancel {
                        Some(cancel) => fork.update_cancellable(input, at, cancel),
                        None => fork.update(input, at),
                    });
                    filter.apply_time_series(&mut frames)?
                };
                Arc::new(result)
            }
            NodeKind::Filter { filter, input } => {
                let input = self.update_recursive(input, time, visiting, cancel)?;
                Arc::new(filter.apply_arc(&input, cancel)?)
            }
            NodeKind::MultiFilter { filter, inputs } => {
                let upstreams = inputs
                    .into_iter()
                    .map(|input| self.update_recursive(input, time, visiting, cancel))
                    .collect::<Result<Vec<_>, _>>()?;
                let refs: Vec<_> = upstreams.iter().map(Arc::as_ref).collect();
                Arc::new(filter.apply_multi(&refs)?)
            }
        };
        check_cancelled(cancel)?;
        let entry = self.nodes.get_mut(&id).unwrap();
        entry.cached_output = Some(Arc::clone(&arc));
        entry.dirty = false;
        entry.cached_time = cached_time;
        visiting.remove(&id);
        Ok(arc)
    }

    fn source_times(&self, root: NodeId) -> Result<Vec<f64>, PipelineError> {
        let mut times = Vec::new();
        for id in self.upstream_nodes(root)? {
            if let NodeKind::Source(source) = &self.nodes[&id].kind {
                times.extend(
                    source
                        .request_information()
                        .time_steps
                        .into_iter()
                        .filter(|time| time.is_finite()),
                );
            }
        }
        times.sort_by(f64::total_cmp);
        times.dedup();
        Ok(times)
    }

    /// Seeds a pre-evaluated output (for example from a background worker) into `id`'s cache
    /// and clears its `dirty` flag so subsequent updates reuse it without re-executing.
    pub fn seed_cached_output(
        &mut self,
        id: NodeId,
        dataset: Arc<DataSet>,
        time: f64,
    ) -> Result<(), PipelineError> {
        if !self.nodes.contains_key(&id) {
            return Err(PipelineError::MissingNode(id));
        }
        self.mark_dirty(id);
        let entry = self
            .nodes
            .get_mut(&id)
            .ok_or(PipelineError::MissingNode(id))?;
        entry.cached_output = Some(dataset);
        entry.dirty = false;
        entry.cached_time = Some(time);
        Ok(())
    }

    /// Returns the human-readable label for a node.
    pub fn label(&self, id: NodeId) -> Option<&str> {
        self.nodes.get(&id).map(|e| e.label.as_str())
    }

    /// Returns all registered node IDs sorted deterministically.
    pub fn node_ids(&self) -> Vec<NodeId> {
        let mut ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        ids.sort();
        ids
    }

    /// Returns the node and its transitive input nodes exactly once.
    pub fn upstream_nodes(&self, root: NodeId) -> Result<Vec<NodeId>, PipelineError> {
        if !self.nodes.contains_key(&root) {
            return Err(PipelineError::MissingNode(root));
        }
        let mut nodes = vec![root];
        let mut visited = HashSet::from([root]);
        let mut index = 0;
        while let Some(&node) = nodes.get(index) {
            nodes.extend(self.inputs(node).into_iter().filter(|id| visited.insert(*id)));
            index += 1;
        }
        Ok(nodes)
    }

    /// Shares the current upstream algorithms with a new graph that has its own output cache.
    /// Subsequent edits to either graph replace its algorithms independently.
    pub fn fork_upstream(&self, root: NodeId) -> Result<Self, PipelineError> {
        let mut fork = Self { next_id: self.next_id, ..Self::default() };
        for id in self.upstream_nodes(root)? {
            let entry = &self.nodes[&id];
            fork.nodes.insert(
                id,
                PipelineNodeEntry {
                    label: entry.label.clone(),
                    kind: entry.kind.clone(),
                    dirty: true,
                    cached_output: None,
                    cached_time: None,
                },
            );
            for input in self.inputs(id) {
                fork.dependents.entry(input).or_default().push(id);
            }
        }
        Ok(fork)
    }

    /// Returns the primary parent node ID if `id` is a filter node.
    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        match &self.nodes.get(&id)?.kind {
            NodeKind::Source(_) => None,
            NodeKind::Filter { input, .. } => Some(*input),
            NodeKind::MultiFilter { inputs, .. } => inputs.first().copied(),
        }
    }

    /// Returns all input node IDs for `id` (empty for sources, 1 for single-input filters, N for multi-input).
    pub fn inputs(&self, id: NodeId) -> Vec<NodeId> {
        match self.nodes.get(&id).map(|e| &e.kind) {
            Some(NodeKind::Filter { input, .. }) => vec![*input],
            Some(NodeKind::MultiFilter { inputs, .. }) => inputs.clone(),
            _ => Vec::new(),
        }
    }

    /// Returns the last cached output for `id` without triggering evaluation.
    pub fn cached_output(&self, id: NodeId) -> Option<Arc<DataSet>> {
        self.nodes.get(&id).and_then(|e| e.cached_output.clone())
    }
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), PipelineError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err(PipelineError::Cancelled)
    } else {
        Ok(())
    }
}
