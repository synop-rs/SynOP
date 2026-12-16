//! Thin checkpoint SPI allowing external storage services (S3, GCS, NFS, safetensors,
//! custom registries) to persist and restore trainer / policy state.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};

/// Metadata describing a persisted training snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointMeta {
    pub step: usize,
    pub tag: String,
    pub weight_generation: u64,
    pub metrics: MetricMap,
}

/// Flat, framework-neutral parameter snapshot suitable for external serialization.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointSnapshot {
    pub meta: CheckpointMeta,
    /// Named parameter tensors stored in little-endian f32 values.
    pub params: BTreeMap<String, Vec<f32>>,
    /// Arbitrary extra state (optimizer moments, replay metadata, adapter tags).
    pub extras: BTreeMap<String, Vec<u8>>,
}

/// Open SPI for checkpoint persistence.
pub trait CheckpointPort: Send + Sync {
    fn save(&self, snapshot: &CheckpointSnapshot) -> FrameworkResult<String>;
    fn load(&self, tag: &str) -> FrameworkResult<CheckpointSnapshot>;
    fn list_tags(&self) -> FrameworkResult<Vec<String>>;
}

/// Default in-memory checkpoint store (zero I/O overhead for unit tests & ephemeral runs).
#[derive(Debug, Default)]
pub struct InMemoryCheckpointStore {
    inner: Mutex<BTreeMap<String, CheckpointSnapshot>>,
}

impl InMemoryCheckpointStore {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

impl CheckpointPort for InMemoryCheckpointStore {
    fn save(&self, snapshot: &CheckpointSnapshot) -> FrameworkResult<String> {
        let tag = snapshot.meta.tag.clone();
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tag.clone(), snapshot.clone());
        Ok(tag)
    }

    fn load(&self, tag: &str) -> FrameworkResult<CheckpointSnapshot> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(tag)
            .cloned()
            .ok_or_else(|| FrameworkError::CheckpointError(format!("checkpoint '{tag}' not found")))
    }

    fn list_tags(&self) -> FrameworkResult<Vec<String>> {
        Ok(self.inner.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect())
    }
}
