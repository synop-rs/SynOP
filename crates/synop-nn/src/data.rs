//! Zero-Dependency Multi-Threaded Prefetching DataLoader (`torch.utils.data`):
//! - `Dataset`, `TensorDataset`
//! - `Sampler`, `SequentialSampler`, `RandomSampler`, `WeightedRandomSampler`
//! - `DataLoader`, `DataLoaderCursor` (deterministic mid-epoch resume), bounded worker prefetch queue.

use std::sync::mpsc::{Receiver, sync_channel};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crate::layers::SplitMix64;

/// A single collated mini-batch (`features[B, *]`, `targets[B, *]`).
#[derive(Clone, Debug)]
pub struct Batch {
    pub batch_idx: usize,
    pub batch_size: usize,
    pub features: Vec<f32>,
    pub targets: Vec<f32>,
}

/// Thread-safe map-style dataset (`torch.utils.data.Dataset`).
pub trait Dataset: Send + Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get(&self, index: usize) -> (Vec<f32>, Vec<f32>);
}

/// In-memory dense tensor dataset (`features[N, feat_dim]`, `targets[N, tgt_dim]`).
pub struct TensorDataset {
    features: Vec<f32>,
    targets: Vec<f32>,
    feat_dim: usize,
    tgt_dim: usize,
    n_samples: usize,
}

impl TensorDataset {
    pub fn new(features: Vec<f32>, targets: Vec<f32>, feat_dim: usize, tgt_dim: usize) -> Self {
        let n_samples = features.len() / feat_dim;
        assert_eq!(targets.len(), n_samples * tgt_dim);
        Self {
            features,
            targets,
            feat_dim,
            tgt_dim,
            n_samples,
        }
    }
}

impl Dataset for TensorDataset {
    fn len(&self) -> usize {
        self.n_samples
    }

    fn get(&self, index: usize) -> (Vec<f32>, Vec<f32>) {
        let f0 = index * self.feat_dim;
        let t0 = index * self.tgt_dim;
        (
            self.features[f0..f0 + self.feat_dim].to_vec(),
            self.targets[t0..t0 + self.tgt_dim].to_vec(),
        )
    }
}

/// Epoch-deterministic index sampler (`torch.utils.data.Sampler`).
pub trait Sampler: Send + Sync {
    fn indices(&self, dataset_len: usize, epoch: usize) -> Vec<usize>;
}

pub struct SequentialSampler;
impl Sampler for SequentialSampler {
    fn indices(&self, dataset_len: usize, _epoch: usize) -> Vec<usize> {
        (0..dataset_len).collect()
    }
}

/// Fisher-Yates deterministic epoch-shuffled sampler.
pub struct RandomSampler {
    pub seed: u64,
}
impl Sampler for RandomSampler {
    fn indices(&self, dataset_len: usize, epoch: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..dataset_len).collect();
        let mut rng = SplitMix64::new(self.seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for i in (1..idx.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            idx.swap(i, j);
        }
        idx
    }
}

/// Weighted sampling with replacement (`torch.utils.data.WeightedRandomSampler`).
pub struct WeightedRandomSampler {
    pub weights: Vec<f64>,
    pub num_samples: usize,
    pub seed: u64,
}
impl Sampler for WeightedRandomSampler {
    fn indices(&self, _dataset_len: usize, epoch: usize) -> Vec<usize> {
        let mut cdf = Vec::with_capacity(self.weights.len());
        let mut acc = 0.0f64;
        for &w in &self.weights {
            acc += w.max(0.0);
            cdf.push(acc);
        }
        let mut rng = SplitMix64::new(self.seed ^ (epoch as u64).wrapping_mul(0xBF58_476D));
        let mut out = Vec::with_capacity(self.num_samples);
        for _ in 0..self.num_samples {
            let u = (rng.next_f32_open() as f64) * acc;
            let pos = cdf.partition_point(|&v| v < u).min(self.weights.len() - 1);
            out.push(pos);
        }
        out
    }
}

/// Resumable checkpoint cursor for deterministic mid-epoch recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataLoaderCursor {
    pub epoch: usize,
    pub next_batch_idx: usize,
}

/// Multi-threaded prefetching `DataLoader` with deterministic ordering and resumable cursors.
pub struct DataLoader {
    dataset: Arc<dyn Dataset>,
    sampler: Arc<dyn Sampler>,
    batch_size: usize,
    drop_last: bool,
    prefetch_factor: usize,
}

impl DataLoader {
    pub fn new(
        dataset: Arc<dyn Dataset>,
        sampler: Arc<dyn Sampler>,
        batch_size: usize,
        drop_last: bool,
        prefetch_factor: usize,
    ) -> Self {
        Self {
            dataset,
            sampler,
            batch_size: batch_size.max(1),
            drop_last,
            prefetch_factor: prefetch_factor.max(1),
        }
    }

    /// Starts a background prefetching worker thread for `epoch` starting at `start_batch_idx`.
    pub fn iter_from(&self, cursor: DataLoaderCursor) -> BatchPrefetchIter {
        let all_indices = self.sampler.indices(self.dataset.len(), cursor.epoch);
        let mut chunks: Vec<(usize, Vec<usize>)> = Vec::new();
        for (b_idx, chunk) in all_indices.chunks(self.batch_size).enumerate() {
            if self.drop_last && chunk.len() < self.batch_size {
                break;
            }
            if b_idx >= cursor.next_batch_idx {
                chunks.push((b_idx, chunk.to_vec()));
            }
        }
        let (tx, rx) = sync_channel::<Batch>(self.prefetch_factor);
        let ds = Arc::clone(&self.dataset);
        let handle = thread::spawn(move || {
            for (batch_idx, idxs) in chunks {
                let mut features = Vec::new();
                let mut targets = Vec::new();
                let bs = idxs.len();
                for id in idxs {
                    let (f, t) = ds.get(id);
                    features.extend_from_slice(&f);
                    targets.extend_from_slice(&t);
                }
                if tx
                    .send(Batch {
                        batch_idx,
                        batch_size: bs,
                        features,
                        targets,
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
        BatchPrefetchIter {
            rx,
            handle: Some(handle),
            epoch: cursor.epoch,
            last_yielded_batch: cursor.next_batch_idx,
        }
    }

    pub fn iter_epoch(&self, epoch: usize) -> BatchPrefetchIter {
        self.iter_from(DataLoaderCursor {
            epoch,
            next_batch_idx: 0,
        })
    }
}

pub struct BatchPrefetchIter {
    rx: Receiver<Batch>,
    handle: Option<JoinHandle<()>>,
    epoch: usize,
    last_yielded_batch: usize,
}

impl BatchPrefetchIter {
    pub fn cursor(&self) -> DataLoaderCursor {
        DataLoaderCursor {
            epoch: self.epoch,
            next_batch_idx: self.last_yielded_batch,
        }
    }
}

impl Iterator for BatchPrefetchIter {
    type Item = Batch;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.rx.recv().ok()?;
        self.last_yielded_batch = item.batch_idx + 1;
        Some(item)
    }
}

impl Drop for BatchPrefetchIter {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
