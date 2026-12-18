//! Zero-Dependency Multi-Threaded Prefetching DataLoader (`torch.utils.data`):
//! - `Dataset`, `TensorDataset`
//! - `Sampler`, `SequentialSampler`, `RandomSampler`, `WeightedRandomSampler`
//! - `DataLoader`, `DataLoaderCursor` (deterministic mid-epoch resume), bounded worker prefetch queue.

use std::sync::mpsc::{Receiver, sync_channel};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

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

/// Unbiased Fisher-Yates deterministic epoch-shuffled sampler powered by L0 `PhiloxRng`
/// (Lemire multiply-high rejection — zero modulo bias and cryptographic epoch domain separation).
pub struct RandomSampler {
    pub seed: u64,
}
impl Sampler for RandomSampler {
    fn indices(&self, dataset_len: usize, epoch: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..dataset_len).collect();
        let mut rng = synop_dtype::PhiloxRng::from_seed(self.seed, synop_dtype::RngDomain::DATA_SHUFFLE)
            .fork(epoch as u64);
        rng.shuffle(&mut idx);
        idx
    }
}

/// Weighted sampling with replacement (`torch.utils.data.WeightedRandomSampler`) using 53-bit
/// `f64` L0 `PhiloxRng` CDF inversion (plus [`Self::sample_without_replacement`] via exact
/// Efraimidis-Spirakis / Gumbel-Top-k).
pub struct WeightedRandomSampler {
    pub weights: Vec<f64>,
    pub num_samples: usize,
    pub seed: u64,
}
impl WeightedRandomSampler {
    /// Weighted sampling WITHOUT replacement using exact Efraimidis-Spirakis / Gumbel-Top-k keys
    /// (`ln(w_i) + Gumbel_i`). Returns up to `self.num_samples` distinct positive-weight indices.
    pub fn sample_without_replacement(&self, epoch: usize) -> Vec<usize> {
        let mut sampler = synop_compute::PhiloxSampler::from_seed(
            self.seed,
            synop_dtype::RngDomain::DATA_SHUFFLE,
        )
        .fork(0x574F_5200 ^ (epoch as u64));
        sampler.weighted_sample_without_replacement(&self.weights, self.num_samples)
    }
}
impl Sampler for WeightedRandomSampler {
    fn indices(&self, _dataset_len: usize, epoch: usize) -> Vec<usize> {
        if self.weights.is_empty() || self.num_samples == 0 {
            return Vec::new();
        }
        let mut cdf = Vec::with_capacity(self.weights.len());
        let mut acc = 0.0f64;
        let mut last_positive: Option<usize> = None;
        for (i, &w) in self.weights.iter().enumerate() {
            let pw = if w.is_finite() && w > 0.0 {
                last_positive = Some(i);
                w
            } else {
                0.0
            };
            acc += pw;
            cdf.push(acc);
        }
        let Some(fallback) = last_positive else {
            return Vec::new();
        };
        let mut rng = synop_dtype::PhiloxRng::from_seed(
            self.seed,
            synop_dtype::RngDomain::DATA_SHUFFLE,
        )
        .fork(0x5745_4947_4854_0000 ^ (epoch as u64));
        let mut out = Vec::with_capacity(self.num_samples);
        for _ in 0..self.num_samples {
            let u = rng.next_unit_f64() * acc;
            let pos = cdf.partition_point(|&v| v <= u);
            out.push(if pos < self.weights.len() { pos } else { fallback });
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
            rx: Some(rx),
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
    rx: Option<Receiver<Batch>>,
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
        let item = self.rx.as_ref()?.recv().ok()?;
        self.last_yielded_batch = item.batch_idx + 1;
        Some(item)
    }
}

impl Drop for BatchPrefetchIter {
    fn drop(&mut self) {
        // Close receiver BEFORE joining producer so a blocked bounded `sync_channel::send`
        // wakes immediately with `SendError` instead of deadlocking on early drop.
        drop(self.rx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod prefetch_drop_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn early_drop_of_prefetch_iter_does_not_deadlock() {
        let features: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let targets: Vec<f32> = (0..64).map(|i| (i % 4) as f32).collect();
        let ds = Arc::new(TensorDataset::new(features, targets, 2, 1));
        let sampler = Arc::new(SequentialSampler);
        let loader = DataLoader::new(ds, sampler, 2, false, 1);
        let mut iter = loader.iter_epoch(0);
        let first = iter.next().expect("first batch");
        assert_eq!(first.batch_idx, 0);
        // Drop with 31 remaining batches and prefetch_factor=1 (would deadlock if rx weren't dropped first).
        drop(iter);
    }
}
