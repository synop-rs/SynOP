//! Multi-worker CPU-parallel `Dataset` & `ParallelDataLoader` (`synop-io::data`, zero external crates).
//!
//! Features:
//! - Deterministic `Philox` epoch shuffling and distributed rank sharding (`DistributedShard`)
//! - Dedicated CPU worker threads with bounded prefetch queue (`prefetch_factor`) and backpressure
//! - Strict batch-order preservation (`0, 1, 2, ...`) so `num_workers=0` and `num_workers=N`
//!   produce bit-identical batch sequences
//! - Clean cooperative cancellation & thread join on iterator drop (zero leaked threads)

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use synop_compute::PhiloxSampler;
use synop_dtype::{PhiloxKey, RngDomain};

/// Thread-safe random-access dataset interface.
pub trait Dataset: Send + Sync {
    type Item: Send + 'static;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, index: usize) -> Self::Item;
}

/// Simple in-memory vector-backed [`Dataset`].
pub struct VecDataset<T: Clone + Send + Sync + 'static> {
    items: Vec<T>,
}

impl<T: Clone + Send + Sync + 'static> VecDataset<T> {
    pub fn new(items: Vec<T>) -> Self {
        Self { items }
    }
}

impl<T: Clone + Send + Sync + 'static> Dataset for VecDataset<T> {
    type Item = T;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Self::Item {
        self.items[index].clone()
    }
}

/// Lazy parallel-mapped dataset applying `f(index, item)` inside worker threads.
pub struct MapDataset<D, F, Out>
where
    D: Dataset,
    F: Fn(usize, D::Item) -> Out + Send + Sync,
    Out: Send + 'static,
{
    inner: D,
    transform: F,
}

impl<D, F, Out> MapDataset<D, F, Out>
where
    D: Dataset,
    F: Fn(usize, D::Item) -> Out + Send + Sync,
    Out: Send + 'static,
{
    pub fn new(inner: D, transform: F) -> Self {
        Self { inner, transform }
    }
}

impl<D, F, Out> Dataset for MapDataset<D, F, Out>
where
    D: Dataset,
    F: Fn(usize, D::Item) -> Out + Send + Sync,
    Out: Send + 'static,
{
    type Item = Out;

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn get(&self, index: usize) -> Self::Item {
        let raw = self.inner.get(index);
        (self.transform)(index, raw)
    }
}

/// Index sampling strategy for [`ParallelDataLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    /// Deterministic `0..len` order.
    Sequential,
    /// Deterministic Fisher-Yates shuffle seeded by `Philox(seed, epoch)`.
    PhiloxShuffle { seed: u64, epoch: u64 },
    /// Distributed multi-rank shard (optionally Philox-shuffled) with zero overlap between ranks.
    DistributedShard {
        world_size: usize,
        rank: usize,
        seed: u64,
        epoch: u64,
        shuffle: bool,
        drop_last: bool,
    },
}

/// Generates sample indices according to [`SamplerKind`].
pub fn build_sample_indices(dataset_len: usize, sampler: SamplerKind) -> Vec<usize> {
    if dataset_len == 0 {
        return Vec::new();
    }
    let mut indices: Vec<usize> = (0..dataset_len).collect();
    match sampler {
        SamplerKind::Sequential => indices,
        SamplerKind::PhiloxShuffle { seed, epoch } => {
            philox_shuffle_indices(&mut indices, seed, epoch);
            indices
        }
        SamplerKind::DistributedShard {
            world_size,
            rank,
            seed,
            epoch,
            shuffle,
            drop_last,
        } => {
            let ws = world_size.max(1);
            let r = rank % ws;
            if shuffle {
                philox_shuffle_indices(&mut indices, seed, epoch);
            }
            let total = if drop_last {
                (dataset_len / ws) * ws
            } else {
                dataset_len.div_ceil(ws) * ws
            };
            if total == 0 {
                return Vec::new();
            }
            // Pad wrap-around if !drop_last so every rank receives identical sample count
            while indices.len() < total {
                let pad_idx = indices[indices.len() % dataset_len];
                indices.push(pad_idx);
            }
            indices.truncate(total);
            indices.into_iter().skip(r).step_by(ws).collect()
        }
    }
}

fn philox_shuffle_indices(indices: &mut [usize], seed: u64, epoch: u64) {
    let mixed = seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(mixed, RngDomain::DROPOUT));
    let n = indices.len();
    for i in (1..n).rev() {
        let j = rng.next_bounded_u64((i + 1) as u64) as usize;
        indices.swap(i, j);
    }
}

/// Configuration for [`ParallelDataLoader`].
#[derive(Debug, Clone, Copy)]
pub struct DataLoaderConfig {
    pub batch_size: usize,
    pub num_workers: usize,
    pub prefetch_factor: usize,
    pub drop_last: bool,
    pub sampler: SamplerKind,
}

impl Default for DataLoaderConfig {
    fn default() -> Self {
        Self {
            batch_size: 32,
            num_workers: 4,
            prefetch_factor: 2,
            drop_last: false,
            sampler: SamplerKind::Sequential,
        }
    }
}

/// Multi-worker CPU-parallel DataLoader with bounded prefetch queue and strict batch ordering.
pub struct ParallelDataLoader<D, C, B>
where
    D: Dataset + 'static,
    C: Fn(Vec<D::Item>) -> B + Send + Sync + 'static,
    B: Send + 'static,
{
    dataset: Arc<D>,
    collate: Arc<C>,
    config: DataLoaderConfig,
}

impl<D, C, B> ParallelDataLoader<D, C, B>
where
    D: Dataset + 'static,
    C: Fn(Vec<D::Item>) -> B + Send + Sync + 'static,
    B: Send + 'static,
{
    pub fn new(dataset: Arc<D>, collate: C, config: DataLoaderConfig) -> Self {
        Self {
            dataset,
            collate: Arc::new(collate),
            config,
        }
    }

    pub fn config(&self) -> DataLoaderConfig {
        self.config
    }

    /// Computes planned batches of sample indices for the current epoch.
    pub fn plan_batches(&self) -> Vec<Vec<usize>> {
        let bs = self.config.batch_size.max(1);
        let indices = build_sample_indices(self.dataset.len(), self.config.sampler);
        let mut batches = Vec::with_capacity(indices.len().div_ceil(bs));
        for chunk in indices.chunks(bs) {
            if self.config.drop_last && chunk.len() < bs {
                break;
            }
            batches.push(chunk.to_vec());
        }
        batches
    }

    pub fn num_batches(&self) -> usize {
        self.plan_batches().len()
    }

    /// Starts an ordered prefetching epoch iterator.
    pub fn iter(&self) -> ParallelDataLoaderIter<B> {
        let batches = Arc::new(self.plan_batches());
        let total_batches = batches.len();

        if total_batches == 0 {
            return ParallelDataLoaderIter {
                mode: IterMode::Done,
                next_expected: 0,
                total_batches: 0,
                reorder: BTreeMap::new(),
            };
        }

        if self.config.num_workers == 0 {
            let mut eager = Vec::with_capacity(total_batches);
            for batch_indices in batches.iter() {
                let mut items = Vec::with_capacity(batch_indices.len());
                for &idx in batch_indices {
                    items.push(self.dataset.get(idx));
                }
                eager.push((self.collate)(items));
            }
            return ParallelDataLoaderIter {
                mode: IterMode::SingleThread {
                    batches: eager.into_iter(),
                },
                next_expected: 0,
                total_batches,
                reorder: BTreeMap::new(),
            };
        }

        let workers = self.config.num_workers.min(total_batches);
        let cap = (workers * self.config.prefetch_factor.max(1)).max(1);
        let (tx, rx) = mpsc::sync_channel::<(usize, B)>(cap);
        let next_task = Arc::new(AtomicUsize::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::with_capacity(workers);

        for _ in 0..workers {
            let ds = Arc::clone(&self.dataset);
            let col = Arc::clone(&self.collate);
            let plan = Arc::clone(&batches);
            let task_ctr = Arc::clone(&next_task);
            let stop = Arc::clone(&cancel);
            let sender = tx.clone();
            let handle = thread::spawn(move || loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let batch_id = task_ctr.fetch_add(1, Ordering::Relaxed);
                if batch_id >= plan.len() {
                    break;
                }
                let idx_list = &plan[batch_id];
                let mut items = Vec::with_capacity(idx_list.len());
                for &sample_idx in idx_list {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    items.push(ds.get(sample_idx));
                }
                let batch = col(items);
                if sender.send((batch_id, batch)).is_err() {
                    break;
                }
            });
            handles.push(handle);
        }
        drop(tx);

        ParallelDataLoaderIter {
            mode: IterMode::MultiWorker {
                rx: Some(rx),
                cancel,
                handles,
            },
            next_expected: 0,
            total_batches,
            reorder: BTreeMap::new(),
        }
    }
}

enum IterMode<B> {
    Done,
    SingleThread {
        batches: std::vec::IntoIter<B>,
    },
    MultiWorker {
        rx: Option<Receiver<(usize, B)>>,
        cancel: Arc<AtomicBool>,
        handles: Vec<JoinHandle<()>>,
    },
}

/// Ordered iterator over batches produced by [`ParallelDataLoader`].
pub struct ParallelDataLoaderIter<B> {
    mode: IterMode<B>,
    next_expected: usize,
    total_batches: usize,
    reorder: BTreeMap<usize, B>,
}

impl<B> Iterator for ParallelDataLoaderIter<B> {
    type Item = B;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_expected >= self.total_batches {
            return None;
        }
        match &mut self.mode {
            IterMode::Done => None,
            IterMode::SingleThread { batches } => {
                self.next_expected += 1;
                batches.next()
            }
            IterMode::MultiWorker { rx, .. } => {
                if let Some(ready) = self.reorder.remove(&self.next_expected) {
                    self.next_expected += 1;
                    return Some(ready);
                }
                let receiver = rx.as_ref()?;
                while let Ok((bid, batch)) = receiver.recv() {
                    if bid == self.next_expected {
                        self.next_expected += 1;
                        return Some(batch);
                    }
                    self.reorder.insert(bid, batch);
                }
                if let Some(ready) = self.reorder.remove(&self.next_expected) {
                    self.next_expected += 1;
                    return Some(ready);
                }
                None
            }
        }
    }
}

impl<B> Drop for ParallelDataLoaderIter<B> {
    fn drop(&mut self) {
        if let IterMode::MultiWorker { rx, cancel, handles } = &mut self.mode {
            cancel.store(true, Ordering::Relaxed);
            // Drop receiver first so any worker blocked on `sync_channel::send` wakes immediately.
            let _ = rx.take();
            for h in handles.drain(..) {
                let _ = h.join();
            }
        }
    }
}
