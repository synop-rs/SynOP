//! Distributed `TensorController` (`DistributedTensorController`) for FSDP2 / DTensor sharded
//! parameters across multiple GPUs/ranks.
//!
//! Audits and enforces mathematical invariants (`SpaceSpec`, `NaN`/`Inf` finiteness, global L2 and
//! Linf norms) across parameters partitioned over `world_size` ranks:
//! - Global L2 / Linf norms and `Manifold::Sphere` audit/projection execute with **$O(1)$ scalar
//!   collectives** (`AllReduce(Sum)` / `AllReduce(Max)`), avoiding full-parameter `AllGather`.
//! - General coupled constraints (`Manifold::Birkhoff`, `Manifold::Simplex`, `SpaceSpec::Projected`)
//!   assemble the global parameter via `CollectiveBackend::all_gather`, validate/project via
//!   `SpaceSpec`, and write each rank's updated shard slice back in place.

use std::sync::Arc;

use synop_math::{Manifold, ParamId, RiemannianSpace, SpaceSpec};
use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, MutKey, TensorMutAssign,
};
use synop_dtype::ScalarDType;

use crate::backend::{CollectiveBackend, ReduceOp};

/// Metadata describing a single sharded parameter managed by [`DistributedTensorController`].
#[derive(Clone)]
pub struct ShardedParamSpec {
    pub name: String,
    pub param_id: ParamId,
    pub space: SpaceSpec,
    /// Optional general [`RiemannianSpace`] (e.g. `PoincareBall`, `StiefelManifold`) overriding `space`.
    pub custom_riemannian: Option<Arc<dyn RiemannianSpace + Send + Sync>>,
}

impl core::fmt::Debug for ShardedParamSpec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ShardedParamSpec")
            .field("name", &self.name)
            .field("param_id", &self.param_id)
            .field("space", &self.space)
            .field(
                "custom_riemannian",
                &self.custom_riemannian.as_ref().map(|r| r.space_name()),
            )
            .finish()
    }
}

impl ShardedParamSpec {
    pub fn new(name: impl Into<String>, param_id: ParamId, space: SpaceSpec) -> Self {
        Self {
            name: name.into(),
            param_id,
            space,
            custom_riemannian: None,
        }
    }

    /// Declares a sharded parameter governed by any L3 [`RiemannianSpace`]
    /// (e.g. `PoincareBall`, `StiefelManifold`, or custom user manifolds).
    pub fn with_riemannian<S>(name: impl Into<String>, param_id: ParamId, space: S) -> Self
    where
        S: RiemannianSpace + Send + Sync + 'static,
    {
        Self {
            name: name.into(),
            param_id,
            space: SpaceSpec::Free,
            custom_riemannian: Some(Arc::new(space)),
        }
    }
}

/// Global health & geometry audit result for one sharded parameter across all ranks.
#[derive(Clone, Debug)]
pub struct DistributedParamAudit {
    pub name: String,
    pub param_id: ParamId,
    pub finite: bool,
    pub in_space: bool,
    pub global_l2_norm: f64,
    pub global_linf_norm: f64,
    pub used_scalar_fast_path: bool,
}

/// Aggregated audit report across all sharded parameters on a distributed mesh.
#[derive(Clone, Debug)]
pub struct DistributedAuditReport {
    pub healthy: bool,
    pub drift_params: Vec<String>,
    pub non_finite_params: Vec<String>,
    pub per_param: Vec<DistributedParamAudit>,
}

/// Multi-GPU / multi-rank control tower auditing and enforcing `SpaceSpec` & numeric health on
/// sharded parameters.
pub struct DistributedTensorController {
    ctxs: Vec<Arc<ComputeContext>>,
    backend: Arc<dyn CollectiveBackend>,
    specs: Vec<ShardedParamSpec>,
}

impl DistributedTensorController {
    pub fn new(
        ctxs: Vec<Arc<ComputeContext>>,
        backend: Arc<dyn CollectiveBackend>,
        specs: Vec<ShardedParamSpec>,
    ) -> ComputeResult<Self> {
        if ctxs.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "DistributedTensorController::new: ctxs must be non-empty",
            ));
        }
        Ok(Self {
            ctxs,
            backend,
            specs,
        })
    }

    pub fn world_size(&self) -> usize {
        self.ctxs.len()
    }

    pub fn specs(&self) -> &[ShardedParamSpec] {
        &self.specs
    }

    /// Audits every sharded parameter across all ranks.
    ///
    /// `shards_per_param[p][rank]` holds rank `rank`'s local shard of parameter `p`.
    pub fn audit_sharded(
        &self,
        shards_per_param: &[Vec<DenseTensor>],
        tol: f64,
    ) -> ComputeResult<DistributedAuditReport> {
        self.validate_layout(shards_per_param)?;

        let mut drift_params = Vec::new();
        let mut non_finite_params = Vec::new();
        let mut per_param = Vec::with_capacity(self.specs.len());

        for (p_idx, spec) in self.specs.iter().enumerate() {
            let shards = &shards_per_param[p_idx];
            let (finite, global_l2, global_linf) = self.global_norms_and_finiteness(shards)?;

            if !finite {
                non_finite_params.push(spec.name.clone());
                per_param.push(DistributedParamAudit {
                    name: spec.name.clone(),
                    param_id: spec.param_id,
                    finite: false,
                    in_space: false,
                    global_l2_norm: f64::NAN,
                    global_linf_norm: f64::NAN,
                    used_scalar_fast_path: true,
                });
                continue;
            }

            let (in_space, fast_path) = if let Some(rspace) = spec.custom_riemannian.as_ref() {
                let full = self.gather_global_f64(shards)?;
                (rspace.contains_point(&full, tol)?, false)
            } else {
                match &spec.space {
                    SpaceSpec::Free | SpaceSpec::Intrinsic(Manifold::Euclidean) => (true, true),
                    SpaceSpec::Intrinsic(Manifold::Sphere) => {
                        ((global_l2 - 1.0).abs() <= tol, true)
                    }
                    _ => {
                        let full = self.gather_global_f64(shards)?;
                        (spec.space.contains(&full, tol)?, false)
                    }
                }
            };

            if !in_space {
                drift_params.push(spec.name.clone());
            }

            per_param.push(DistributedParamAudit {
                name: spec.name.clone(),
                param_id: spec.param_id,
                finite: true,
                in_space,
                global_l2_norm: global_l2,
                global_linf_norm: global_linf,
                used_scalar_fast_path: fast_path,
            });
        }

        let healthy = drift_params.is_empty() && non_finite_params.is_empty();
        Ok(DistributedAuditReport {
            healthy,
            drift_params,
            non_finite_params,
            per_param,
        })
    }

    /// Re-projects any drifted sharded parameter back onto its declared global `SpaceSpec`.
    ///
    /// Returns the names of parameters that were repaired. Rejects non-finite parameters.
    pub fn enforce_sharded_spaces(
        &self,
        shards_per_param: &mut [Vec<DenseTensor>],
        tol: f64,
    ) -> ComputeResult<Vec<String>> {
        self.validate_layout(shards_per_param)?;

        let mut repaired = Vec::new();
        let world = self.ctxs.len();

        for (p_idx, spec) in self.specs.iter().enumerate() {
            if spec.custom_riemannian.is_none()
                && matches!(
                    spec.space,
                    SpaceSpec::Free | SpaceSpec::Intrinsic(Manifold::Euclidean)
                )
            {
                continue;
            }

            let shards = &mut shards_per_param[p_idx];
            let (finite, global_l2, _) = self.global_norms_and_finiteness(shards)?;
            if !finite {
                return Err(ComputeError::InvalidArgument(
                    "DistributedTensorController::enforce_sharded_spaces: non-finite shard cannot be projected",
                ));
            }

            if let Some(rspace) = spec.custom_riemannian.as_ref() {
                let full = self.gather_global_f64(shards)?;
                if !rspace.contains_point(&full, tol)? {
                    let projected = rspace.project_point(&full)?;
                    let shard_len = projected.len() / world;
                    if shard_len * world != projected.len() {
                        return Err(ComputeError::InvalidArgument(
                            "DistributedTensorController::enforce_sharded_spaces: uneven shard partition",
                        ));
                    }
                    for r in 0..world {
                        let slice_f32: Vec<f32> = projected[r * shard_len..(r + 1) * shard_len]
                            .iter()
                            .map(|&v| v as f32)
                            .collect();
                        let dims: Vec<i64> = (0..shards[r].rank())
                            .map(|i| shards[r].dims()[i] as i64)
                            .collect();
                        shards[r] = DenseTensor::from_f32_slice(&self.ctxs[r], &dims, &slice_f32)?;
                    }
                    repaired.push(spec.name.clone());
                }
                continue;
            }

            match &spec.space {
                // O(1) scalar collective fast path for unit sphere: scale each shard in-place by 1/global_l2.
                SpaceSpec::Intrinsic(Manifold::Sphere) => {
                    if (global_l2 - 1.0).abs() > tol {
                        if global_l2 < 1e-15 {
                            return Err(ComputeError::InvalidArgument(
                                "DistributedTensorController::enforce_sharded_spaces: zero-norm sphere parameter",
                            ));
                        }
                        let inv_norm = 1.0 / global_l2;
                        MutKey::enter_region(|key| -> ComputeResult<()> {
                            for r in 0..world {
                                let dt = shards[r].dtype();
                                let taken = core::mem::replace(
                                    &mut shards[r],
                                    DenseTensor::zeros(&self.ctxs[r], &[1], dt)?,
                                );
                                let (updated, ()) = taken
                                    .into_access()
                                    .in_mut_scope(key, |m| {
                                        m.mul_scalar_assign(&self.ctxs[r], inv_norm)
                                    })
                                    .map_err(|_| {
                                        ComputeError::InvalidArgument(
                                            "DistributedTensorController: immutable sphere shard",
                                        )
                                    })?;
                                shards[r] = updated.into_inner();
                            }
                            Ok(())
                        })?;
                        repaired.push(spec.name.clone());
                    }
                }
                _ => {
                    let full = self.gather_global_f64(shards)?;
                    if !spec.space.contains(&full, tol)? {
                        let projected = match &spec.space {
                            SpaceSpec::Free => full.clone(),
                            SpaceSpec::Projected(domain) => domain.project(&full)?,
                            SpaceSpec::Intrinsic(manifold) => manifold.project(&full)?,
                        };
                        let shard_len = projected.len() / world;
                        if shard_len * world != projected.len() {
                            return Err(ComputeError::InvalidArgument(
                                "DistributedTensorController::enforce_sharded_spaces: uneven shard partition",
                            ));
                        }
                        for r in 0..world {
                            let slice_f32: Vec<f32> = projected[r * shard_len..(r + 1) * shard_len]
                                .iter()
                                .map(|&v| v as f32)
                                .collect();
                            let dims: Vec<i64> = (0..shards[r].rank())
                                .map(|i| shards[r].dims()[i] as i64)
                                .collect();
                            shards[r] = DenseTensor::from_f32_slice(&self.ctxs[r], &dims, &slice_f32)?;
                        }
                        repaired.push(spec.name.clone());
                    }
                }
            }
        }

        Ok(repaired)
    }

    fn validate_layout(&self, shards_per_param: &[Vec<DenseTensor>]) -> ComputeResult<()> {
        if shards_per_param.len() != self.specs.len() {
            return Err(ComputeError::InvalidArgument(
                "DistributedTensorController: shards_per_param length must match specs length",
            ));
        }
        let world = self.ctxs.len();
        for shards in shards_per_param {
            if shards.len() != world {
                return Err(ComputeError::InvalidArgument(
                    "DistributedTensorController: each parameter must have exactly world_size shards",
                ));
            }
        }
        Ok(())
    }

    /// Computes global `(finite, l2_norm, linf_norm)` using only 1-element scalar collectives.
    fn global_norms_and_finiteness(&self, shards: &[DenseTensor]) -> ComputeResult<(bool, f64, f64)> {
        let world = self.ctxs.len();
        let mut sq_scalars = Vec::with_capacity(world);
        let mut max_scalars = Vec::with_capacity(world);
        let mut non_finite_flags = Vec::with_capacity(world);

        for r in 0..world {
            let vals = shards[r].to_f32_vec(&self.ctxs[r])?;
            let mut local_sq = 0.0_f64;
            let mut local_max = 0.0_f64;
            let mut local_bad = 0.0_f32;
            for &v in &vals {
                if !v.is_finite() {
                    local_bad = 1.0;
                } else {
                    let vf = v as f64;
                    local_sq += vf * vf;
                    let av = vf.abs();
                    if av > local_max {
                        local_max = av;
                    }
                }
            }
            sq_scalars.push(DenseTensor::from_f32_slice(&self.ctxs[r], &[1], &[local_sq as f32])?);
            max_scalars.push(DenseTensor::from_f32_slice(&self.ctxs[r], &[1], &[local_max as f32])?);
            non_finite_flags.push(DenseTensor::from_f32_slice(&self.ctxs[r], &[1], &[local_bad])?);
        }

        self.backend.all_reduce(&self.ctxs, &mut non_finite_flags, ReduceOp::Max)?;
        let any_bad = non_finite_flags[0].to_f32_vec(&self.ctxs[0])?[0] > 0.0;
        if any_bad {
            return Ok((false, f64::NAN, f64::NAN));
        }

        self.backend.all_reduce(&self.ctxs, &mut sq_scalars, ReduceOp::Sum)?;
        self.backend.all_reduce(&self.ctxs, &mut max_scalars, ReduceOp::Max)?;

        let total_sq = sq_scalars[0].to_f32_vec(&self.ctxs[0])?[0] as f64;
        let global_linf = max_scalars[0].to_f32_vec(&self.ctxs[0])?[0] as f64;
        Ok((true, total_sq.sqrt(), global_linf))
    }

    fn gather_global_f64(&self, shards: &[DenseTensor]) -> ComputeResult<Vec<f64>> {
        let world = self.ctxs.len();
        let shard_numel = shards[0].numel();
        let full_numel = shard_numel * world;
        let mut flat_shards = Vec::with_capacity(world);
        let mut full_bufs = Vec::with_capacity(world);
        for r in 0..world {
            if shards[r].numel() != shard_numel {
                return Err(ComputeError::InvalidArgument(
                    "DistributedTensorController::gather_global_f64: uneven shard sizes",
                ));
            }
            flat_shards.push(shards[r].reshape(&[shard_numel as i64])?);
            full_bufs.push(DenseTensor::allocate(
                &self.ctxs[r],
                &[full_numel as i64],
                ScalarDType::F32,
            )?);
        }
        self.backend.all_gather(&self.ctxs, &flat_shards, &mut full_bufs)?;
        let host = full_bufs[0].to_f32_vec(&self.ctxs[0])?;
        Ok(host.into_iter().map(|v| v as f64).collect())
    }
}
