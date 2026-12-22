# 03 — 코어 스택: HAL, 연산, 자동미분, NN 및 도메인

:::tldr
- **목표** | `synop-dtype`부터 하드웨어 PAL, 연산 커널, 분산 샤딩, SSA JIT, 자동미분, 도메인 크레이트까지 SynOP의 순수 Rust 수치 코어 구조를 파악합니다.
- **순서** | 비순환 DAG: 기반(`synop-dtype`, `synop-opschema`) → Layer 0(`synop-hal`) → Layer 1/1.5(`synop-compute`, `synop-dist`, `synop-graph`) → Layer 2(`synop-tensor`, `synop-io`) → Layer 3(`synop-autograd`, `synop-nn`, `vision`/`audio`/`3d`).
- **보장** | 외부 런타임 크레이트 0개, 하드웨어 경계 상위 `#![forbid(unsafe_code)]`, 순환 재빌드 0건입니다.
:::

> **먼저 알아둘 용어**: **비순환 DAG**는 하위 크레이트가 상위 크레이트를 거꾸로 참조하지 않는 한 방향 의존 구조입니다. **VJP(Vector-Jacobian Product)**는 역방향 자동미분의 핵심 행렬곱이며, **SSA(Static Single Assignment)**는 모든 중간 변수에 값을 한 번만 대입해 최적화(죽은 코드 제거·커널 융합)를 쉽게 만드는 정적 그래프 표현입니다. *(쉬운 개념 입문서: [`DenseTensor`와 `CachingAllocator`](../concepts/dense-tensor-and-caching-allocator.html) · [시퀀스 믹싱과 어텐션](../concepts/sequence-mixing-and-attention.html) · [Eager Tape vs 정적 SSA IrGraph](../concepts/eager-tape-vs-static-ssa-graph.html) · [양자화 코덱·TurboQuant·Philox](../concepts/quantization-and-philox-determinism.html))*

---

## 1. 코어 실행 스택

SynOP은 베어메탈 `#![no_std]` 스칼라 타입에서 멀티모달 신경망 레이어까지 엄격한 비순환 크레이트 DAG를 강제합니다. 하드웨어 `unsafe`는 `synop-hal`과 저수준 커널 브리지 내부에 격리되므로 `synop-nn`의 레이어를 수정해도 하위 계층을 다시 컴파일하지 않습니다.

```mermaid
flowchart TD
    subgraph FND["기반 및 하드웨어 PAL"]
        DTYPE["synop-dtype<br/>33 DType &amp; 26 양자화"]
        SCHEMA["synop-opschema<br/>핵심 연산 63개 SSOT"]
        HAL["synop-hal<br/>13행 PAL &amp; 6 백엔드"]
        DTYPE --> HAL
        SCHEMA --> HAL
    end

    subgraph COMP_AUTO["연산, 분산 및 자동미분"]
        COMP["synop-compute<br/>할당기, FlashAttn, 스캔"]
        DIST["synop-dist &amp; synop-graph<br/>DTensor/FSDP2 &amp; SSA JIT"]
        TIO["synop-tensor &amp; synop-io<br/>선형대수/희소 &amp; Mmap IO"]
        AUTO["synop-autograd<br/>미분 4모드 &amp; 옵티마이저 12종"]
        COMP --> TIO
        COMP --> AUTO
        DIST --> AUTO
        TIO --> AUTO
    end

    subgraph NN_DOM["NN 및 도메인"]
        NN["synop-nn<br/>LLM, MoE, SNN &amp; GNN"]
        VIS["synop-vision<br/>ViT, Swin, RoIAlign"]
        AUD["synop-audio<br/>STFT, Conformer, RVQ"]
        D3["synop-3d<br/>3DGS, HashGrid NeRF"]
        NN --> VIS
        NN --> AUD
        NN --> D3
    end

    HAL --> COMP
    HAL --> DIST
    AUTO --> NN
```

:::cards
@card [DTYPE] 논리 타입과 물리 저장 분리
`synop-dtype`은 논리 원소(33개 `ScalarDType`)와 8바이트 `StorageFormat` 패킹(`Dense`, `BlockQuantized`, `PackedSubByte`, `BitPacked1`, `CustomFloat`, `CustomQuant`)을 분리합니다. 결정론적 `PhiloxRng`/`Philox4x32`와 `NaN` 차단 뉴타입(`FiniteF32`..`LogProbF32`)을 내장합니다.

@card [SSOT] 핵심 연산 63개 및 6개 언어 코드 생성
`synop-opschema`는 14개 16진수 대역 도메인에 걸쳐 63개 연산자를 64B 정렬 `.rodata` `CORE_OP_TABLE`과 7 KiB $O(1)$ `CORE_OP_SLOTS`에 고정하며, `OpFlags(u64)`, `FiveAxisNumericPolicy`, ARM64 안전 `SymDim`을 제공합니다. `synop-xtask codegen`이 Rust, Python, TS, C99/C++20, C#, Java/Kotlin을 동기화합니다.

@card [PAL] 13행 OS 방화벽 및 OpenMP 배제
`synop-hal::pal` 외부에는 `#[cfg(target_os)]`가 전혀 없습니다. 동적 드라이버 로드(`DynamicLib`), W^X JIT 페이지(`WxCodeBuffer`), `ForkGuard`, 락프리 `CpuWorkStealingPool`(`libgomp`/`libiomp5` 미사용), `DenormalGuard`, 24B `HalEventToken`으로 모든 OS와 가속기를 격리합니다.

@card [KERNELS] FlashAttn 1–4, 양자화 및 스캔
`ComputeContext`는 `ExecutionStream`과 2의 거듭제곱 `CachingAllocator`(`PooledBuffer`), 자동 디스패치 FlashAttention 1–4(`wgmma`/`tcgen05`), 흡수형 MLA 페이징 어텐션, 26종 양자화 행렬곱, 선형 시간 결합/SSM 스캔을 결합합니다.
:::

---

## 2. 순전파-역전파 학습 스텝 흐름

모든 학습 스텝은 `DenseTensor`, 풀 기반 커널, 역방향 `Tape`, `VerifiedGrads`를 거쳐 단일 `NaN`이나 `Inf` 그래디언트도 옵티마이저 모멘트를 오염시키지 못하게 차단합니다.

```mermaid
sequenceDiagram
    autonumber
    participant User as 사용자 코드
    participant Tensor as DenseTensor
    participant Alloc as 할당기 / 커널
    participant Tape as AutogradTape
    participant VGrads as VerifiedGrads
    participant Opt as 옵티마이저

    User->>Tensor: 입력 및 리프 텐서 생성
    User->>Tape: tape.leaf(x) &amp; forward_train()
    Tape->>Alloc: 융합 커널 실행 (PooledBuffer)
    Alloc-->>Tape: 출력 텐서 + VJP 컨텍스트
    User->>Tape: mse_loss() &amp; backward_from_loss()
    Tape-->>VGrads: GradStore -> try_from_slice()
    Note over VGrads: 가중치 갱신 전 모든 NaN / Inf 차단
    VGrads->>Opt: step_verified(params_mut, verified)
    Opt-->>User: 갱신된 파라미터
```

:::steps
#### 1. 텐서 할당 및 리프 등록
디바이스 독립적 2의 거듭제곱 `CachingAllocator`(RAII `PooledBuffer`)에서 `DenseTensor` 버퍼를 할당하고 `tape.leaf(...)`로 입력과 파라미터를 새 `Tape`에 등록합니다.

#### 2. 순전파 커널 실행 및 VJP 그래프 기록
`layer.forward_train(...)`을 호출해 융합 `synop-compute` 커널(`flash_attn_dispatch`, `rmsnorm`, `rope`, `swiglu`, `ssm_scan`)을 실행하면서 경량 역전파 클로저를 `Tape`에 기록합니다.

#### 3. 손실 계산 및 미분
스칼라 목적 함수(`tape.mse_loss`)를 평가하고 `tape.backward_from_loss(loss_id)`를 호출해 `GradStore`를 채웁니다. `clip_grad_norm_`으로 노름을 클리핑하거나 `GradScaler`와 `GradAccumulator`로 혼합 정밀도 손실을 스케일링합니다.

#### 4. `VerifiedGrads` 검증 및 옵티마이저 스텝
원시 그래디언트를 `VerifiedGrads::try_from_slice(&raw_grads)`로 감싸고 `opt.step_verified(...)`를 호출합니다(12종 옵티마이저 및 `CosineWarmupScheduler`, `OneCycleLR` 등 9종 LR 스케줄러 지원).
:::

:::tabs group=lang
@tab [rs] Rust (synop_autograd + synop_nn)
```rust
use synop_autograd::{AdamW, AdamWConfig, Optimizer, Tape, VerifiedGrads};
use synop_compute::{ComputeContext, DenseTensor};
use synop_nn::Linear;

fn train_step(ctx: &ComputeContext, layer: &mut Linear, opt: &mut AdamW, x: &DenseTensor, y: &DenseTensor) {
    let mut tape = Tape::new();
    let tx = tape.leaf(x.clone(), false);
    let (pred, param_leaves) = layer.forward_train(ctx, &mut tape, &tx).unwrap();
    let (_loss, loss_id) = tape.mse_loss(ctx, &pred, y).unwrap();
    let grads = tape.backward_from_loss(ctx, loss_id).unwrap();
    let raw_grads: Vec<_> = param_leaves.iter().map(|id| grads.get(*id).unwrap().clone()).collect();
    // VerifiedGrads guarantees zero NaN/Inf gradients ever reach parameter memory
    let verified = VerifiedGrads::try_from_slice(&raw_grads).expect("non-finite gradient!");
    opt.step_verified(ctx, layer.params_mut(), verified).unwrap();
}
```

@tab [py] Python (synop.autograd + synop.nn)
```python
import synop
from synop import autograd, nn

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])
layer = nn.Linear(3, 2, bias=True, seed=123)
w, b = layer.weight, layer.bias

opt = autograd.AdamW([w, b], lr=0.05, weight_decay=0.01)
sched = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

for step in range(10):
    opt.set_lr(sched.lr_at(step))
    layer.set_weight(w); layer.set_bias(b)
    tape = autograd.Tape()
    tx = tape.leaf(x, requires_grad=False)
    ty, leaves = layer.forward_train(tape, tx)
    loss, loss_id = tape.mse_loss(ty, target)
    grads = tape.backward_from_loss(loss_id)
    _, clipped = autograd.clip_grad_norm([grads.get(leaves[0]), grads.get(leaves[1])], max_norm=1.0)
    w, b = opt.step([w, b], clipped)
```

@tab [ts] TypeScript (@synop-rs/synop)
```ts
import { Linear, Tensor } from "@synop-rs/synop";

using x = Tensor.fromFloat32Array([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3]);
using layer = Linear.create(3, 2, { bias: true, seed: 123 });
using y = layer.forward(x);
console.log("shape:", y.shape, "values:", Array.from(y.toFloat32Array()));
```

@tab [cpp] C++20 (synop/nn.hpp)
```cpp
#include <cstdio>
#include "synop/synop.hpp"

int main() {
    const int64_t dims[2] = {2, 3};
    const float data[6] = {1.0f, 2.0f, -1.0f, 0.5f, 0.25f, -0.5f};

    auto x = synop::Tensor::from_f32_finite(data, dims);
    auto layer = synop::nn::Linear::create(3, 2, true, 123);
    if (!x || !layer) return 1;

    auto y = layer.value().forward(x.value());
    if (!y) return 1;
    std::printf("linear forward OK\n");
    return 0;
}
```

@tab [cs] C# / Unity (SynOP.Nn)
```csharp
using System;
using SynOP.Core;
using SynOP.Nn;

ReadOnlySpan<long> dims = stackalloc long[] { 2, 3 };
ReadOnlySpan<float> data = stackalloc float[] { 1.0f, 2.0f, -1.0f, 0.5f, 0.25f, -0.5f };

using var x = Tensor.FromF32Finite(data, dims).Unwrap();
using var layer = Linear.Create(3, 2, bias: true, seed: 123UL).Unwrap();
using var y = layer.Forward(x).Unwrap();
Console.WriteLine("Linear forward OK");
```

@tab [java] Java 23 (rs.synop.nn)
```java
import rs.synop.core.Tensor;
import rs.synop.nn.CoreLayers.Linear;

try (Tensor x = Tensor.fromF32Finite(
         new float[]{1.0f, 2.0f, -1.0f, 0.5f, 0.25f, -0.5f},
         new long[]{2L, 3L}).unwrap();
     Linear layer = Linear.create(3L, 2L, true, 123L).unwrap();
     Tensor y = layer.forward(x).unwrap()) {
    System.out.println("Linear forward OK: dims=" + y.dims().length);
}
```
:::

---

## 3. 즉시 실행 vs 컴파일 그래프 및 정밀도 트레이드오프

동적 제어 흐름과 디버깅에는 즉시 실행(Eager) 테이프를 사용하고, 핫 트레이스의 커널 융합·해저드 없는 정적 메모리 계획·제로 웜업 AOT 번들링에는 `synop-graph`로 낮춰 실행합니다.

:::compare
@col a 즉시 실행 테이프 (`synop-autograd`)
- **실행 방식**: `ComputeContext`를 통한 직접 `Tier 0` 디스패치로 동적 분기, 불규칙 배치, H-Net 라우팅을 가드 미스 없이 처리합니다.
- **4가지 미분 모드**: 역방향 `Tape`/`TrackedTensor`, 순방향 `DualTensor`/`jvp`/`HvpLinearOperator`/`kth_directional_derivative`, 음함수 `ImplicitIftSolver`(DEQ/QP용 $O(1)$ 메모리), `NeuralOdeAdjoint`/`pinn_pde_derivatives`.
- **메모리 제어**: 이항 Revolve 활성화 체크포인팅과 결합해 긴 순차 스캔을 $O(\log T)$ 메모리로 처리합니다.

@col b 정적 SSA 그래프 (`synop-graph`)
- **4단계 파이프라인**: `GraphTracer` → 아레나 SSA `IrGraph` → `dce_pass` 및 에폭 범위 `cse_pass` → `fusion_pass`/`general_fusion_pass`(`FusedAddRmsNorm`, `FusedBiasAct`, `FusedRegionIr`) → `MemoryPlanner`(`StorageLoc::Slot(i)` 및 WAW/WAR 중첩 부재를 증명하는 `PointsToAliasDb::verify_hazard_free()`).
- **계층형 JIT (`TieredJitEngine`)**: Tier 1 트레이스 재생(`GuardKey7Layer` / `SymbolicGuardCache`), Tier 2 NVRTC + `CudaGraphService`(`GraphExecutor`) 또는 x86_64 AVX2 W^X JIT(`emit_x86_64_avx2_kernel`).
- **제로 웜업 AOT**: Tier 3(`JitTier::Tier3AotFrozen`)가 사전 컴파일된 산출물이 담긴 체크섬 `SYNPAOT3` 바이너리 번들을 내보내고 로드합니다.
:::

### FP8 및 블록 양자화 정밀도 선택

| FP8 포맷 | 비트(E/M) 및 범위 | 기본 역할 | 하드웨어 / 코덱 참고 |
| :--- | :--- | :--- | :--- |
| **`F8E4M3FN`** | 4E / 3M, 최대 `448.0`, Inf 없음 | 순전파 활성화 및 가중치 | NVIDIA Hopper/Blackwell 기본값; 추가 가수 비트로 퍼플렉시티 보존. |
| **`F8E5M2`** | 5E / 2M, 최대 `57344.0`, IEEE Inf/NaN | 역전파 그래디언트 (`dY`, `dX`) | 넓은 동적 범위로 학습 중 그래디언트 언더플로 방지. |
| **`F8E8M0FNU`** | 8E / 0M, 순수 스케일 $2^{e-127}$ | 공유 블록 지수 (`MXFP4`/`6`/`8`) | OCP Microscaling 하드웨어에서 시프트 전용 지수 덧셈 수행. |
| **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`** | 음수 0 제거 변형 | AMD CDNA3 (MI300), Graphcore/Gaudi | `Fp8Codec`이 9종 FP8 전체에 대해 분기 없는 8레인 SWAR NaN 검사를 제공. |

블록 양자화 버퍼 크기는 `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)`(`QuantBlockSpec` 및 `BlockAlignmentGuard` 기반)로 런타임 비용 없이 오버플로와 정렬을 검증합니다.

$$
\text{Total Bytes} = \frac{N_{\text{params}}}{\text{block\_elements}} \times \left(\text{data\_block\_bytes} + \text{per\_block\_scale\_bytes}\right)
$$

---

## 4. 도메인 모듈 (`synop-nn`, `vision`, `audio`, `3d`)

탭을 전환해 시퀀스/LLM/SNN/GNN, 컴퓨터 비전, 오디오 DSP, 3D 뉴럴 렌더링의 Layer 3 신경망 구성 요소를 확인합니다.

:::tabs group=domain
@tab [nn] 핵심 NN, LLM, SNN 및 GNN
- **어텐션 및 시퀀스**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention`(MHA/GQA/MQA), `UniversalAttention`(MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock`(`AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock`, `KvCache`.
- **MoE 및 다양체 고속도로**: `MoeLayer`, `UniversalMoeBlock`(`SharedExpertBranch`, `SwiGluExpertBank`, DeepSeek 스타일 `AuxLossFreeBiasState`, `LatentBottleneckProjector`), `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection`, `ManifoldHyperConnection`($O(1)$ `RaonHelmertRadialProjector` 또는 `SinkhornKnoppProjector`).
- **메모리 및 투기적 디코딩**: `EngramMemoryBlock`(멀티헤드 N-gram LUT), `HNetBlock`(`DynamicChunkRouter`), `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead` / `MtpModuleChain`.
- **스파이킹 신경망 (`synop-nn::snn`)**: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`/`AelifSpikingBlock`(융합 `aelif_step`/`aelif_step_bwd`), `IzhikevichNeuron`, 무곱셈 `BitPackedSpikeLinear`(`BitPackedWord` + `ActiveBitIter` + `bitpacked_spike_matmul`), `SpikformerBlock`, $O(1)$ 메모리 `EpropLinear`, 로컬 `StdpSynapse`.
- **GNN 및 과학 계산 (`synop-nn::gnn`, `specialized`, `scientific`)**: `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GlobalGraphPool`, `GraphTransformerGpsBlock`(CSR `GraphBatch` 기반); E(3)/SE(3) `EquivariantTpLayer`(`spherical_harmonics_l012` + `e3_cg_tp`); 복소 `C64` `Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`.

```python
import synop
from synop import nn

# Step a Parametric LIF neuron with fast-sigmoid surrogate gradients & soft reset
plif = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
current_in = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
v_mem = synop.Tensor.zeros([1, 4])
spikes, v_next, _ = plif.step(current_in, v_mem)
assert spikes.tolist() == [1.0, 0.0, 1.0, 0.0]
```

@tab [vision] 비전 (synop-vision)
외부 이미지 처리 런타임 의존성 없이 `torchvision`과 `timm`에 대응하는 순수 Rust 크레이트입니다.

| 분류 | 프리미티브 및 블록 |
| :--- | :--- |
| **증강 파이프라인** | `VisionTransforms`, `VisionPipeline` (크롭, 플립, 컬러 지터, 정규화, Mixup, CutMix) |
| **탐지 및 공간 연산** | `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, Swin `window_partition_2d` / `window_reverse_2d` |
| **백본 및 넥 블록** | `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork`, `DeformConv2d` (`DCNv2–v4`) |

@tab [audio] 오디오 DSP (synop-audio)
신호 처리 프론트엔드와 신경망 음성·코덱 레이어를 결합한 순수 Rust `torchaudio` 대응 크레이트입니다.

| 분류 | 프리미티브 및 블록 |
| :--- | :--- |
| **스펙트럼 및 파형 DSP** | `stft` / `istft`, Slaney & HTK `LogMelFrontend`, `MfccFrontend` (+ $\Delta$/$\Delta\Delta$), `GriffinLimVocoder`, Kaiser `SincResampler`, `MuLawCodec`, `SpecAugmentTransform` |
| **정렬 및 음성 모델** | `rnnt_loss_fwd_bwd` (`log_semiring_dp_scan` 기반), `ConformerBlock`, `RnntTransducerModel` |
| **뉴럴 오디오 코덱** | `ResidualVectorQuantizer` (RVQ), `FsqQuantizer` (FSQ) |

@tab [3d] 3D / 3DGS / NeRF (synop-3d)
미분 가능한 뉴럴 렌더링, 포인트 클라우드 처리, 희소 LiDAR 합성곱을 제공하며 모든 공간 좌표는 `GATE-07`에 따라 `F32`로 엄격히 고정됩니다.

| 도메인 | 핵심 구조체 및 커널 |
| :--- | :--- |
| **3D Gaussian Splatting** | `GaussianSplat3dScene`, 미분 가능 EWA 스플랫 투영 + 타일 래스터라이저 (순전파/역전파) |
| **Instant-NGP NeRF** | `InstantNgpNerfModel`, 다중 해상도 `HashGrid`, `nerf_volume_render_fwd` / `nerf_volume_render_bwd` |
| **포인트 클라우드** | `synop-tensor::sparse_spatial`(`ball_query`, `farthest_point_sampling`, `knn_search`, `radius_search`) 기반 `PointNet2SetAbstraction` |
| **희소 3D 복셀** | LiDAR 인지용 `VoxelRulebook`, `SubmanifoldSparseConv3d` |
:::

---

## 5. 상세 참조

:::details 양자화 포맷 26종, ScalarDType 33종 및 FP8 표
### 33종 바이트 주소 지정 `ScalarDType` (1바이트 NonZero-Niche 열거형)

| 그룹 | 구체 변형 | 바이트 폭 | 주요 용도 |
| :--- | :--- | :---: | :--- |
| **표준 및 확장 부동소수점** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | `BF16` LLM 가중치/활성화; `F32` 마스터 가중치·누산기·`GATE-07` 3D 좌표; `F64`/`F128` 경직 ODE/PDE. |
| **복소수** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | `SpectralConv1d`/`2d`, FFT/STFT 오디오 프론트엔드, `Fno2dBlock`. |
| **FP8 포맷 9종** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Hopper/Blackwell/MI300 FP8 텐서 코어, 지연 amax 스케일링, OCP MX 블록 지수. |
| **불리언 및 정수** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | 마스크, 토큰 ID, CSR/COO 인덱스, Philox 카운터, 양자화 페이로드. |
| **아핀 양자화 정수** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | 텐서별/채널별 INT8 추론 및 INT32 누산기 스테이징. |
| **서브바이트 및 패킹** *(`StorageFormat` 경유)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1`, `CustomQuant(CustomQuantId)` (`0x8000..=0xFFFF`) | 0.5B / 1 bit | Blackwell NVFP4/MXFP4(바이트당 2원소), 64비트 `BitPackedWord` SNN 스파이크 열(64스파이크당 8B), 외부 확장 포맷. |

### 26종 1급 `QuantScheme` 및 메모리 점유량

| 패밀리 | 스킴 (`QuantScheme`) | 블록 기하 (`원소 → 바이트`) | 유효 bpw | 7B RAM | 70B RAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF 인라인 (13)** | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (`F16` 스케일)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (`F16` 스케일) | `Q4_0`: 4.50<br>`Q4_K`: 4.50<br>`Q6_K`: 6.56<br>`Q8_0`: 8.50 | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX 및 NVFP4 (6)** | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + `F32` 스케일 | `MXFP4`: 4.25<br>`NVFP4`: 4.50<br>`MXFP6`: 6.25 | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **가중치 전용 및 삼진 (7)** | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (2단계 스케일)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (삼진) | `NF4`: ~4.13<br>`AWQ/GPTQ`: ~4.25<br>`BitNet158`: ~2.25 | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |
| **온라인 KV/벡터 (`TurboQuant`)** | `TurboQuantCodec` (`MSE` 2/3/4b, `Prod` 3/4b) | `Philox4x32` 2라운드 FWHT 직교 회전 + `Lloyd-Max` + 1비트 `QJL` (블록 min/max `0 B`)<br>`d=128`: `MSE 3b` `52 B`, `Prod 4b` `72 B` | `3.25` (MSE 3b)<br>`4.50` (Prod 4b) | 온라인 KV 전용<br>(FP16 대비 최대 `4.74×`) | 온라인 KV 전용<br>(FP16 대비 최대 `4.74×`) |
:::

:::details 융합 옵티마이저 12종, 자동미분 4모드 및 분산 학습 (`synop-dist`)
### 4가지 미분 모드 (`synop-autograd`)

| 모드 | API 진입점 | 비용 특성 | 선택 기준 |
| :--- | :--- | :--- | :--- |
| **1. 역방향 테이프** | `Tape`, `TrackedTensor`, `GradStore` | $N$개 파라미터 대비 스칼라 손실 역전파 $O(1)$ | 표준 딥러닝(입력 $N \gg 1$, 스칼라 손실 1개); `synop-graph` 활성화 체크포인팅과 결합. |
| **2. 순방향 듀얼 / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | 입력 방향당 $O(1)$; $N \times N$ 헤시안 없이 정확한 $H \cdot v$ | 소수 입력 / 다수 출력, Newton-CG/자연 그래디언트, $k$차 방향 도함수. |
| **3. 음함수 정리 (IFT)** | `ImplicitIftSolver` | 순전파 반복 횟수와 무관한 $O(1)$ 메모리 | DEQ, 미분 가능 볼록/QP 레이어, 고정점 물리 솔버 ($f(x^*, \theta) = 0$). |
| **4. 연속 시간 Neural ODE 수반** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | 연속 구간 $[t_0, t_1]$에서 $O(1)$ 메모리 | 연속 정규화 플로우, 플로우 매칭 궤적, 불규칙 시계열, PINN. |

### 내장 옵티마이저 12종 (`step_verified(VerifiedGrads<'_>)` 지원)

| 옵티마이저 | 상태 / 파라미터 | 핵심 메커니즘 | 권장 용도 |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (모멘텀) | Heavy-ball / Nesterov 모멘텀 | 비전 CNN (ResNet/ConvNeXt), RL 정책 베이스라인. |
| **`Adam`** | 2× (`m`, `v`) | 적응형 1·2차 모멘트 (결합 L2) | 소형 모델, 빠른 프로토타이핑, RL 크리틱. |
| **`AdamW`** | 2× (`m`, `v`) | 분리된 가중치 감쇠 | 트랜스포머, 임베딩, 편향, 노름의 범용 기본값. |
| **`Muon`** | 1× (모멘텀) | 5스텝 Newton-Schulz 직교화 (`muon_newton_schulz_5`) | LLM/ViT 사전학습 2D 은닉 행렬(1D 파라미터는 `AdamW`와 조합). |
| **`Lion`** | 1× (`m`) | 부호 기반 모멘텀 갱신 | 대배치 비전/확산 학습; 옵티마이저 상태 RAM 절반 절감. |
| **`Lbfgs`** | $2m$ 이력 | 제한 메모리 준뉴턴 곡률 | PINN, 음함수 물리 레이어, 소규모 과학 피팅. |
| **`Adafactor`** | $O(\sqrt{N})$ 인수분해 | 행/열 인수분해 2차 모멘트 | 메모리가 제한된 단일 GPU LLM 파인튜닝. |
| **`RMSprop`** | 1× (`v`) | 제곱 그래디언트 EMA | RNN, 비정상 온라인 RL 가치 헤드. |
| **`Adagrad`** | 1× (`v`) | 누적 제곱 그래디언트 스케일링 | 희소 임베딩 및 추천 테이블. |
| **`Adadelta`** | 2× | 단위 일관 이동 창 갱신 | 학습률 미지정 레거시 시퀀스 모델. |
| **`RAdam`** | 2× (`m`, `v`) | 분산 보정 초기 스텝 | 웜업 없는 트랜스포머 학습. |
| **`NAdam`** | 2× (`m`, `v`) | Nesterov 선행 + Adam | 완만한 정형/NLP 수렴. |

### 조합형 N차원 병렬화 (`synop-dist`)

`synop-dist`는 `libnccl.so.2`를 동적 로드(`NcclCollectiveBackend`, 결정론적 테스트용 `InProcessCollectiveBackend`)하고 `DeviceMesh`(`init_device_mesh`, `submesh`, `flatten`)와 `DTensor`(`Placement::Shard(dim)`, `Replicate`, `Partial`)를 노출합니다. 모든 집합 통신에는 비행 기록 링 버퍼와 SWAR NaN 페이로드 검사가 붙습니다.

| 전략 | SynOP 프리미티브 | 샤딩 대상 | 통신 패턴 | 선택 시점 |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | 가중치, 그래디언트, 옵티마이저 상태 | 3레인 중첩 AllGather + ReduceScatter | 1개 레이어가 GPU 1장에 들어가는 7B–70B 모델 기본값. |
| **HSDP (2D)** | `("replicate", "shard")` 위 `fully_shard` | 노드 내 샤딩, 노드 간 복제 | NVLink AG/RS + 주기적 노드 간 AllReduce | IB/이더넷이 NVLink보다 느린 다중 노드 클러스터. |
| **텐서 병렬 (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | 행렬곱 은닉 차원 | 레이어당 AllReduce 2회 | 단일 레이어/KV가 GPU 1장을 초과하거나 저지연 NVLink 디코딩 시. |
| **시퀀스 병렬 (SP)** | 노름/드롭아웃에서 TP와 조합 | TP 행렬곱 외부 시퀀스 차원 | ReduceScatter + AllGather | 학습 시 TP와 함께 사용해 복제 활성화 메모리를 절감. |
| **컨텍스트 병렬 (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | 어텐션 전반 시퀀스 차원 | 링 KV P2P / 헤드-시퀀스 AllToAll / 희소 클립 | 장문 컨텍스트 학습 (`32k–1M+` 토큰). |
| **전문가 병렬 (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | 랭크 간 MoE 전문가 분산 | 토큰 AllToAll 디스패치/결합 | 희소 MoE (DeepSeek V3/V4, Mixtral, Qwen3-MoE, 전문가 64–256개). |
| **파이프라인 병렬 (PP)** | `PipelineSchedule1F1B` | 노드 간 레이어 분할 | P2P 활성화/그래디언트 송수신 | 마이크로배칭을 쓰는 다중 노드 100B+ 모델. |

```python
import synop
from synop import dist

# 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across "tp" -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```
:::

:::details 어텐션 커널, 스캔, 선형대수, 희소 연산 및 I/O (`synop-compute`, `synop-tensor`, `synop-io`)
### 어텐션 커널 카탈로그 (`synop-compute`)

| 커널 진입점 | 최적 용도 | 동작 방식 |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | 학습 및 프리필 | `resolve_flash_attention_version`을 통해 FA1/FA2 타일링, FA3 Hopper `wgmma`(`flash_attn_fa3_hopper_wgmma_bf16`), FA4 Blackwell `tcgen05`(`flash_attn_fa4_blackwell_tcgen05_bf16`)를 자동 선택. |
| `flash_attn_varlen` | 패킹된 가변 배치 | 누적 `cu_seqlens` 오프셋으로 패딩 없는 가변 길이 어텐션 수행. |
| `paged_attention_splitk` | 장문 컨텍스트 디코딩 | 비연속 물리 페이지 위의 긴 KV 시퀀스를 스레드블록으로 분할 처리. |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | $W_{UK}$/$W_{UV}$를 Q/O에 흡수해 압축 잠재 $c_{KV}$ 페이지에 직접 어텐션 수행(KV RAM 4–16배 절감). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | 단일 패스 인과 프리픽스 + 양방향 블록 마스크(`BlockDiffMaskTag`). |
| `msa2_shared_kv_sparse_attn_fwd` | 초장문 희소 컨텍스트 | 공유 압축 KV 페이지 대상 2단계 top-$k$ 블록 선택(`msa2_exp_free_block_score_topk`). |
| `cascade_merge_lse` | 프리픽스 캐싱 및 Ring CP | 공유 프리픽스+서픽스 또는 분산 청크 간 정확한 로그-합-지수(`LSE`) 출력 병합. |

- **양자화 GEMM 및 핵심 프리미티브**: `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul`(26종 `QuantScheme` 전체), `quantized_linear_q4_0`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.
- **시간축 및 시퀀스 스캔**: 순차 융합 `ssm_scan`/`ssm_scan_bwd`(이항 Revolve $O(\log T)$ 체크포인팅), 작업 효율 `parallel_associative_scan`(Mamba-2 SSD, Gated DeltaNet, RWKV-7, `linear_attention_recurrence`, `ttt_linear_inner_step`), `log_semiring_dp_scan`(CTC, RNN-T, CRF).

### 선형대수 및 희소 포맷 (`synop-tensor`)

- **밀집 BLAS 및 솔버**: `einsum`(`EinsumSpec`), FP8/MX `scaled_mm`, MoE `grouped_mm`, 배치 `ExactDecompositionEngine`, `KrylovIterativeSolver`, `RandomizedSpectralEngine`(CPU 및 `cuSOLVER`: Cholesky, SVD, `eigh`, LU/QR/삼각 `solve`, `expm`, `muon_newton_schulz_5`).
- **공간 인덱싱 (`synop-tensor::sparse_spatial`)**: `knn_search`, `ball_query`, `radius_search`, `farthest_point_sampling`.

| 포맷 | 구조체 | 최적 워크로드 | 핵심 연산 |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | 행 분할 SpMV/SpMM, GNN 메시지 전달 | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU 및 GPU) |
| **CSC** | `CscMatrix` | 열 우선 희소 솔버 및 CSR 전치 | 열 수집, 희소 LU/Cholesky 분해 |
| **COO** | `CooMatrix` | 증분 그래프 구축 및 엣지 리스트 적재 | CSR/CSC 고속 정렬·병합, `SDDMM` |
| **BSR** | `BsrMatrix` | 블록 희소 어텐션 및 2:4 / 16×16 가지치기 | 블록 타일 `SpMM` 및 `SDDMM` |

### 무피클 체크포인트 및 데이터로더 (`synop-io`)

로드 시 임의의 Python 바이트코드를 실행하는 Pickle(`.pt`/`.pth`)은 금지됩니다. `synop-io`는 제로카피 `MmapFile` 위에서 경계 검증된 바이너리 포맷만 읽습니다.
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`): 정확한 바이트 오프셋 검증 및 선택적 유한성 검사.
- **GGUF v3** (`GgufFile`, `GgufWriter`): 사전 역양자화 복사 없이 `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS` 직접 mmap 접근.
- **교착 없는 데이터로더** (`ParallelDataLoader` / `BatchPrefetchIter`): 결정론적 에폭 셔플(`SamplerKind`), 유계 락프리 프리페치 큐, 조기 종료 및 `Ctrl-C` 시 안전한 드롭 보장.
:::

:::details 13행 OS PAL 및 6개 가속기 백엔드 (`synop-hal`)
### 13행 크로스 플랫폼 OS PAL (`synop-hal::pal`)

| PAL 행 | 추상화 | Linux / macOS / Windows 보장 |
| :--- | :--- | :--- |
| **1–2. VM 및 `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | 페이지 정렬 예약/커밋 및 제로카피 읽기 전용 가중치 매핑. |
| **3. Huge Pages / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | THP(`MADV_HUGEPAGE` / 대형 페이지) 권고로 TLB 미스 절감. |
| **4. W^X JIT 페이지** | `WxCodeBuffer` | `RW` 할당, 코드 기록, I-캐시 플러시 후 `RX` 전환(`RWX` 금지). |
| **5. 어피니티 및 NUMA** | `NumaNodeId`, `NumaSlabAllocator` | 워커 스레드와 슬랩을 로컬 NUMA 소켓에 고정. |
| **6. 드라이버 로더** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | 정제된 경로로 런타임 `dlopen`/`LoadLibraryW` 로드; 컴파일 타임 벤더 링크 0건. |
| **7. 심볼 리졸버** | `SymbolResolver`, `RawSymbolPtr` | `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64`, `libtpu` 타입 안전 vtable 로드. |
| **8. Fork 안전성** | `ForkEpochStamp` (`ForkGuard`) | PID + fork 세대 추적으로 POSIX `fork()` 직후 즉시 실패 처리. |
| **9. 단조 시계** | `monotonic_now_ns` | SLA 추적 및 프로파일링용 나노초 단조 클록. |
| **10. IPC 핸들** | `OsPal` IPC 프리미티브 | 분리 서빙 및 집합 통신용 프로세스 간 CUDA/Vulkan/SHM 핸들 전달. |
| **11. 경로 보안** | `PathNormalizer` | `..` 탐색, 심볼릭 링크 탈출, 절대 경로 덮어쓰기 차단(ZIP-slip 방화벽). |
| **12–13. 프로브** | `IsaCapabilityProbe`, `OsPal` 환경 가드 | 안전한 CPUID/sysctl 기능 탐색 및 스레드 안전 환경 변수 검사. |

### 병렬 CPU 및 가속기 프로파일 (`synop-hal::cpu`, `synop-hal::accel`)

- **병렬 CPU (OpenMP 배제)**: `CpuWorkStealingPool`(Chase-Lev `WorkStealingDeque`), `IsaCapabilityProbe` + `SimdKernelVTable`(AVX2+FMA+F16C, AVX-512, ARM NEON, Scalar, BLIS 6×16 `blis_gemm_f32`), RAII MXCSR `DenormalGuard`, `NumaSlabAllocator`.
- **이종 디바이스 동기화**: 24바이트 무패딩 POD `HalEventToken`(`device`, `stream_id`, `stream_gen`, `event_id`, `flags`)로 뮤텍스 없이 CUDA, Metal, CPU 스트림 간 버퍼를 인계합니다.

| 백엔드 | 지원 하드웨어 | 주요 기능 |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell DC `SM100` / WS `SM120`) | 런타임 `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`, Hopper `wgmma` 및 Blackwell `tcgen05`+TMEM(`GpuArchProfile`), 전용 풀 `CudaGraphService`, `CudaVmmService`, `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | 동적 `libamdhip64` + `libhiprtc`(`HiprtcCompiler`), 네이티브 FNUZ FP8. |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | UMA 4계층 제로카피 호스트/GPU 버퍼, 3계층 AOT Metallib 캐시, `MTLSharedEvent`. |
| **Vulkan 1.3** | 데스크톱, Android, 임베디드 GPU | SPIR-V 컴퓨트 셰이더, 스토리지 버퍼, `VkFence` 및 Timeline Semaphore. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | 직접 OpenXLA PJRT C API (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **엣지 NPU 및 OOT** | 커스텀 NPU, 뉴로모픽 칩 | 외부 확장 디바이스용 개방형 `HalDeviceRegistry`(`DeviceKind::OOT_BASE`). |
:::

:::details 빠른 검증 체크리스트 (기반 → Layer 3)
dtype, 커널, 자동미분, 도메인 크레이트를 수정한 뒤 아래 CPU 격리 명령을 실행합니다.

```bash
# 1. Verify SSOT 6-language OpSchema codegen & no_std dtype invariants
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-opschema

# 2. Verify HAL PAL, compute kernels, graph JIT/SYNPAOT3, and autograd/NN
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal -p synop-compute -p synop-graph -p synop-autograd -p synop-nn

# 3. Verify Python E2E parity for Layers 0–3
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_foundation.py tests/python/test_hal.py \
  tests/python/test_layer1.py tests/python/test_layer2.py tests/python/test_layer3.py
```
:::

---

**다음 단계**: [04 — 모델 및 고처리량 서빙](04-models-and-serving.md)에서 Layer 3 블록을 31종 이상의 모델 아키텍처로 조립하고 연속 배칭, 페이징 KV 캐시, 프리픽스 기수 트리, 투기적 디코딩을 배포합니다.
