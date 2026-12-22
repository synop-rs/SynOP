# 멀티모달 생성과 도메인 확장 아키텍처

:::tldr
- **해결하는 문제** | 이미지·비디오·오디오 생성, 3D 신경 렌더링(`3DGS`/`NeRF`), 단백질 접힘(`SE(3)` 기하), 그래프(`GNN`)를 각각 별도 프레임워크·C++ 확장·커스텀 빌드 파이프라인으로 찢어 관리해야 하는 파편화.
- **통합 설계** | SynOP은 동일한 `DenseTensor` · `CachingAllocator` · `PortModule` · `ParamOverlay`(LoRA/양자화) 코어 위에 **비전(`synop-vision`) · 오디오(`synop-audio`) · 멀티모달 생성(`multimodal_gen.rs`·`diffusion_flow.rs`) · 3D 렌더링/복셀(`synop-3d`) · 3D 기하/단백질(`bio_attn.rs`·`EquivariantTpLayer`) · 그래프/과학(`gnn.rs`·`scientific.rs`)**을 모듈 단위로 얹습니다.
- **런타임 · 언어 지원** | 모든 도메인 크레이트는 `#![forbid(unsafe_code)]` 및 외부 C++ 의존성 0개 원칙을 유지하며, 핵심 생성·기하 모듈(`MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`ConvTranspose1d`·`SnakeActivation`·`TriangleAttention`·`TriangleMultiplicativeUpdate`·`InvariantPointAttention`)은 **6개 개발용 언어(Rust·Python·TypeScript·C99/C++20·C#/Unity·Java 23)**로 즉시 호출됩니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **멀티모달 생성 (`Diffusion` / `Rectified Flow` / `MMDiT`)**: 가우시안 노이즈에서 이미지·비디오·오디오 잠재 표현을 점진적으로 복원하는 생성 패러다임입니다. **`Rectified Flow`**는 노이즈와 데이터 사이를 직선 궤적($x_t = (1-t)x_0 + t\epsilon$)으로 보간해 적은 스텝으로 고품질을 얻고, **`MMDiT`**(`SD3`·`Flux`·`Veo`)는 이미지/비디오/오디오 스트림과 텍스트/조건 스트림에 독립된 `AdaLN-Zero` 변조와 `QKV` 투영을 두고 공동 양방향 어텐션을 수행합니다.
- **분류기 없는 가이던스 (`CFG`, Classifier-Free Guidance)**: 조건 없는 예측(`uncond`)과 조건부 예측(`cond`)의 차이를 가이던스 스케일 $w$만큼 증폭($\hat{\epsilon} = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$)해 프롬프트·오디오·이미지 정렬도를 끌어올리는 기법입니다.
- **시간 인과 3D 합성곱 (`CausalConv3d`)과 주기적 활성화 (`SnakeActivation`)**:
  - **`CausalConv3d`**: 비디오 3D VAE(`Wan-VAE`·`CogVideoX`·`Sora`)에서 시간축 `T`의 과거(왼쪽) 방향에만 `(kT - 1)` 패딩을 붙여 출력 프레임 `t`가 미래 프레임 `> t`를 참조하지 못하게 막습니다.
  - **`SnakeActivation`**: $x + \frac{1}{\alpha}\sin^2(\alpha x)$ 형태의 주기적 활성화 함수로, 음성·음악 파형 합성 보코더(`BigVGAN`·`DAC`)에서 고주파 주기 신호를 안정적으로 복원합니다.
- **미분 가능 3D 표현 (`3D Gaussian Splatting` & `HashGrid NeRF`)**:
  - **`3DGS` (3D Gaussian Splatting)**: 장면을 수만~수백만 개의 3D 가우시안 타원체(위치·공분산·불투명도·구면조화 색상)로 표현하고, **EWA(Elliptical Weighted Average) 투영**으로 2D 화면에 펼친 뒤 앞→뒤 알파 블렌딩으로 미분 가능 래스터화합니다.
  - **`HashGrid NeRF` (Instant-NGP)**: 3D 좌표 $(x,y,z)$를 다중 해상도 격자 코너에서 공간 해시(`(x·p1 ^ y·p2 ^ z·p3) mod T`)로 조회해 삼선형 보간한 뒤, 소형 MLP와 볼륨 적분으로 색상·밀도를 복원합니다.
- **`SE(3)` 등변성(Equivariance) / 불변성(Invariance)과 강체 프레임 (`Rigid3D`)**: 3차원 공간의 회전과 평행이동 군을 **`SE(3)`**라 합니다. 분자·단백질 구조 예측(`AlphaFold2/3`·`NequIP`·`MACE`)에서는 좌표를 통째로 회전·이동해도 스칼라 예측은 변하지 않고(**불변**), 벡터 예측은 똑같이 회전해야(**등변**) 물리적 정합성이 성립합니다.
- **메시지 패싱 (`GNN`)과 푸리에 신경 연산자 (`FNO2D`)**:
  - **`GNN`**: 비정형 그래프에서 이웃 노드·엣지 특징을 모아(`index_select` → `scatter_add_dim`) 노드 표현을 갱신합니다(`GATv2`·`GraphSAGE`·`GIN`·`MPNN`·`R-GCN`).
  - **`FNO2D`**: 2D FFT로 주파수 공간에서 합성곱을 수행해 편미분방정식(PDE) 등 연속 물리장을 해상도에 무관하게 학습합니다.

---

## 2. 발생하는 문제와 SynOP의 도메인 통합 방향

실무 딥러닝 파이프라인은 텍스트 LLM 하나로 끝나지 않습니다. 멀티모달 생성(비디오+오디오+이미지), 3D 장면 재구성(Unity/UE5 임베딩), 구조 생물학·분자 시뮬레이션, 그래프 추천을 함께 다룰 때 기존 생태계에서는 **도메인마다 별도 C++/CUDA 확장(diff-gaussian-rasterization, tiny-cuda-nn, PyG, torchaudio, OpenFold)**을 컴파일해야 하고, 텐서 할당기·자동미분 테이프·LoRA 어댑터·배포 ABI가 도메인마다 단절됩니다.

SynOP은 이를 해결하기 위해 **코어 3계약(`DenseTensor` + `PortModule` + `ParamOverlay`)**을 고정하고 모든 비-LLM 도메인을 동일한 Layer-1 연산·메모리 풀·자동미분 경계 위에 올립니다.

| 도메인 | SynOP 크레이트 · 모듈 | 핵심 프리미티브 | 실행 경로 (CPU / CUDA) |
| :--- | :--- | :--- | :--- |
| **이미지 · 비디오 생성** | `synop-nn` (`diffusion_flow.rs`, `multimodal_gen.rs`) | `NoiseFlowScheduler`(DDPM/DDIM/Rectified Flow), `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `PatchEmbed3d`/`Unpatchify3d`, `ConvTranspose3d`, `cfg_combine`/`multi_cfg_combine` | **`MMDiT`·`CausalConv3d`·`PatchEmbed3d`·`CFG` 0-D2H 디바이스 상주**; `ConvTranspose3d` 멀티코어 스레드풀 |
| **오디오 · 음성 · AV 동기화** | `synop-audio` + `multimodal_gen.rs` | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer`(RVQ), `FsqQuantizer`, `ConvTranspose1d`, `SnakeActivation`, `AudioVisualSyncBlock`, `STFT`/`LogMel`/`MFCC` | **`Conformer`·`RNN-T Joint`·`ConvTranspose1d`·`Snake`·`AVSync` 0-D2H 디바이스 상주**; `RVQ`/`FSQ` 멀티코어 병렬화 |
| **비전 백본** | `synop-vision` (`blocks.rs`, `ops.rs`) + `spatial_attn.rs` | `ConvNeXtBlock`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `VitVisionBlock`, `MbConvBlock`, `FPN`, `DeformConv2d`, `MSDeformAttn`, `RoIAlign`, `NMS` | **`synop-vision/blocks.rs` 전체 0-D2H 디바이스 상주**; `MSDeformAttn` 해석적 역전파 내장 |
| **3D · 미분 가능 렌더링** | `synop-3d` (`gs3d.rs`, `nerf.rs`, `pointnet.rs`) + `specialized.rs` | `GaussianSplat3dScene`(EWA 투영+알파 합성), `InstantNgpNerfModel`(다중 해상도 `HashGrid`), `PointNet2SetAbstraction`, `Conv3d`, `SubmanifoldSparseConv3d` (`VoxelRulebook`) | `domains/rendering.rs` + `Conv3d` + `SparseConv3d` CPU·CUDA 커널 + 해석적 역전파 |
| **단백질 접힘 · `SE(3)` 기하** | `synop-nn` (`bio_attn.rs`, `specialized.rs`) | `Rigid3D`, `InvariantPointAttention`(`IPA`), `TriangleMultiplicativeUpdate`, `TriangleAttention`, `fape_loss`, `EquivariantTpLayer`($Y_{lm}$ $l=0,1,2$ + Clebsch-Gordan TP) | **`TriangleMult`·`TriangleAttn`·`EquivariantTpLayer` 0-D2H 디바이스 상주**; `IPA` 멀티코어 병렬화 및 `SE(3)` 불변성 검증 |
| **그래프 · 과학 ML · SNN** | `synop-nn` (`gnn.rs`, `scientific.rs`, `snn.rs`) | `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `Fno2dBlock`, `TttLinearBlock`, `AelifSpikingBlock`, `SpikformerBlock` | **`GIN`·`MPNN`·`R-GCN`·`GraphSAGE(Sum/Mean)` 0-D2H 디바이스 상주**; `FNO2D` 2D FFT 커널 |

---

## 3. 핵심 구조

:::cards
@card [멀티모달 생성 스택] `diffusion_flow.rs` · `multimodal_gen.rs`
`NoiseFlowScheduler`(Philox4x32 결정론적 노이즈 + DDPM/DDIM/Rectified Flow)와 `MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`PatchEmbed3d`·`ConvTranspose1d`·`SnakeActivation`을 조합해 이미지·비디오·오디오 생성 백본을 단일 프레임워크에서 구성합니다.

@card [미분 가능 3D · 렌더링 사례] `synop-3d` · `domains/rendering.rs`
`GaussianSplat3dScene`(EWA 투영·깊이 정렬·타일 알파 블렌딩·적응형 밀도화/가지치기)과 `InstantNgpNerfModel`(다중 해상도 `HashGrid` + 볼륨 적분)을 외부 C++ 확장 없이 `#![forbid(unsafe_code)]` Rust + CUDA 커널로 실행해 Unity·UE5·모바일에도 그대로 임베딩합니다.

@card [단백질 · `SE(3)` 기하 스택] `bio_attn.rs` · `EquivariantTpLayer`
강체 프레임 `Rigid3D` 기반 `InvariantPointAttention`(`IPA`)과 `fape_loss`, 배치 GEMM 기반 `TriangleMultiplicativeUpdate`·`TriangleAttention`, 그리고 구면 조화 + Clebsch-Gordan `EquivariantTpLayer`(CPU/CUDA/Autograd)로 3D 분자·단백질 모델을 지원합니다.

@card [공통 확장 계약] `PortModule` · `TensorPacket` · `ParamOverlay`
모든 도메인 블록이 동일한 `DenseTensor` 메모리 풀, 이름 기반 `TensorPacket` 포트, 그리고 `ParamOverlay`(LoRA/양자화 비침투 주입)를 공유하므로 도메인 간 멀티모달 연결 시 별도 어댑터 계층이 필요 없습니다.
:::

```mermaid
flowchart TD
    subgraph CORE["공통 코어 계약 (Layer 0~3)"]
        DT["DenseTensor + CachingAllocator + Philox4x32"]:::copper
        PM["PortModule (TensorPacket) + ParamOverlay (LoRA/Quant)"]:::copper
        L1["Layer-1 병렬 커널: sdpa · matmul · conv1d/2d/3d · permute_nd · scatter_add_dim"]:::copper
    end

    subgraph GEN["멀티모달 생성 (이미지 · 비디오 · 오디오)"]
        MM["MMDiTBlock · ConditionedDiTBlock · NoiseFlowScheduler"]:::teal
        VID["CausalConv3d · PatchEmbed3d · AudioVisualSyncBlock"]:::teal
        AUD["Conformer · RNN-T · RVQ/FSQ · ConvTranspose1d · Snake"]:::teal
    end

    subgraph PHYS["3D · 기하 · 그래프 · 과학"]
        R3D["synop-3d: 3DGS (EWA) · HashGrid NeRF · SparseConv3d"]:::teal
        BIO["bio_attn.rs: IPA (SE(3)) · Triangle · EquivariantTp"]:::teal
        GNN["gnn.rs · scientific.rs: GATv2/GIN/R-GCN · FNO2D · TTT"]:::teal
    end

    DT & PM & L1 --> MM & VID & AUD
    DT & PM & L1 --> R3D & BIO & GNN
```

---

## 4. 기존 방식과 차이

:::compare
@col bad 도메인별 파편화된 C++/CUDA 확장 생태계
- 비디오 DiT(`diffusers`), 오디오(`torchaudio`), 3DGS(`diff-gaussian-rasterization`), NeRF(`tiny-cuda-nn`), GNN(`PyG`), 단백질(`OpenFold`)마다 별도 C++/CUDA 확장을 빌드·버전 고정해야 합니다.
- 프레임워크 간 텐서 포맷·메모리 풀·난수 생성기가 달라 멀티모달 결합 시 복사 오버헤드와 재현성 붕괴가 발생합니다.
- 게임 엔진(Unity/UE5)이나 JVM/C# 환경으로 3DGS·오디오·비디오 모델을 직접 임베딩하기 어렵습니다.

@col good SynOP 단일 코어 + 모듈형 도메인 확장
- 비전·오디오·비디오 생성·3D 렌더링(`3DGS`/`NeRF`)·단백질 `SE(3)`·GNN이 **단일 `DenseTensor` + `CachingAllocator` + `Philox4x32`**를 공유합니다.
- 외부 C++ SDK 빌드 없이 순수 Rust + 런타임 `dlopen` GPU 커널로 컴파일·배포됩니다.
- 동일한 C99 ABI 방화벽을 통해 Python뿐 아니라 **C++20, C#/Unity, Java 23, TypeScript**에서도 동일한 생성·도메인 모듈을 직접 실행할 수 있습니다.
:::

---

## 5. 실행 흐름과 6개 개발용 언어 연동

:::steps
#### 1. 모달리티별 인코더·패치화 구성
이미지는 `PatchEmbed2d` / `ConvNeXtBlock`, 비디오는 `CausalConv3d` + `PatchEmbed3d`(`3D M-RoPE` 좌표 동시 방출), 오디오는 `LogMelFrontend` / `ConformerBlock` / `RVQ`·`FSQ`, 3D·분자는 `HashGrid` / `SubmanifoldSparseConv3d` / `Rigid3D`로 공통 `DenseTensor` 공간에 투영합니다.

#### 2. 백본 결합 및 생성 스케줄 실행
이미지·비디오·오디오 생성은 `NoiseFlowScheduler`(Rectified Flow/DDIM) + `MMDiTBlock` + `AudioVisualSyncBlock` + `cfg_combine`으로, 단백질 구조 예측은 `TriangleMultiplicativeUpdate` + `TriangleAttention` + `InvariantPointAttention`으로 실행합니다.

#### 3. 디코더 및 미분 가능 렌더링/합성
비디오 잠재 텐서는 `Unpatchify3d` + `ConvTranspose3d`로, 오디오 잠재열은 `ConvTranspose1d` + `SnakeActivation`으로, 3D 장면은 `GaussianSplat3dScene::render_camera`(3DGS) 또는 `InstantNgpNerfModel`(HashGrid NeRF)로 최종 출력을 생성합니다.

#### 4. 6개 개발용 언어에서 동일 모듈 호출
`MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `SwinWindowAttention`, `AxialAttention`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` 10종은 **Rust · Python(`synop.nn`) · TypeScript(`synop-node`) · C99(`synop_c_nn.h`) · C++20(`synop/nn.hpp`) · C#/Unity(`SynOP.Nn`) · Java 23(`rs.synop.nn.AttentionModules`)** 6개 개발용 언어 전체에 노출·검증되어 있습니다.
:::

---

## 6. 현재 제약과 주의점

- **3DGS·NeRF·일부 보조 연산의 호스트 경계**: `synop-compute::domains::rendering`에 3DGS 래스터화·HashGrid 인코딩·볼륨 렌더링의 CUDA 커널이 구현되어 있으나, 상위 래퍼(`synop-3d/src/gs3d.rs`, `pointnet.rs`)의 카메라 전처리·밀도화(`densify_and_prune`) 일부 구간은 호스트 CPU 경로를 거칩니다.
- **전용 CUDA 커널 미분리 항목**: `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `ConformerBlock`, `RNN-T Joint`, `TriangleMult/Attn`, `GIN`/`MPNN`/`R-GCN`은 0-D2H 디바이스 상주 경로(CUDA + 멀티코어 CPU)로 동작합니다. 반면 `ConvTranspose3d`, `InvariantPointAttention`(`IPA`), `MSDeformAttn`, `RVQ`/`FSQ`는 현재 멀티코어 CPU 스레드풀 기반으로 실행되며 전용 fused CUDA 커널은 아직 분리 구현되지 않았습니다.
- **일부 3D/생성 헬퍼의 FFI 범위**: `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d`, `MSDeformAttn`, `fape_loss`는 현재 Rust `synop-nn` 전용이며 타 언어 FFI 래퍼는 아직 추가되지 않았습니다.

---

:::details 구현 명세 (핵심 수식: Rectified Flow · Snake · SE(3) IPA/FAPE · 3DGS EWA · HashGrid)
**1. Rectified Flow & 다중 조건 CFG (`diffusion_flow.rs` · `multimodal_gen.rs`)**:

$$
x_t = (1 - t)\,x_0 + t\,\epsilon, \qquad v_\theta(x_t, t) \approx \epsilon - x_0
$$

$$
\hat{v} = v_\varnothing + \sum_{k} w_k\,(v_{c_k} - v_\varnothing)
$$

**2. 오디오 보코더 Snake 활성화 (`multimodal_gen.rs`)**:

$$
\operatorname{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)
$$

**3. 단백질 접힘 `SE(3)`-불변 FAPE 손실 (`bio_attn.rs`)**:

$$
\mathcal{L}_{\text{FAPE}} = \frac{1}{N M} \sum_{i=1}^{N}\sum_{j=1}^{M}
\frac{\min\!\left(\left\| T_{\text{pred}, i}^{-1}(x_{\text{pred}, j}) - T_{\text{true}, i}^{-1}(x_{\text{true}, j}) \right\|_2,\; d_{\text{clamp}}\right)}{Z}
$$

**4. 3D Gaussian Splatting EWA 투영 및 알파 합성 (`synop-3d` · `domains/rendering.rs`)**:

$$
\Sigma_{3D} = R\, S\, S^\top R^\top, \qquad
\Sigma_{2D} = J\, W\, \Sigma_{3D}\, W^\top J^\top + \epsilon I
$$

$$
C = \sum_{i=1}^{K} c_i\,\alpha_i \prod_{j=1}^{i-1}(1 - \alpha_j), \qquad
T_i = \prod_{j=1}^{i-1}(1 - \alpha_j)
$$

**5. Instant-NGP 다중 해상도 공간 해시 (`HashGrid`, `domains/rendering.rs`)**:

$$
h(x, y, z) = \bigl((x \cdot \pi_1) \oplus (y \cdot \pi_2) \oplus (z \cdot \pi_3)\bigr) \bmod T,
\qquad \pi_1 = 1,\; \pi_2 = 2{,}654{,}435{,}761,\; \pi_3 = 805{,}459{,}861
$$
:::
