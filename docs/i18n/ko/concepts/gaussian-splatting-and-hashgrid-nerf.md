# 3D 가우시안 스플래팅과 HashGrid NeRF란 무엇인가?

:::tldr
- **목표** | `synop-3d`가 순수 Rust로 3D 가우시안 스플래팅(EWA 투영 + 미분 가능 알파 합성)과 Instant-NGP 다중 해상도 `HashGrid` NeRF를 구현하는 원리를 이해합니다.
- **파이프라인** | `GaussianSplat3dScene` -> `gaussian_3d_project_splats` -> `gaussian_splat_rasterize_fwd` / `InstantNgpNerfModel` -> `hash_grid_encode_fwd` -> `nerf_volume_render_fwd_tensor`
- **보장** | `#![forbid(unsafe_code)]`, 외부 크레이트 제로, 두 렌더러 모두 해석적 역전파 제공, Unity·UE5·모바일 런타임 직접 임베딩 가능.
:::

---

## 1. 상호 보완적인 두 신경 렌더링 모델

신경 3D 장면 표현은 학습 방식, 질의 비용, 배포 크기 사이에서 균형을 잡습니다. `synop-3d`는 외부 의존성 제로와 `#![forbid(unsafe_code)]` 아래 두 대표 패러다임을 나란히 제공합니다.

**3D 가우시안 스플래팅(3DGS)**은 이방성 3D 가우시안 집합을 2D 타원으로 투영해 앞→뒤(front-to-back)로 합성합니다. **Instant-NGP NeRF**는 압축된 다중 해상도 공간 해시 테이블과 2계층 MLP로 암묵적 방사장(radiance field)을 표현합니다.

:::cards
@card [3DGS] `GaussianSplat3dScene` (`gs3d.rs`)
학습 가능한 `means3d [N, 3]`, `log_scales [N, 3]`, `quats_wxyz [N, 4]`, `sh_dc [N, 3]`, `opacity_logits [N]`을 보관합니다. `render_camera`, `backward_raster`, 적응형 밀도 제어 `densify_and_prune`을 구현합니다.

@card [EWA + 래스터] 투영 및 알파 합성 (`rendering.rs`)
`gaussian_3d_project_splats`는 EWA 아핀 선형화로 3D 공분산을 투영하고 IEEE-754 `f32::total_cmp`로 깊이를 정렬합니다. `gaussian_splat_rasterize_fwd`/`bwd`는 CUDA NVRTC(`synop_gaussian_splat_rasterize_fwd_f32`) 또는 CPU 병렬 행 청크로 앞→뒤 알파 블렌딩을 실행합니다.

@card [HASHGRID] `HashGridConfig` (`rendering.rs`)
$[0, 1]^3$ 공간의 3D 좌표를 `num_levels`(기본 `8`)개 기하 격자에서 `[L, T, F]` 테이블(기본 `table_size = 4096`, `feat_dim = 2`)로 매핑합니다. 결정론적 소수 XOR 해싱과 삼선형(trilinear) 보간을 수행합니다.

@card [NERF] `InstantNgpNerfModel` (`nerf.rs`)
`hash_table [L, T, F]`에 `mlp_fc1`(ReLU)과 `mlp_out`(`[sigma_raw, r, g, b]`)을 연결합니다. softplus 밀도, sigmoid RGB, 미분 가능 방출-흡수 적분(`nerf_volume_render_fwd_tensor` / `nerf_volume_render_bwd`)을 사용합니다.
:::

```mermaid
flowchart TD
    subgraph GS["3D 가우시안 스플래팅 (gs3d.rs)"]
        GPARAM["means3d, log_scales, quats_wxyz<br/>sh_dc, opacity_logits"]:::copper
        EWA["gaussian_3d_project_splats()<br/>EWA Sigma_2D = J W Sigma_3D W^T J^T + 0.3 I"]:::teal
        RAST["gaussian_splat_rasterize_fwd/bwd()<br/>앞-&gt;뒤 알파 + T &lt; 1e-4 조기 종료"]:::teal
    end

    subgraph NGP["Instant-NGP HashGrid NeRF (nerf.rs)"]
        COORDS["광선 샘플 좌표 [N, 3] in [0, 1]^3"]:::copper
        HASH["hash_grid_encode_fwd/bwd()<br/>다중 해상도 삼선형 보간 + ngp_spatial_hash"]:::teal
        MLP["mlp_fc1 (ReLU) -&gt; mlp_out<br/>softplus(sigma), sigmoid(RGB)"]:::teal
        VOL["nerf_volume_render_fwd/bwd()<br/>방출-흡수 적분"]:::teal
    end

    subgraph OUT["공통 순수 Rust 출력"]
        IMG["RGB 이미지, 깊이, 투과율<br/>외부 크레이트 제로 (#![forbid(unsafe_code)])"]
    end

    GPARAM --> EWA --> RAST --> IMG
    COORDS --> HASH --> MLP --> VOL --> IMG
```

---

## 2. 핵심 수식: EWA 투영, 알파 블렌딩, 공간 해싱

3DGS의 **EWA(Elliptical Weighted Average)** 스플래팅은 3D 공분산 $\Sigma_{3D}$를 뷰 회전 $W$와 원근 야코비안 $J$로 투영하고, 서브픽셀 에일리어싱을 막기 위해 `0.3 I` 저역 필터를 더합니다:

$$
\Sigma_{2D} = J W \Sigma_{3D} W^\top J^\top + 0.3 I
$$

앞→뒤 래스터라이제이션은 2D 코닉 지수 $p = -\frac{1}{2}(a\,\Delta x^2 + 2b\,\Delta x\Delta y + c\,\Delta y^2)$를 계산해 $[-20, 0]$ 밖이나 $\alpha < 1/255$인 스플랫을 건너뜁니다. $\alpha \le 0.99$로 클램핑하며 잔여 투과율이 $10^{-4}$ 아래로 떨어지면 조기 종료합니다:

$$
C = \sum_i T_i \alpha_i c_i + T_{\text{rem}} c_{\text{bg}}, \qquad
T_{i+1} = T_i (1 - \alpha_i)
$$

Instant-NGP는 레벨 $l$마다 해상도 $N_l = \lfloor N_{\text{base}} \cdot b^l \rfloor$를 구하고, 8개 정육면체 꼭짓점 $(x, y, z)$를 크기 $T$ 테이블로 해싱한 뒤 삼선형 보간합니다:

$$
h(x, y, z) = (x \oplus 2654435761\,y \oplus 805459861\,z) \bmod T
$$

:::compare
@col bad 무거운 Python + 커스텀 C++/CUDA 확장
- 프레임 하나를 그리려 해도 PyTorch, `nvcc`, `ninja`, 플랫폼별 휠 툴체인이 필요합니다.
- Python이 없는 Unity, Unreal Engine 5, iOS, Android, 웹 타깃에서는 빌드나 배포가 막힙니다.
- 학습 코드와 엔진 코드가 갈라져 체크포인트와 런타임 출력 사이에 수치 오차가 생깁니다.
- 깊이 정렬 시 검증되지 않은 `NaN`이 패닉이나 순서 붕괴를 유발할 수 있습니다.

@col good 순수 Rust `synop-3d` (외부 크레이트 제로)
- 워크스페이스 크레이트(`synop-dtype`..`synop-nn`)만으로 `#![forbid(unsafe_code)]` 아래 컴파일됩니다.
- Python 없이 `synop-ffi`/C-ABI로 Unity, UE5, 데스크톱 게임, 모바일 앱에 직접 임베딩됩니다.
- 동일한 해석적 순전파/역전파 연산을 CPU 스레드 또는 CUDA NVRTC(`AUDIO_VISION_3D_CUDA_SRC`)에서 실행합니다.
- IEEE-754 `f32::total_cmp`로 정렬하고 오류 반환형 `try_gaussian_3d_project_splats`를 제공합니다.
:::

---

## 3. 왜 순수 Rust가 Unity·UE5·모바일 임베딩에 적합한가?

게임 엔진과 모바일 앱은 바이너리 크기, 메모리 안전성, 크로스 컴파일 규칙이 엄격한 네이티브 C/C++ 플러그인을 사용합니다. Python 인터프리터나 거대한 CUDA 빌드 파이프라인을 끼워 넣으면 모바일 패키징이 깨지고 런타임 크기가 수 GB씩 불어납니다.

`synop-3d`는 외부 크레이트와 `unsafe` 블록이 모두 없으므로 `synop-ffi`와 함께 작은 네이티브 라이브러리로 깔끔하게 컴파일됩니다. 동일한 장면 가중치(`GaussianSplat3dScene` 또는 `InstantNgpNerfModel`)가 개발자 CPU, 모바일 기기, CUDA 워크스테이션에서 결정론적으로 동작합니다.

:::steps
#### 1. 명시적 실시간 장면은 3DGS, 압축 방사장은 HashGrid NeRF 선택
편집 가능한 점 기반 프리미티브와 `densify_and_prune` 적응형 밀도 제어가 필요하면 `GaussianSplat3dScene`을 사용합니다. 고정 크기 해시 테이블 `[L, T, F]`와 임의 3D 좌표 질의용 소형 2계층 MLP가 필요하면 `InstantNgpNerfModel`을 사용합니다.

#### 2. `ComputeContext`를 통한 투영 및 렌더링 실행
CUDA 컨텍스트에서는 `gaussian_splat_rasterize_fwd`, `hash_grid_encode_fwd`, `nerf_volume_render_fwd_tensor`가 `AUDIO_VISION_3D_CUDA_SRC`의 NVRTC 커널을 컴파일·실행합니다. CPU 컨텍스트에서는 호출 코드 변경 없이 병렬 청크 루프로 실행됩니다.

#### 3. 현재 래스터라이저 실행 모델 확인
현재 `synop-compute::domains::rendering`의 `synop_gaussian_splat_rasterize_fwd_f32`는 공유 메모리 2D 타일 비닝 패스 대신 깊이 정렬된 스플랫 목록에 대해 1D 픽셀 병렬 그리드 `(height * width).div_ceil(256)`를 실행합니다. 덕분에 커널이 간결하며 중소규모 장면에서 이식성이 높습니다.

#### 4. 해석적 역전파로 학습·미세조정 수행
`backward_raster`, `backward_hash_grid`, `backward_volume_render`를 직접 호출해 스플랫 파라미터, 해시 테이블 항목, 밀도, 색상의 정확한 기울기를 계산합니다.
:::

---

## 4. 모듈 및 설정 레퍼런스

:::details `synop-3d` 공개 API 및 `HashGridConfig` 기본값
| 심볼 | 모듈 | 역할 / 기본값 |
| :--- | :--- | :--- |
| `GaussianSplat3dScene` | `synop-3d::gs3d` | `means3d`, `log_scales`, `quats_wxyz`, `sh_dc`, `opacity_logits` 보관; `Module` · `PortModule` 구현. |
| `CameraIntrinsics` | `synop-3d::ops` | 핀홀 모델: `width`, `height`, `fx`, `fy`, `cx`, `cy`, `view_r: [f32; 9]`, `view_t: [f32; 3]`. |
| `ProjectedSplatSet` | `synop-3d::ops` | 깊이 정렬된 `indices`, `means2d`, `conics`, `colors`, `opacities`, `depths`. |
| `try_gaussian_3d_project_splats` | `synop-compute` | `NaN`/`Inf` 입력 및 깊이를 `Err(ComputeError::InvalidArgument)`로 거부하는 안전 투영 함수. |
| `InstantNgpNerfModel` | `synop-3d::nerf` | `hash_table [L, T, F]`, `mlp_fc1`(ReLU), `mlp_out`(4출력) 결합. |
| `HashGridConfig::default()` | `synop-3d::ops` | `num_levels: 8`, `table_size: 4096`, `feat_dim: 2`, `base_resolution: 8`, `per_level_scale: 1.5`. |
| `ngp_spatial_hash` | `domains/rendering.rs` | 소수 XOR 해시: `(x ^ y.wrapping_mul(2_654_435_761) ^ z.wrapping_mul(805_459_861)) % table_size`. |
| `PointNet2SetAbstraction` | `synop-3d::pointnet` | `ball_query_gpu`, `scatter_sum_gpu`와 결합된 3D 포인트 클라우드 집합 추상화 계층. |
:::
