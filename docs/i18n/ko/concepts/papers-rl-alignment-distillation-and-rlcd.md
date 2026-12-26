# 연구 논문-구현 객체 백과사전 — 제5권: 범용 강화학습(라이브 트레이너 31종 전체), 선호 정렬, 지식·깊이 증류 및 보정 System-1 의사결정(RLCD)

:::tldr
- **엄격한 4분할 Layer-6 분류 체계 (`synop-framework`)** | **라이브 트레이너 31종 전체**를 중복 없는 4개의 독립 모듈로 분리합니다: `supervised::`(**1종**), `alignment::`(**4종**), `distill::`(**11종**), `rl::`(**15종**). 공통 기반은 `rl::space`, `rl::spi`, `rl::advantage`, `rl::losses`, `runtime::`이 제공합니다.
- **폐루프 보정 System-1 의사결정 (`synop-serve` + `synop-framework`)** | Layer 5(`exec::decision`)는 학습 의존성 없이 접두사 자유 `CandidateSuffixTrie` 스코어링, 감쇠 뉴턴-랩슨 `TemperatureScaler` 보정, `EscalationPolicy` 에스컬레이션 게이팅을 수행하며, Layer 6(`rl::calibrated_decision`)은 엄밀 적정 스코어링 규칙, 매끄러운 리스트와이즈 마진, 동결 참조 KL 앵커, 정확한 트라이 간선 역전파로 의사결정 정책을 직접 학습합니다.
- **소스·논문 교차 검증** | 모든 트레이너, 어드밴티지 추정기, 손실 커널, SPI 트레이트, 런타임 가중치 동기화 브리지, Layer 5 의사결정 객체, C99 FFI 심볼(`crates/synop-ffi/src/{rl,rl_trainers,serve/decision}`)을 실제 Rust 구현과 **검증된 1차 연구 문헌 66편**에 1:1로 대응시켰습니다.
:::

---

## 1. 엄격한 4분할 Layer-6 분류 체계와 System-1 보정 의사결정 아키텍처

사후 학습 파이프라인은 수학적으로 서로 다른 4가지 패러다임—최대우도 모방(`SFT`), 정적 오프라인 선호 최적화(`DPO`/`IPO`/`SimPO`/`ORPO`/`KTO`/`RM`), 교사·속도장·직접보상 매칭(`OPD`/`Depth`/`DMD`/`sCM`/`MeanFlow`/`Shortcut`/`Self-Forcing`/`CausVid`/`ReFL`), 그리고 환경·롤아웃 상호작용 기반 순수 강화학습(`PPO`/`GRPO`/`Agentic`/`Cascade`/`Flow-GRPO`/`Video-GRPO`/`AudioLM-GRPO`/`DQN`/`SAC`/`MAPPO`/`Dreamer`/`Robotics-Chunk-PPO`/`ReinFlow`/`FQL`)—을 하나의 모호한 "RL" 네임스페이스 아래 뒤섞는 경우가 많습니다.

`synop-framework`는 컴파일 타임에 강제되는 엄격한 4분할 모듈 경계(`#![forbid(unsafe_code)]`)를 유지하며, Layer 5 추론 런타임(`synop-serve::exec::decision`)은 Layer 6 학습 코드를 단 한 줄도 임포트하지 않도록 격리되어 있습니다.

```mermaid
flowchart TD
    FOUND["Layer-6 공통 기반: rl::space (페이로드) | rl::spi (트레이트 및 리플레이) | runtime:: (Reshard, HotSwap, LoRA-Disable Ref, UnifiedHub)"]

    SUP["supervised:: (라이브 트레이너 1종) | 순수 MLE 응답 마스킹 CE: SftTrainer"]
    ALIGN["alignment:: (라이브 트레이너 4종) | 정적 오프라인 선호 및 RM: DpoTrainer | RewardTrainer | DiffusionDpoTrainer | AudioLmDpoTrainer"]
    DIST["distill:: (라이브 트레이너 11종) | 분포, 속도장, 깊이 및 직접보상 매칭: OpdTrainer | DepthDistillationTrainer | DmdTrainer | ScmTrainer | MeanFlowTrainer | ShortcutScfmTrainer | AudioLmOpdTrainer | OfflineStreamingConsistencyTrainer | SelfForcingVideoTrainer | CausVidWorldDistillTrainer | ReflTrainer"]
    RL["rl:: (라이브 트레이너 15종) | 순수 RL (PG, Cascade, Off-Policy, MARL, World, Diffusion/Audio/Robotics): PpoTrainer | GrpoTrainer | AgenticGrpoTrainer | CascadeRlOrchestrator | FlowGrpoTrainer | VideoGrpoTrainer | AudioLmGrpoTrainer | EnvPpoTrainer | SacTrainer | DqnTrainer | MappoTrainer | DreamerTrainer | RoboticsChunkPpoTrainer | ReinFlowTrainer | FlowQlearningTrainer"]

    FOUND --> SUP
    FOUND --> ALIGN
    FOUND --> DIST
    FOUND --> RL

    TRIE["Layer 5: CandidateSuffixTrie (접두사 자유 아레나 트라이)"]
    PRIM["Layer 5: DecisionPrimitive (Binary | Choice | OrdinalScore)"]
    TEMP["Layer 5: TemperatureScaler (u = ln T 뉴턴-랩슨) 및 CalibrationMetrics"]
    GATE["Layer 5: EscalationPolicy 및 DecisionGateTelemetry (원자적 감사 카운터)"]
    S1["FastAccept (System-1 추가 디코딩 0스텝 즉시 판정)"]
    S2["EscalateSystem2 (전체 숙고 및 CoT 생성)"]
    RLCD["Layer 6: rl::calibrated_decision (RLCD 적정 스코어링 및 트라이 간선 역전파)"]
    SYNC["runtime::HotSwapWeightSync 및 UnifiedHubWeightSync (원자적 가중치 컷오버)"]

    TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"모든 신뢰 임계 통과"| S1
    GATE -->|"임계 하나라도 위반"| S2
    S1 -->|"기록된 결과 및 검증기 피드백"| RLCD
    S2 -->|"정답 및 소프트 교사 타깃"| RLCD
    RLCD -->|"보정 정책 업데이트"| SYNC
    RL -->|"온라인 정책 업데이트"| SYNC
    SYNC -->|"갱신된 WeightBank / AdapterSlot"| TRIE
```

### 4개 모듈이 상호 배타적이어야 하는 이유

| Layer-6 모듈 | 라이브 트레이너 수 | 학습 신호와 확률적 구조 | 엄격한 모듈 경계 규칙 |
| :--- | :---: | :--- | :--- |
| **`supervised::`** | **1종** | 정답 토큰 시퀀스 기반 응답 영역 마스킹 최대우도추정(MLE). | 보상, 선호 쌍, 교사 확률 분포, 중요도 비율을 전혀 사용하지 않습니다. |
| **`alignment::`** | **4종** | 정적 오프라인 선호 쌍 $(y_w \succ y_l)$ 또는 비쌍 이진 피드백 $(y, \pm)$ 및 쌍별 보상 모델링. | 닫힌 형식의 암묵적 보상 또는 Bradley-Terry 우도를 최적화하며, 온라인 탐색이나 TD 가치 부트스트래핑을 수행하지 않습니다. |
| **`distill::`** | **11종** | 밀집 교사 로짓/로그확률, 스코어 크리틱 벡터장, ODE 속도 자기일관성, 또는 미분 가능 보상 함수. | 해석적 기울기로 발산·속도·보상 목적식을 직접 최소화하며, REINFORCE/PPO 우도비 추정이나 MDP 가치 크리틱을 사용하지 않습니다. |
| **`rl::`** | **15종** | 검증기·보상모델·상호작용 환경이 주는 스칼라 보상; 정책 기울기 중요도비, 그룹 기준선, 벨만 TD 백업, 잠재 월드모델 상상. | 순수 강화학습 전용입니다(`CascadeRlOrchestrator`는 Stage 1에서 `alignment::losses::dpo_loss`를 호출하지만, 누적 KL 예산을 Stage 2 온라인 GRPO로 인계하는 다단계 RL 오케스트레이터이므로 `rl::`에 속합니다). |

---

## 2. 범용 공간·페이로드, 개방형 SPI 및 공유 런타임 인프라

### 2.1 도메인 다형 공간 및 페이로드 (`crates/synop-framework/src/rl/space.rs`)

`synop_framework::rl::space`는 텍스트 LLM, 멀티턴 도구 에이전트, 5D 이미지·비디오 잠재 텐서, 다중 코드북 RVQ 오디오 LM, 고전 제어, CTDE 멀티에이전트, 로보틱스 액션 청크, 잠재 월드모델을 단일 강타입 페이로드 체계로 통합합니다.

| Rust 객체 | 역할 및 도메인 의미 | 핵심 필드 / 헬퍼 메서드 |
| :--- | :--- | :--- |
| `ActionSpace` | 이산·연속·토큰·잠재 텐서 도메인을 아우르는 검증 가능 행동 공간. | `Discrete(usize)`, `Box { low, high }`, `TokenSequence { vocab_size, max_len }`, `LatentTensor { shape: [usize; 5] }`; `validate()`, `dim()`. |
| `ObservationSpace` | 벡터·이미지·비디오·토큰·멀티모달 딕셔너리 관측 공간. | `Vector(usize)`, `Image([C, H, W])`, `Video([T, C, H, W])`, `Tokens { max_len }`, `Hybrid(Vec<String>)`; `flat_dim()`. |
| `Action` | 정책이 샘플링하여 환경에 전달하는 구체 행동. | `Discrete(usize)`, `Continuous(Vec<f32>)`, `Tokens(Vec<u32>)`; `as_discrete`, `as_continuous`, `as_tokens`. |
| `RolloutPrompt` | `RolloutBackend::generate`에 전달되는 프롬프트·조건 입력. | `prompt_id`, `text`, `token_ids`, `conditioning`(CLIP/T5/UMT5 임베딩 등), `ground_truth`(RLVR 검증기용), `metadata`; `from_tokens`, `from_conditioning`. |
| `TokenRollout` | PPO, GRPO, DPO, OPD, SFT, RM용 단일 턴 LLM·멀티모달 토큰 롤아웃. | `prompt_ids`, `response_ids`, `old_log_probs`, `ref_log_probs`, `values`, `finish_reason`. |
| `AgenticTrajectory` | 멀티턴 도구 호출 및 멀티에이전트 역할 그래프 궤적(손실 마스킹·지연 추적 포함). | `loss_mask: Vec<u8>`(`1` = 학습 대상 에이전트 토큰, `0` = `<tool_response>` 마스킹), `turn_boundaries`, `turn_rewards`, `agent_roles`, `policy_generation`; `active_token_count()`, `masked_token_count()`, `turn_spans()`, `num_turns()`. |
| `DenoisingTrajectory` | 5D `[B, T, C, H, W]` 이미지(`T = 1`) 및 비디오(`T > 1`) 디퓨전·플로우 디노이징 궤적. | `latent_shape`, `timesteps`, `step_log_probs`, `step_ref_log_probs`, `step_weights`, `pred_velocity_or_eps`, `ref_velocity_or_eps`, `target_velocity_or_eps`, `final_sample`, `prompt_embedding`; `is_video()`, `num_frames()`, `num_steps()`. |
| `VideoTrajectory` | 프레임별 독립 타임스텝(Diffusion Forcing)과 인과 청크·깜빡임 텔레메트리를 담은 비디오 궤적. | `latent_shape`, `per_frame_timesteps`, `chunk_boundaries`, `chunk_log_probs`, `chunk_ref_log_probs`, `frame_latents: Vec<Vec<f32>>`, `motion_magnitudes`, `conditioning`, `fps`; `num_frames()`, `num_chunks()`. |
| `AlignmentSpan` | 듀플렉스 텍스트-오디오 시간 정렬 구간 `[text_start, text_end) <-> [audio_frame_start, audio_frame_end)`. | `audio_text_alignment_loss` 및 `AudioLmGrpoTrainer`에서 사용하는 Copy 구조체. |
| `AudioLmRollout` | 텍스트 스트림 + 다중 RVQ 코드북(`codebook 0` 의미 토큰, `1..Q-1` 미세 음향 토큰) 오디오 LM 페이로드. | `text_ids`, `text_old_log_probs`, `text_ref_log_probs`, `codebook_tokens`, `codebook_old_log_probs`, `codebook_ref_log_probs`, `alignment_spans`, `sample_rate_hz`, `frame_rate_hz`, `transcript`, `speaker_embedding`; `flatten_old_log_probs()`, `flatten_ref_log_probs()`, `duration_sec()`. |
| `EnvTransition` | 단일 에이전트 MDP 전이 $(s, a, r, s', \text{term}, \text{trunc}, \log \pi, V)$. | `done() -> self.terminated \|\| self.truncated`. |
| `MultiAgentStep` / `MultiAgentTransition` | 동시 다중 에이전트 환경 스텝 및 국소 관측 `obs` + 중앙 전역 상태 `global_state`를 함께 보관하는 CTDE 전이. | `obs_per_agent`, `global_state`, `rewards_per_agent`, `team_reward`, `terminated_per_agent`, `truncated`; `all_done()`, `any_done()`. |
| `ActionChunkTransition` | 안전성 위반 횟수 및 상상 플래그를 포함하는 후퇴 수평선 로보틱스·VLA 액션 청크 전이(`[horizon * action_dim]`). | `action_chunk`, `horizon`, `action_dim`, `ref_log_prob`, `safety_violations`, `is_imagined`. |
| `WorldImaginationRollout` | 월드모델 내부에서 상상된 잠재 궤적(Dreamer / Dyna). | `latent_states`, `actions`, `predicted_rewards`, `predicted_continues`, `values`, `log_probs`. |
| `SamplePayload` & `RolloutSample` | `sample_id`, 공유 `group_id`, 8종 `SamplePayload` 변형, `metadata`를 담는 범용 롤아웃 봉투. | `Tokens`, `Agentic`, `Denoising`, `Video`, `AudioLm`, `Control`, `ActionChunk`, `WorldImagination` 생성자 및 `as_*` 접근자. |
| `PreferencePair<T>` / `KtoSample<T>` / `SftSample` | `alignment::` 및 `supervised::`와 공유되는 비-RL 배치 단위. | `PreferencePair { prompt_id, chosen, rejected }`, `KtoSample { prompt_id, sample, desirable }`, `SftSample { input_ids, target_ids, loss_mask }`. |

### 2.2 개방형 서비스 제공자 인터페이스(SPI) 및 리플레이 버퍼 (`crates/synop-framework/src/rl/spi.rs`)

모든 트레이너는 객체 안전(object-safe) SPI 트레이트에만 의존하므로 외부 시뮬레이터, 원격 vLLM/SGLang 롤아웃 엔진, HTTP/gRPC 보상 서버, C99 FFI 콜백을 내부 결합 없이 연결할 수 있습니다.

- **보상·롤아웃·정책 SPI**:
  - `RewardOutcome`(`score`, `breakdown`), `RewardFn`, `CompositeReward`(비유한 보상 차단 및 계층형 breakdown 병합 가중합), `FnReward<F>`.
  - `RolloutBackend`(`generate`), `ReferencePolicy`(`ref_log_probs`), `TeacherPolicy`(`teacher_log_probs`), `PolicyBackend`(`compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params`).
  - `WeightSyncReceipt`(`generation`, `synced_tensors`, `backend_tag`) 및 `WeightSyncPort`(`sync_weights`).
- **생성 모델 증류 SPI**:
  - `GeneratorBackend`(`generate`, `apply_generator_step`, `weight_generation`, `snapshot_params`): 1스텝·소수스텝 학생 생성기(`DmdTrainer`, `ScmTrainer`, `SelfForcingVideoTrainer`).
  - `ScoreCriticBackend`(`predict_real_score`, `predict_fake_score`, `update_fake_score`, 선택적 DMD2 `gan_logit`, `update_gan_critic`).
- **제어·MARL·월드모델·로보틱스 SPI**:
  - `EnvStep`, `Env`, `VecEnv`, `SyncVecEnv`(종료 시 자동 리셋하되 정확한 부트스트래핑을 위해 종료 직후 `step.obs` 보존).
  - `WorldModelUpdateStats` 및 `WorldModelBackend`(`update_world_model`, `imagine_rollouts`, `update_actor_critic_imagined`, `act_real`).
  - `MultiAgentEnv`(`reset_multi`, `step_multi`), `MultiAgentActorCritic`(`act`, `central_value`, `evaluate`, `update_batch`, 기본 `update_agent`).
  - `ActionChunkEnv`(`action_bounds`, `max_action_delta`, `reset_chunk`, `step_chunk`), `ActionChunkPolicy`(`act_chunk`, `value`, `evaluate_chunk`, `update_chunk_policy`), `ChunkWorldImaginer`(`imagine_chunk_transitions`).
- **오프폴리시 리플레이 버퍼 (Schaul et al., ICLR 2016, `arXiv:1511.05952`)**:
  - `ReplayBatch`, `ReplayBuffer` 트레이트, `UniformReplayBuffer`(Layer-0 `synop_dtype::PhiloxRng` + `RngDomain::Rl` 결정론적 링 버퍼).
  - `PrioritizedReplayBuffer`: 층화 비례 우선순위 리플레이(PER)로 우선순위 $p_i = (|\delta_i| + \epsilon)^\alpha$($\epsilon = 10^{-5}$), 추출 확률 $P(i) = p_i / \sum_k p_k$, 정규화 중요도 샘플링 가중치:
    $$w_i = \frac{(N \cdot P(i))^{-\beta}}{\max_{j \in \mathcal{B}} (N \cdot P(j))^{-\beta}}, \qquad \alpha, \beta \in [0, 1]$$
    `set_beta(beta)`로 어닐링하며, C99 FFI에서 `synop_rl_uniform_replay_*`, `synop_rl_prioritized_replay_*`, `synop_rl_replay_batch_*`, `synop_rl_composite_reward_*`, `synop_rl_sync_vec_env_*`로 노출됩니다.
- **공통 라이프사이클 인프라 (`lib.rs`)**: 모든 트레이너는 `Callback` 트레이트, `CallbackChain` 라이프사이클 훅, `CheckpointPort` 체크포인팅, `TrainConfig`를 공유합니다.

### 2.3 공유 런타임 가중치 동기화, 0-바이트 LoRA 참조 및 Layer 4+5 브리지 (`crates/synop-framework/src/runtime/`)

**논문 근거 — LoRA 베이스 가중치 공유**:
- **Hu et al. (Microsoft, ICLR 2022)** — *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685`). 베이스 가중치 $W_0$를 동결하고 저랭크 갱신 $\Delta W = B A$만 학습하므로, 활성 어댑터를 비활성화하는 것만으로 **추가 메모리 0바이트**로 동결 참조 정책 $\pi_{\text{ref}}$를 평가할 수 있습니다.

| Rust 객체 | 소스 파일 | 메커니즘 및 역할 | FFI 노출 |
| :--- | :--- | :--- | :--- |
| `WeightSyncResharder` | `runtime/reshard.rs` | Layer 4 `synop_dist::RolloutLearnerResharder::reshard_learner_to_rollout`와 직결되어 샤딩된 학습기 `DTensor`를 호스트 복사 없이 롤아웃 배치(`Shard(0) -> Replicate` 등)로 재분배합니다. | Rust 네이티브 (`synop-dist` 브리지) |
| `NoOpWeightSync` | `runtime/adapters.rs` | 단일 프로세스·오프라인 실행용 무오버헤드 `WeightSyncPort`(`backend_tag: "noop"`). | `synop_rl_noop_weight_sync_{new,free,sync}` |
| `CachedRefPolicy` | `runtime/adapters.rs` | 8종 `SamplePayload`에 사전 부착된 `ref_log_probs`를 직접 읽어 중복 참조 순전파를 제거합니다. | `synop_rl_cached_ref_policy_{new,free,insert_token_sample,len,lookup}` |
| `LoraDisableRef<F>` | `runtime/adapters.rs` | `synop_model::AdapterBank::base_weights()`를 사용해 LoRA/DoRA/Steering이 비활성화된 불변 베이스 `WeightBank`로 0-바이트 참조 로그확률을 계산합니다. | Rust 네이티브 (`synop-model` 어댑터) |
| `LocalServeRollout` | `runtime/adapters.rs` | `synop_serve::ServingEngine::generate_rollout_batch`를 `RolloutBackend`에 연결해 `TokenStreamFrame` 로그확률과 종료 코드를 `TokenRollout`으로 변환합니다. | Rust 네이티브 (`synop-serve` 어댑터) |
| `HotSwapWeightSync` | `runtime/adapters.rs` | `WeightBank::cow_replace`와 `WeightHotSwapCoordinator::push_weight_cutover`/`commit_weight_cutover`(실패 시 자동 롤백)으로 원자적 가중치 핫스왑을 수행합니다. | Rust 네이티브 (`synop-serve` 어댑터) |
| `UnifiedHubRolloutBackend` | `runtime/l45_bridge.rs` | Layer 5 `UnifiedRuntimeHub` 기반 `RolloutBackend`: 샘플마다 $O(1)$ CoW `StateBank` `fork_branch`/`discard_branch`를 수행하고 `role_tag`로 어댑터를 자동 해석하여 `policy_epoch`가 기록된 `AgenticTrajectory`를 반환합니다. | Rust 네이티브 (L4+5 허브 브리지) |
| `UnifiedHubRefPolicy` | `runtime/l45_bridge.rs` | `policy_slot: None`, `role_tag: None`, `metadata["mode"] = "score_ref"`로 허브를 호출해 8종 페이로드 전체에 0-바이트 동결 참조 스코어링을 제공합니다. | Rust 네이티브 (L4+5 허브 브리지) |
| `UnifiedHubWeightSync<F>` | `runtime/l45_bridge.rs` | `UnifiedRuntimeHub::hot_swap_role_policy`를 통해 학습된 `AdapterSlot`을 Layer 4 `AdapterBank`와 Layer 5 `WeightHotSwapCoordinator`에 원자적으로 커밋합니다. | Rust 네이티브 (L4+5 허브 브리지) |
| `SynopPolicyWeightBus` | `runtime/l45_bridge.rs` | 단조 증가 세대 검증(`generation < current` 거부)과 유한성 검사를 수행하는 스레드 안전(`RwLock`) 인프로세스 `WeightSyncPort`입니다. | Rust 네이티브 (인프로세스 버스) |

---

## 3. 공유 RL 수학 커널: 어드밴티지, KL 추정기 및 손실 함수

### 3.1 어드밴티지 및 리턴 추정기 (`crates/synop-framework/src/rl/advantage.rs`)

**검증된 논문**: GAE (Schulman et al., ICLR 2016, `arXiv:1506.02438`), GRPO / DeepSeekMath (Shao et al., 2024, `arXiv:2402.03300`), RLOO (Ahmadian et al., ACL 2024, `arXiv:2402.14740`), Dr. GRPO (Liu et al., 2025, `arXiv:2503.20783`).

| Rust 객체 | 수학적 정의 | 설계 역할 및 FFI 노출 |
| :--- | :--- | :--- |
| `GrpoGroupNormalizer` (`standard()`, `dr_grpo()`) | 그룹 $g$의 보상 $\{r_i\}_{i \in g}$에 대해 **표준 GRPO**(`scale_by_std = true`)는 $\hat{A}_i = \dfrac{r_i - \bar{r}_g}{\sigma_g + \epsilon}$($\epsilon = 10^{-6}$), **Dr. GRPO**(`scale_by_std = false`)는 $\hat{A}_i = r_i - \bar{r}_g$를 계산합니다. | 크리틱 없는 그룹 상대 어드밴티지. Dr. GRPO는 표준편차 나눗셈으로 인한 난이도 편향과 오답 응답 길이 팽창을 제거합니다. FFI: `synop_rl_grpo_advantages`, `synop_rl_grpo_normalizer_{new,compute,free}`. |
| `RlooEstimator` | 그룹 크기 $K \ge 2$일 때(단일 샘플은 `0.0`): $\hat{A}_i = r_i - \dfrac{1}{K - 1} \sum_{j \in g,\, j \neq i} r_j = \dfrac{K}{K - 1}(r_i - \bar{r}_g)$ | 자기 자신을 제외한 기준선으로 소규모 그룹에서 비편향 저분산 추정을 제공합니다. FFI: `synop_rl_rloo_advantages`, `synop_rl_rloo_estimator_{new,compute,free}`. |
| `GaeEstimator` & `GaeOutput` | TD 오차 $\delta_t = r_t + \gamma(1 - d_t)V(s_{t+1}) - V(s_t)$, 역방향 재귀 $\hat{A}_t = \delta_t + \gamma\lambda(1 - d_t)\hat{A}_{t+1}$, 가치 타깃 $R_t = \hat{A}_t + V(s_t)$ (선택적 배치 정규화). | `PpoTrainer`, `EnvPpoTrainer`, `MappoTrainer`, `RoboticsChunkPpoTrainer`의 편향-분산 조절 핵심 추정기입니다. FFI: `synop_rl_gae_advantages`, `synop_rl_gae_estimator_{new,compute,free}`. |
| `monte_carlo_returns` | $G_t = r_t + \gamma(1 - d_t)G_{t+1}$ | 에피소드 할인 누적 리턴. FFI: `synop_rl_monte_carlo_returns`. |
| `n_step_td_targets` | $G_t^{(n)} = \sum_{k=0}^{m-1} \gamma^k r_{t+k} + \mathbf{1}_{\text{non-term}}\, \gamma^m V(s_{t+m})$ | 오프폴리시 DQN/Rainbow/SAC용 $n$-스텝 부트스트랩 TD 타깃. FFI: `synop_rl_n_step_td_targets`. |

### 3.2 KL 추정기 및 마스킹 온폴리시 대리 손실 커널 (`crates/synop-framework/src/rl/losses/policy.rs`)

**검증된 논문**: PPO (`arXiv:1707.06347`), Schulman KL 블로그 (`http://joschu.net/blog/kl-approx.html`), DeepSeekMath (`arXiv:2402.03300`), DeepSeek-R1 (`arXiv:2501.12948`), DAPO (`arXiv:2503.14476`), CISPO / MiniMax-M1 (`arXiv:2506.13585`), GSPO (`arXiv:2507.18071`).

#### `KlEstimator` (`K1`, `K2`, `K3`) 및 `kl_divergence`
$\Delta = \log \pi_{\text{ref}} - \log \pi_\theta$로 둘 때(지수는 수치 안전을 위해 $[-20, 20]$ 클램프):

| 변형 | 추정기 수식 $\widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ | 해석적 기울기 $\frac{\partial \widehat{\mathrm{KL}}}{\partial \log \pi_\theta}$ | 통계적 특성 |
| :--- | :--- | :--- | :--- |
| `KlEstimator::K1` | $-\Delta = \log \pi_\theta - \log \pi_{\text{ref}}$ | $1$ | 비편향이지만 분산이 크고 개별 샘플에서 음수가 될 수 있습니다. |
| `KlEstimator::K2` | $\frac{1}{2}\Delta^2 = \frac{1}{2}(\log \pi_\theta - \log \pi_{\text{ref}})^2$ | $\log \pi_\theta - \log \pi_{\text{ref}}$ | 편향되나 비음수이며 $\pi_\theta \approx \pi_{\text{ref}}$ 근방에서 저분산입니다. |
| `KlEstimator::K3` *(기본값)* | $e^{\Delta} - \Delta - 1 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ | $1 - e^{\Delta}$ | 제어변량으로 비편향성과 비음수성($\ge 0$), 저분산을 동시에 달성합니다. |

#### 마스킹 정책 대리 목적식 (`SurrogateObjective`, `PolicyLossOutput`)
활성 토큰 집합 $\mathcal{M} = \{t : \text{mask}_t \neq 0\}$에 대해서만 손실과 기울기를 계산하고 마스킹된 토큰(`mask[t] == 0`)은 정확히 `0.0` 기울기를 받으며, 비대칭 클리핑 $[1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}]$을 지원합니다(DAPO Clip-Higher 기본값 $\epsilon_{\text{low}} = 0.2, \epsilon_{\text{high}} = 0.28$).

1. **`ppo_clip_loss_masked` / `ppo_clip_loss` / `grpo_loss_masked` / `grpo_loss` (`SurrogateObjective::PpoClip`)**:
   토큰별 중요도비 $\rho_t = \exp(\operatorname{clamp}(\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t), -20, 20))$, $\tilde{\rho}_t = \operatorname{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$에 대해:
   $$\mathcal{L}_{\text{PPO}} = \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}\Bigl[-\min(\rho_t \hat{A}_t, \tilde{\rho}_t \hat{A}_t) + \beta_{\text{kl}}\widehat{\mathrm{KL}}_t - c_{\text{ent}}(-\log \pi_\theta(a_t))\Bigr]$$
   클리핑이 활성화되면 정책 기울기가 `0.0`이 되며, 미클리핑 시 $-\rho_t \hat{A}_t / |\mathcal{M}|$에 엔트로피·KL 도함수를 더합니다.
2. **`cispo_loss_masked` (`SurrogateObjective::Cispo`, MiniMax-M1)**:
   기울기가 차단된(stop-gradient) 중요도 가중치만 클리핑하여 클리핑된 토큰에서도 희귀 분기·성찰 토큰의 학습 기울기를 보존합니다:
   $$\mathcal{L}_{\text{CISPO}} = \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}\Bigl[-\operatorname{sg}(\tilde{\rho}_t)\hat{A}_t \log \pi_\theta(a_t) + \beta_{\text{kl}}\widehat{\mathrm{KL}}_t\Bigr], \qquad \frac{\partial \mathcal{L}_{\text{CISPO}}}{\partial \log \pi_\theta(a_t)} = \frac{1}{|\mathcal{M}|}\Bigl(-\tilde{\rho}_t \hat{A}_t + \beta_{\text{kl}}\frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}\Bigr)$$
3. **`gspo_loss_masked` (`SurrogateObjective::Gspo`, Qwen GSPO)**:
   토큰별 중요도비 대신 활성 토큰 전체의 길이 정규화 기하 평균 시퀀스 중요도비 $s = \exp(\operatorname{clamp}(\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}(\log \pi_\theta - \log \pi_{\text{old}}), -20, 20))$와 시퀀스 평균 어드밴티지 $\hat{A}_{\text{seq}}$에 클리핑을 적용하여 MoE·장문 추론 RL의 분산 폭증을 억제합니다.
4. **`surrogate_policy_loss_masked`**: `PpoClip`, `Cispo`, `Gspo`를 단일 인터페이스로 디스패치합니다.
5. **FFI 노출**: `synop_rl_kl_divergence`, `synop_rl_ppo_clip_loss`, `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

### 3.3 디퓨전·제어·오프라인·오디오·월드모델 RL 손실 커널 (`crates/synop-framework/src/rl/losses/{diffusion_control,multimodal_world}.rs`)

**검증된 논문**: DDPO (`arXiv:2305.13301`), Flow-GRPO (`arXiv:2505.05470`), DanceGRPO (`arXiv:2505.07818`), Double DQN (`arXiv:1509.06461`), SAC (`arXiv:1801.01290`, `arXiv:1812.05905`), TD3 (`arXiv:1802.09477`), CQL (`arXiv:2006.04779`), IQL (`arXiv:2110.06169`), DreamerV3 (`arXiv:2301.04104`).

| 커널 함수 | 정확한 수학적 목적식 및 출력 | 1차 논문 및 FFI 심볼 |
| :--- | :--- | :--- |
| `ddpo_flow_grpo_loss` | 스텝 가중치 $\tilde{w}_t = w_t / \sum_\tau w_\tau$ 기반 디노이징 스텝 클립 대리 손실 $\sum_t \tilde{w}_t [-\min(\rho_t \hat{A}, \tilde{\rho}_t \hat{A}) + \beta_{\text{kl}}\widehat{\mathrm{KL}}_t]$ 및 `log_prob_grads`. | Black et al. (2024); Liu et al. (2025); Xue et al. (2025). FFI: `synop_rl_ddpo_flow_grpo_loss`. |
| `rvq_multi_codebook_grpo_loss` | 텍스트 스트림(`text_weight`)과 $Q$개 RVQ 코드북(`codebook_weights`)에 `grpo_loss`를 가중 결합하여 평탄화된 `[text..., cb0..., cb1...]` 기울기를 반환합니다. | Shao et al. (2024); RVQ 음성 코덱 LM RL. FFI: `synop_rl_rvq_multi_codebook_grpo_loss`. |
| `double_dqn_huber_loss` | IS 가중 Huber(smooth-$L_1$) 벨만 오차 $\frac{1}{N}\sum_i w_i H_\delta(Q(s_i, a_i) - y_i)$ 및 PER 갱신용 `td_errors`. | van Hasselt et al. (AAAI 2016, `1509.06461`). FFI: `synop_rl_double_dqn_huber_loss`. |
| `sac_critic_loss` | IS 가중 벨만 MSE $\frac{1}{2N}\sum_i w_i (Q(s_i, a_i) - y_i)^2$ 및 `td_errors`. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI: `synop_rl_sac_critic_loss`. |
| `sac_actor_loss` | 최대 엔트로피 액터 목적식 $\frac{1}{N}\sum_i (\alpha \log \pi(a_i \mid s_i) - \min(Q_1, Q_2))$. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI: `synop_rl_sac_actor_loss`. |
| `sac_alpha_loss` | 자동 온도 이중 손실 $\mathcal{L}(\log \alpha) = -\log\alpha \cdot \frac{1}{N}\sum_i(\log \pi_i + \bar{\mathcal{H}})$ 및 해석적 기울기 $-\frac{1}{N}\sum_i(\log \pi_i + \bar{\mathcal{H}})$. | Haarnoja et al. (2018, `1812.05905`). FFI: `synop_rl_sac_alpha_loss`. |
| `td3_actor_loss` | 결정론적 정책 기울기 손실 $-\frac{1}{N}\sum_i Q_1(s_i, \mu_\theta(s_i))$. | Fujimoto, van Hoof & Meger (ICML 2018, `1802.09477`). FFI: `synop_rl_td3_actor_loss`. |
| `cql_conservative_penalty` | 오프라인 OOD 행동 과대추정 억제 항 $\alpha_{\text{CQL}}\cdot \frac{1}{N}\sum_i(\operatorname{logsumexp}_a Q(s_i, a) - Q(s_i, a_i^{\text{data}}))$. | Kumar et al. (NeurIPS 2020, `2006.04779`). FFI: `synop_rl_cql_conservative_penalty`. |
| `iql_expectile_loss` | OOD 행동 질의를 제거하는 비대칭 기대분위(expectile) 회귀 $\frac{1}{N}\sum_i |\tau - \mathbf{1}(Q_i - V_i < 0)|(Q_i - V_i)^2$ ($\tau \in (0, 1)$). | Kostrikov, Nair & Levine (ICLR 2022, `2110.06169`). FFI: `synop_rl_iql_expectile_loss`. |
| `dreamer_lambda_returns` | 연속 확률 $\hat{c}_t \in [0, 1]$를 반영한 잠재 상상 $\lambda$-리턴 $R_t^\lambda = \hat{r}_t + \gamma \hat{c}_t ((1-\lambda)V_{t+1} + \lambda R_{t+1}^\lambda)$. | Hafner et al. (DreamerV3, `2301.04104`). FFI: `synop_rl_dreamer_lambda_returns`. |
| `world_dynamics_kl_loss` | Free-bits 균형 동역학 KL $\max(\text{free\_bits},\, \sum_k p_{\text{post},k}(\log p_{\text{post},k} - \log p_{\text{prior},k}))$. | Hafner et al. (DreamerV3, `2301.04104`). FFI: `synop_rl_world_dynamics_kl_loss`. |

*(참고: DreamerV3의 `symlog` / `symexp` 변환은 `synop_math`에 위치하며 C99 FFI에서는 `synop_rl_symlog`, `synop_rl_symexp`로 노출됩니다.)*

---

## 4. 모듈 I: `supervised::` — 지도 미세조정 (라이브 트레이너 1종)

### 트레이너 1 — `SftTrainer` (`crates/synop-framework/src/supervised/{sft,losses}.rs`)

- **논문 인용**: **Ouyang et al. (OpenAI, NeurIPS 2022)** — *Training language models to follow instructions with human feedback* (`arXiv:2203.02155`, Stage 1 지도 미세조정).
- **수학적 목적식 및 정확한 기울기**:
  응답 마스크 $m_t \in \{0, 1\}$(활성 토큰 수 $M = \sum_t m_t > 0$)에 대해:
  $$\mathcal{L}_{\text{SFT}} = -\frac{1}{M}\sum_t m_t \log \pi_\theta(y_t \mid x, y_{<t}), \qquad \frac{\partial \mathcal{L}_{\text{SFT}}}{\partial \ell_t} = \begin{cases} -1/M & m_t = 1 \\ 0 & m_t = 0 \end{cases}$$
- **객체별 상세**:
  - `sft_masked_ce_loss`: 응답 토큰 전용 교차 엔트로피와 정확한 기울기를 계산하고 활성 토큰 0개 및 비유한 입력을 즉시 차단합니다.
  - `SftConfig`: `TrainConfig`와 `completion_only: bool`(기본값 `true`)을 보관합니다.
  - `SftTrainer<P: PolicyBackend>`: `train_step(&[SftSample])`과 `train_batches`를 통해 `sft/loss`, `sft/perplexity`, `sft/active_tokens`, `train/grad_norm` 및 주기적 `CheckpointPort` 저장을 관리합니다.
- **`supervised::` 배치 이유**: 보상·선호쌍·교사 분포·중요도비 없이 정답 시퀀스의 순수 최대우도추정만 수행합니다.
- **FFI 노출**: `synop_rl_sft_masked_ce_loss`, `synop_rl_sft_trainer_{new,step,free}` (`SynopSftTrainerHandle`, `SynopRlSftConfig`).

---

## 5. 모듈 II: `alignment::` — 오프라인 선호 정렬 및 보상 모델링 (라이브 트레이너 4종)

### 공유 정렬 손실 커널 (`crates/synop-framework/src/alignment/losses.rs`)

1. **`dpo_loss` (`DpoLossKind`, `PreferenceLossOutput`)**:
   암묵적 로그비 마진 $h_i = (\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))$에 대해 4종을 지원합니다:
   - **`DpoLossKind::Sigmoid`** (**Rafailov et al., NeurIPS 2023**, `arXiv:2305.18290`): $-\log \sigma(\beta h_i)$.
   - **`DpoLossKind::Cdpo { label_smoothing }`** (**Mitchell, 2023**, `https://ericmitchell.ai/cdpo.pdf`): 라벨 노이즈 $\epsilon \in [0, 0.49]$ 하의 보수적 DPO $-(1-\epsilon)\log\sigma(\beta h_i) - \epsilon \log\sigma(-\beta h_i)$.
   - **`DpoLossKind::Ipo`** (**Azar et al., AISTATS 2024**, `arXiv:2310.12036`): 결정론적 선호 과적합을 방지하는 제곱 오차 $(h_i - \frac{1}{2\beta})^2$.
   - **`DpoLossKind::SimPo { gamma }`** (**Meng, Xia & Chen, NeurIPS 2024**, `arXiv:2405.14734`): 참조 모델 없는 길이 정규화 마진 $-\log\sigma(\beta(\bar{\ell}_w - \bar{\ell}_l) - \gamma)$.
2. **`orpo_loss`** (**Hong, Lee & Thorne, EMNLP 2024**, `arXiv:2403.07691`):
   단일 단계 SFT + 로그 오즈비 페널티 $-\bar{\ell}_w - \lambda \log \sigma(\operatorname{log\_odds}(\bar{\ell}_w) - \operatorname{log\_odds}(\bar{\ell}_l))$과 $\frac{d\,\operatorname{log\_odds}(\bar{\ell})}{d\bar{\ell}} = \frac{1}{1 - e^{\bar{\ell}}}$ 연쇄 법칙 기울기.
3. **`kto_loss`** (**Ethayarajh et al., ICML 2024**, `arXiv:2402.01306`):
   전망 이론 기반 비쌍 이진 피드백 손실 $\frac{1}{N}\sum_i w_i(1 - \sigma(s_i \beta(\Delta_i - z_0)))$ ($z_0 = \max(0, \operatorname{mean}(\log \pi_\theta - \log \pi_{\text{ref}}))$).
4. **`bradley_terry_reward_loss`** (**Bradley & Terry, 1952**, `DOI: 10.1093/biomet/39.3-4.324`; **Ouyang et al., 2022**, `arXiv:2203.02155`): $-\frac{1}{N}\sum_i \log\sigma(r_w^{(i)} - r_l^{(i)} - m)$.
5. **`diffusion_dpo_loss`** (**Wallace et al., CVPR 2024**, `arXiv:2311.12908`):
   ELBO 기반 속도/노이즈 MSE 선호 마진 $m = -\frac{\beta}{2}[(\operatorname{MSE}_w - \operatorname{MSE}_w^{\text{ref}}) - (\operatorname{MSE}_l - \operatorname{MSE}_l^{\text{ref}})]$, $\mathcal{L} = -\log\sigma(m)$ 및 정확한 원소별 기울기 `(grad_w, grad_l)`.

### 트레이너 2 — `DpoTrainer` (`crates/synop-framework/src/alignment/dpo.rs`)
- **논문 인용**: DPO (`arXiv:2305.18290`), IPO (`arXiv:2310.12036`), cDPO (`ericmitchell.ai/cdpo.pdf`), SimPO (`arXiv:2405.14734`), ORPO (`arXiv:2403.07691`), KTO (`arXiv:2402.01306`).
- **객체별 상세**: `PreferenceAlgorithm`(`Dpo(DpoLossKind)`, `Orpo { lambda }`, `Kto { desirable_weight, undesirable_weight }`), `DpoConfig`(SimPO·ORPO 시 `length_normalize` 자동 강제), `DpoTrainer<P>`(`train_step` 쌍별 학습, `train_kto_step` 비쌍 KTO 학습).
- **`alignment::` 배치 이유**: 정적 오프라인 선호 데이터셋에 대한 직접 정책 최적화로, 온라인 롤아웃 탐색이나 가치 함수 부트스트래핑을 수행하지 않습니다.
- **FFI 노출**: `synop_rl_dpo_loss`, `synop_rl_kto_loss`, `synop_rl_orpo_loss`, `synop_rl_dpo_trainer_{new,step,kto_step,free}` (`SynopDpoTrainerHandle`, `SynopRlDpoConfig`).

### 트레이너 3 — `RewardTrainer` (`crates/synop-framework/src/alignment/reward.rs`)
- **논문 인용**: Bradley & Terry (1952, `DOI: 10.1093/biomet/39.3-4.324`); InstructGPT RM (`arXiv:2203.02155`).
- **객체별 상세**: `RewardConfig`(`train`, `margin`), `RewardTrainer<P>`(`compute_values`의 최종 스칼라 점수를 우선 사용하고 미구현 시 `compute_log_probs` 평균으로 폴백하여 `bradley_terry_reward_loss` 최적화).
- **`alignment::` 배치 이유**: 후속 RL 트레이너에 공급할 정적 보상 스코어러를 쌍별 선호 데이터로 학습합니다.
- **FFI 노출**: `synop_rl_bradley_terry_reward_loss`, `synop_rl_reward_trainer_{new,step,free}` (`SynopRewardTrainerHandle`, `SynopRlRewardConfig`).

### 트레이너 4 — `DiffusionDpoTrainer` (`crates/synop-framework/src/alignment/diffusion_dpo.rs`)
- **논문 인용**: **Wallace et al. (CVPR 2024)** — *Diffusion Model Alignment Using Direct Preference Optimization* (`arXiv:2311.12908`).
- **객체별 상세**: `DiffusionDpoConfig`(`train`, `beta` 기본 `100.0`), `DiffusionDpoTrainer<P>`(이미지 `T=1` 및 비디오 `T>1` `PreferencePair<DenoisingTrajectory>`에 `diffusion_dpo_loss` 적용).
- **`alignment::` 배치 이유**: 오프라인 선호 쌍 기반 디노이징 MSE 마진 정렬로 SDE 탐색이 없습니다.
- **FFI 노출**: `synop_rl_diffusion_dpo_loss`, `synop_rl_diffusion_dpo_trainer_{new,step,free}` (`SynopDiffusionDpoTrainerHandle`, `SynopRlDiffusionDpoConfig`).

### 트레이너 5 — `AudioLmDpoTrainer` (`crates/synop-framework/src/alignment/audio_dpo.rs`)
- **논문 인용**: **Zhang et al. (Fudan University, NeurIPS 2024)** — *SpeechAlign: Aligning Speech Generation to Human Preferences* (`arXiv:2404.05600`).
- **객체별 상세**: `AudioLmDpoConfig`(`beta`, `loss_kind`, `text_weight`, `codebook_weights` 기본 `[1.0, 0.5, 0.25, 0.25]`, `length_normalize`), `AudioLmDpoTrainer<P>`(텍스트 + 다중 RVQ 코드북 로그확률을 가중 스칼라로 축약해 `dpo_loss` 적용 후 코드북별 연쇄 법칙 계수로 역전파).
- **`alignment::` 배치 이유**: 쌍별 음성/코덱 선호 데이터에 대한 정적 선호 최적화입니다.
- **FFI 노출**: `synop_rl_audio_lm_dpo_trainer_{new,step,free}` (`SynopAudioLmDpoTrainerHandle`, `SynopRlAudioLmDpoConfig`).

---

## 6. 모듈 III: `distill::` — 지식·깊이·디퓨전/플로우·비디오/월드·오디오·직접보상 증류 (라이브 트레이너 11종)

### 공유 증류 손실 커널 (`crates/synop-framework/src/distill/losses.rs`)

| 커널 / 타입 | 수학적 목적식 및 해석적 기울기 | 1차 논문 및 FFI 심볼 |
| :--- | :--- | :--- |
| `OpdDivergenceKind` & `OpdLossOutput` | 4종 발산(`ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`). | Agarwal (2024); Gu (2024); Ko (2024). |
| `opd_divergence_loss` | RPC 경계에서 전체 어휘 로짓 없이 샘플링된 스칼라 로그확률만으로 계산하는 비음수 K3 역-KL, 중요도 가중 순-KL, 로그공간 혼합 JSD, Skew-KL 커널. | 상동. FFI: `synop_rl_opd_divergence_loss`, `synop_rl_opd_divergence_loss_ex`. |
| `opd_hybrid_advantage` | 밀집 교사 로그비와 희소 RL 어드밴티지 결합 $A_t = w_{\text{rl}} A_{\text{rl}} + w_{\text{opd}} \operatorname{clamp}(\log \pi_T - \log \pi_S, -10, 10)$. | 하이브리드 OPD + RLVR. FFI: `synop_rl_opd_hybrid_advantage`. |
| `dmd_score_matching_grad` | 정규화 DMD 스코어 차 기울기 $w_t(s_{\text{fake}} - s_{\text{real}}) / (D \cdot \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4}))$. | Yin et al. (`2311.18828`, `2405.14867`). FFI: `synop_rl_dmd_score_matching_grad`. |
| `fake_score_denoising_loss` | 온라인 가짜 스코어 크리틱 디노이징 MSE $w \cdot \frac{1}{D}\|s_{\text{fake}} - x_{\text{target}}\|_2^2$. | DMD / DMD2. FFI: `synop_rl_fake_score_denoising_loss`. |
| `dmd2_gan_critic_loss` / `dmd2_gan_generator_loss` | 비포화 GAN 판별기/생성기 손실($-\log\sigma(d_{\text{real}}) - \log\sigma(-d_{\text{fake}})$, $-\log\sigma(d_{\text{fake}})$). | DMD2 (`2405.14867`). FFI: `synop_rl_dmd2_gan_critic_loss`, `synop_rl_dmd2_gan_generator_loss`. |
| `dmd_regression_anchor_loss` | 교사 ODE 회귀 앵커 손실 $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$. | DMD (`2311.18828`). FFI: `synop_rl_dmd_regression_anchor_loss`. |
| `scm_consistency_loss` | Pseudo-Huber 연속시간 일관성 손실 $\frac{w}{D}\sum_i (\sqrt{(y_i - \hat{y}_i)^2 + c^2} - c)$. | Lu & Song (`2410.11081`). FFI: `synop_rl_scm_consistency_loss`. |
| `refl_direct_reward_loss` | $-w_r R(\hat{x}) + \frac{w_a}{D}\|\hat{x} - \hat{x}_{\text{anchor}}\|_2^2$ 및 앵커 MSE 기울기. | Xu (2023); Clark (2024). FFI: `synop_rl_refl_direct_reward_loss`. |
| `video_temporal_consistency_loss` | 1차 프레임 이동 평활도 + 2차 깜빡임(flicker) 페널티 $w_1 \operatorname{mean}\|z_{t+1}-z_t\|^2 + w_2 \operatorname{mean}\|z_{t+1}-2z_t+z_{t-1}\|^2$. | 비디오 증류 및 RL 셰이핑. FFI: `synop_rl_video_temporal_consistency_loss`. |
| `audio_text_alignment_loss` | 듀플렉스 정렬 구간의 토큰당 오디오 프레임 비율 이탈에 대한 이차 페널티. | 듀플렉스 Speech LM. FFI: `synop_rl_audio_text_alignment_loss`. |

### 트레이너 6 — `OpdTrainer` (`crates/synop-framework/src/distill/opd.rs`)
- **논문 인용**: GKD (**Agarwal et al., ICLR 2024**, `arXiv:2306.13649`), MiniLLM (**Gu et al., ICLR 2024**, `arXiv:2306.08543`), DistiLLM (**Ko et al., ICML 2024**, `arXiv:2402.03898`).
- **목적식 및 객체**: 학생이 자체 생성한 온폴리시 롤아웃에 `TeacherPolicy`의 밀집 로그확률을 받아 `opd_divergence_loss`를 최소화하며, `rl_weight > 0`일 때 `opd_hybrid_advantage`와 `grpo_loss`로 하이브리드 OPD+RLVR을 결합합니다. 객체: `OpdConfig`, `OpdTrainer<P>`.
- **FFI 노출**: `synop_rl_opd_trainer_{new,step,free}` (`SynopOpdTrainerHandle`, `SynopRlOpdConfig`).

### 트레이너 7 — `DepthDistillationTrainer` (`crates/synop-framework/src/distill/depth_distillation.rs`)
- **논문 인용**: **Hinton, Vinyals & Dean (2015)** (`arXiv:1503.02531`); **Elhoushi et al. (Meta FAIR, ACL 2024, LayerSkip)** (`arXiv:2404.16710`); **Geiping et al. (2025, Recurrent Depth)** (`arXiv:2502.05171`); **Leviathan, Kalman & Matias (ICML 2023, Speculative Decoding)** (`arXiv:2211.17192`).
- **수학적 목적식 및 객체**: 루프 깊이 $k$의 학생 로짓 $z_S$를 더 깊은 교사 로짓 $z_T$(`DepthDistillationMode::Ladder`는 $k+1$, `TopTeacher`는 $K_{\max}$)에 온도 $T$로 증류합니다:
  $$\mathcal{L} = w_{\text{kl}}\,T^2 D\!\left(p_T^{(T)}, p_S^{(T)}\right) + w_{\text{ce}}\left(-\log p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  4종 발산 전체의 전체 어휘 해석적 기울기 `d_student_logits`와 함께 `loop_draft`용 이론적 1-토큰 자기추측 수락 확률 $\alpha_{\text{accept}} = \sum_v \min(p_T^{(1)}(v), p_S^{(1)}(v)) = 1 - \frac{1}{2}\|p_T^{(1)} - p_S^{(1)}\|_1$을 정확히 산출합니다. 객체: `DepthDistillationMode`, `DepthDistillationConfig`, `DepthDistillationStepOutput`, `DepthDistillationBatchReport`, `depth_ladder_schedule`, `depth_distillation_step`, `DepthDistillationTrainer`(`step_multi_depth`).
- **FFI 노출**: `synop_distill_depth_step` (`SynopDepthDistillationResult`).

### 트레이너 8 — `DmdTrainer` (`crates/synop-framework/src/distill/dmd.rs`)
- **논문 인용**: DMD (**Yin et al., CVPR 2024**, `arXiv:2311.18828`), DMD2 (**Yin et al., NeurIPS 2024**, `arXiv:2405.14867`), Rectified Flow (`arXiv:2209.03003`).
- **목적식 및 객체**: 이중 시간척도 DMD2 루프—학생 생성기 출력 $x_{\text{fake}}$를 선형 보간 $(1-t)x_{\text{fake}} + t\epsilon$으로 재노이징 → `fake_score_steps_per_gen_step`회 온라인 가짜 스코어 크리틱 갱신 → 선택적 DMD2 GAN 판별기 갱신 → `dmd_score_matching_grad` + 선택적 ODE 회귀 앵커로 생성기 갱신. 객체: `DmdBatchItem`, `DmdConfig`, `DmdTrainer<G, S>`.
- **FFI 노출**: `synop_rl_dmd_trainer_{new,step,free}` (`SynopDmdTrainerHandle`, `SynopRlDmdConfig`) 및 DMD/DMD2 손실 커널 5종.

### 트레이너 9 — `ScmTrainer` (`crates/synop-framework/src/distill/scm.rs`)
- **논문 인용**: **Lu & Song (OpenAI, ICLR 2025)** — *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (`arXiv:2410.11081`, sCM / TrigFlow).
- **목적식 및 객체**: TrigFlow 구면 보간 $x_t = \cos(\frac{\pi}{2}t)x_0 + \sin(\frac{\pi}{2}t)\epsilon$ 위에서 $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \operatorname{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ 자기일관성을 선형 탄젠트 워밍업 가중치와 Pseudo-Huber `scm_consistency_loss`로 학습합니다. 객체: `ScmBatchItem`, `ScmConfig`, `ScmTrainer<G>`.
- **FFI 노출**: `synop_rl_scm_consistency_loss`, `synop_rl_scm_trainer_{new,step,free}` (`SynopScmTrainerHandle`, `SynopRlScmConfig`).

### 트레이너 10 — `MeanFlowTrainer` (`crates/synop-framework/src/distill/mean_flow.rs`)
- **논문 인용**: **Geng et al. (CMU / MIT, NeurIPS 2025)** — *Mean Flows for One-step Generative Modeling* (`arXiv:2505.13447`).
- **목적식 및 객체**: 구간 $[r, t] \subseteq [0, 1]$에서 평균 속도 항등식 타깃 $u_{\text{tgt}} = \operatorname{sg}(v_t - (t-r)\mathrm{JVP}(\frac{du}{dt}))$과 적응형 $p$-노름 가중치 $w = \operatorname{sg}((\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2 + c)^{-p})$로 $\mathcal{L} = w \cdot \operatorname{MSE}$ 및 정확한 원시 퍼텐셜 `effective_potential_loss` $\Phi_p$와 1-NFE 잔차를 계산합니다. 객체: `MeanFlowConfig`, `MeanFlowStepOutput`, `mean_flow_step`, `mean_flow_fixed_weight_surrogate`, `MeanFlowTrainer`(`step_mean_flow`).
- **FFI 노출**: `synop_mean_flow_step` (`SynopMeanFlowResult`).

### 트레이너 11 — `ShortcutScfmTrainer` (`crates/synop-framework/src/distill/shortcut_scfm.rs`)
- **논문 인용**: **Frans et al. (UC Berkeley, ICLR 2025)** — *One Step Diffusion via Shortcut Models* (`arXiv:2410.12557`); **Yang et al. (2024)** — *Consistency Flow Matching* (`arXiv:2407.02398`); **Lipman et al. (ICLR 2023)** (`arXiv:2210.02747`).
- **목적식 및 객체**: 오일러 중점 $x_{t+d} = x_t + d s_1$ (`shortcut_midpoint_state`)과 이진 분할 스텝 크기(`shortcut_step_sizes`)로 $s_{\text{tgt}} = \frac{1}{2}(s_1 + s_2)$ 자기일관성 손실, $d=0$ 플로우 매칭 앵커 손실, $4d^2$ 스케일 누적 변위 손실을 결합합니다. 객체: `ShortcutScfmConfig`, `ShortcutScfmStepOutput`, `shortcut_midpoint_state`, `cumulative_velocity_from_steps`, `shortcut_step_sizes`, `shortcut_scfm_step`, `ShortcutScfmTrainer`(`step_shortcut`).
- **FFI 노출**: `synop_shortcut_scfm_step` (`SynopShortcutScfmResult`).

### 트레이너 12 — `AudioLmOpdTrainer` (`crates/synop-framework/src/distill/audio_opd.rs`)
- **논문 인용**: GKD (`arXiv:2306.13649`), MiniLLM (`arXiv:2306.08543`).
- **목적식 및 객체**: `AudioLmOpdMode::SpeechToSpeech`(전체 오디오 교사로부터 텍스트 + 모든 RVQ 코드북 증류)와 `TextTeacherToAudioStudent`(텍스트 전용 LLM 교사로 텍스트/의미 채널을 증류하고 동결 음향 `ReferencePolicy` 역-KL로 코드북 `1..Q-1`의 화자·음색을 보존하는 교차 모달 OPD)를 지원합니다. 객체: `AudioLmOpdMode`, `AudioLmOpdConfig`, `AudioLmOpdTrainer<P>`.
- **FFI 노출**: `synop_rl_audio_lm_opd_trainer_{new,step,free}` (`SynopAudioLmOpdTrainerHandle`, `SynopRlAudioLmOpdConfig`).

### 트레이너 13 — `OfflineStreamingConsistencyTrainer` (`crates/synop-framework/src/distill/asr_consistency.rs`)
- **논문 인용**: **Yu et al. (Google, ICLR 2021)** — *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling* (`arXiv:2010.06030`).
- **목적식 및 객체**: 전체 문맥 오프라인 ASR 교사 프레임 로짓을 저지연 스트리밍 청크 학생 로짓으로 온도 스케일 발산($T^2 D(p_T^{(T)}, p_S^{(T)})$) + 선택적 프레임 CE/CTC 손실로 증류하며, 전체 `top1_agreement`와 `blank_token_id` 제외 `non_blank_top1_agreement`를 추적합니다. 객체: `AsrConsistencyConfig`, `AsrConsistencyStepOutput`, `asr_consistency_sequence_step`, `asr_consistency_frame_step`, `OfflineStreamingConsistencyTrainer`(`step_sequence`, `step_frame`).
- **FFI 노출**: `synop-framework::distill`의 Rust 네이티브 트레이너입니다.

### 트레이너 14 — `SelfForcingVideoTrainer` (`crates/synop-framework/src/distill/self_forcing.rs`)
- **논문 인용**: **Huang et al. (Adobe Research / UT Austin, NeurIPS 2025)** — *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* (`arXiv:2506.08009`); **Chen et al. (MIT, NeurIPS 2024, Diffusion Forcing)** (`arXiv:2407.01392`).
- **목적식 및 객체**: 학생이 **직접 생성한 이전 청크**를 문맥(`build_causal_cond`)으로 이어 받아 $K$개 인과 청크를 자기롤아웃함으로써 노출 편향을 제거하고, 온라인 가짜 스코어 크리틱 갱신, 말단 청크 기울기 절단(`grad_horizon_chunks`)을 지원하는 인과 DMD 스코어 매칭, 그리고 청크 경계 연속성 기울기를 적용합니다. 객체: `SelfForcingVideoItem`, `SelfForcingConfig`, `SelfForcingVideoTrainer<G, S>`.
- **FFI 노출**: `synop_rl_self_forcing_video_trainer_{new,step,free}` (`SynopSelfForcingVideoTrainerHandle`, `SynopRlSelfForcingConfig`).

### 트레이너 15 — `CausVidWorldDistillTrainer` (`crates/synop-framework/src/distill/causvid.rs`)
- **논문 인용**: **Yin et al. (MIT / Adobe, CVPR 2025)** — *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (`arXiv:2412.07772`, CausVid); **Huang et al. (2025)** — *Vid2World: Crafting Video Diffusion Models to Interactive World Models* (`arXiv:2505.14357`).
- **목적식 및 객체**: 양방향 비디오 디퓨전 교사를 인과 행동 조건부 월드모델 학생으로 증류합니다. 프레임별 가중치 $w_f$ 아래 (1) 스코어 매칭 / DMD 시프트 $s_{\text{eff}, f} = s_{\text{teach}, f} - w_{\text{dmd}}(s_{\text{fake}, f} - s_{\text{teach}, f})/\text{norm}_f$ 손실과 (2) 행동 가이던스 일관성 손실(`ActionGuidanceScores`: $\|(s_{\text{stud}} - s_{\text{stud,uncond}}) - \gamma_a(s_{\text{teach}} - s_{\text{teach,uncond}})\|_2^2/D$) 및 정확한 기울기 `(d_student_score, d_student_uncond_score)`를 계산합니다. 객체: `CausVidConfig`, `ActionGuidanceScores<'a>`, `CausVidStepOutput`, `causvid_world_distill_step`, `CausVidWorldDistillTrainer`(`step_world_distill`).
- **FFI 노출**: `synop-framework::distill`의 Rust 네이티브 트레이너입니다.

### 트레이너 16 — `ReflTrainer` (`crates/synop-framework/src/distill/refl.rs`)
- **논문 인용**: **Xu et al. (NeurIPS 2023, ImageReward / ReFL)** (`arXiv:2304.05977`); **Clark et al. (Google DeepMind, ICLR 2024, DRaFT)** (`arXiv:2309.17400`).
- **목적식 및 객체**: `DifferentiableReward::score_and_grad`로 마지막 `trunc_backprop_steps` 스텝(DRaFT-$K$)의 보상 기울기 $-w_r \nabla_{\hat{v}} R$를 직접 역전파하고 `refl_direct_reward_loss`의 사전학습 앵커 MSE 기울기와 합산합니다. 객체: `DifferentiableReward`, `ReflConfig`, `ReflTrainer<P>`.
- **`distill::` 배치 이유**: 확률적 RL 우도비 추정 없이 미분 가능 보상 함수의 해석적 기울기와 앵커 회귀로 직접 최적화하기 때문입니다.
- **FFI 노출**: `synop_rl_refl_direct_reward_loss`, `synop_rl_refl_trainer_{new,step,free}` (`SynopReflTrainerHandle`, `SynopRlReflConfig`).

---

## 7. 모듈 IV: `rl::` — 순수 강화학습 (8개 도메인, 라이브 트레이너 15종)

### 7.1 LLM 온폴리시 PG, 에이전틱 RLVR 및 Cascade RL (4종)

#### 트레이너 17 — `PpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/ppo.rs`)
- **논문 인용**: PPO (`arXiv:1707.06347`), GAE (`arXiv:1506.02438`), InstructGPT (`arXiv:2203.02155`).
- **동작 및 객체**: 토큰별 KL 보상 셰이핑 $r_t = -\beta_{\text{kl}}\widehat{\mathrm{KL}}_t + \mathbf{1}_{t=T-1} R_{\text{seq}}$, 정규화 `GaeEstimator`, `ppo_epochs`회 `ppo_clip_loss` + 가치 MSE 회귀를 수행합니다. 객체: `PpoConfig`, `PpoTrainer<P>`.
- **FFI 노출**: `synop_rl_ppo_trainer_{new,step,free}` (`SynopPpoTrainerHandle`, `SynopRlPpoConfig`).

#### 트레이너 18 — `GrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/grpo.rs`)
- **논문 인용**: DeepSeekMath (`arXiv:2402.03300`), DeepSeek-R1 (`arXiv:2501.12948`), Dr. GRPO (`arXiv:2503.20783`), DAPO (`arXiv:2503.14476`), RLOO (`arXiv:2402.14740`), CISPO (`arXiv:2506.13585`), GSPO (`arXiv:2507.18071`).
- **동작 및 객체**: 프롬프트당 `group_size` 롤아웃 생성, 선택적 DAPO 동적 샘플링(`drop_zero_std_groups`, $\sigma_g < 10^{-6}$ 그룹 제외), `GrpoAdvantageKind::{StandardGrpo, DrGrpo, Rloo}`, `surrogate_policy_loss_masked`(`PpoClip`/`Cispo`/`Gspo`)를 지원하며 `Tokens`, `Agentic`, `Denoising`, `Video`, `AudioLm` 페이로드를 통일 처리합니다. 객체: `GrpoAdvantageKind`, `GrpoConfig`, `GrpoTrainer<P>`.
- **FFI 노출**: `synop_rl_grpo_trainer_{new,step,free}` (`SynopGrpoTrainerHandle`, `SynopRlGrpoConfig`) 및 `grpo/cispo/gspo` 손실 커널.

#### 트레이너 19 — `AgenticGrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/agentic_grpo.rs`)
- **논문 인용**: **Jin et al. (2025, Search-R1)** (`arXiv:2503.09516`), **Feng et al. (2025, ReTool)** (`arXiv:2504.11536`), DAPO (`arXiv:2503.14476`), CISPO (`arXiv:2506.13585`), GSPO (`arXiv:2507.18071`).
- **동작 및 객체**: 멀티턴 도구 호출·역할 그래프 궤적(`AgenticTrajectory`)에 대해 (1) 비동기 롤아웃 지연 가드(`max_policy_lag`), (2) `<tool_response>` 토큰(`loss_mask[t] == 0`)의 엄격한 0-기울기 마스킹, (3) 턴별 역방향 할인 과정 보상 $G_k^{\text{turn}} = r_k^{\text{turn}} + \gamma_{\text{turn}} G_{k+1}^{\text{turn}}$과 최종 그룹 결과 어드밴티지의 계층적 신용 할당 $\hat{A}_{k,t} = \hat{A}_{\text{outcome}} + w_{\text{turn}} G_k^{\text{turn}}$, (4) DAPO Clip-Higher(`0.2 / 0.28`) 및 `PpoClip`/`Cispo`/`Gspo` 선택을 제공합니다. 객체: `AgenticGrpoConfig`, `AgenticGrpoTrainer<P>`.
- **FFI 노출**: Rust 네이티브 상태형 트레이너이며, 하부 마스킹 커널(`synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`)이 C99 FFI로 노출됩니다.

#### 트레이너 20 — `CascadeRlOrchestrator` (`crates/synop-framework/src/rl/trainers/llm/cascade_rl.rs`)
- **논문 인용**: **Wang et al. (Shanghai AI Laboratory, 2025)** — *InternVL3.5* (`arXiv:2508.18265`, Cascade RL).
- **동작 및 객체**: 누적 KL 예산 $B_{\text{total}}$ 아래 2단계 커리큘럼을 오케스트레이션합니다: Stage 1(`OfflinePreference`, `dpo_loss`)에서 선호 마진과 KL 소진량을 추적하고 `CascadeTransitionPolicy::{Either, Both}` 조건(`min_offline_steps`, `target_margin`, `max_offline_steps`, 오프라인 KL 상한) 도달 시 `CascadeKlHandoff` 영수증을 발급하여 잔여 예산 $B_{\text{on}}$과 보정된 $\beta_{\text{on}}$을 Stage 2(`OnlineGrpo`, `grpo_loss_masked` + 잔여 예산 $50\%$ 미만 시 적응형 $\beta$ 상향)로 인계합니다. 객체: `CascadeRlStage`, `CascadeTransitionPolicy`, `CascadeRlConfig`, `CascadeKlHandoff`, `CascadeOfflineStepOutput`, `CascadeOnlineStepOutput`, `CascadeRlTelemetry`, `CascadeRlOrchestrator`.
- **FFI 노출**: FFI 노출 `dpo_loss` 및 `grpo_loss_ex` 위의 Rust 네이티브 오케스트레이터입니다.

### 7.2 이미지·비디오 디퓨전 및 플로우 RL (2종)

#### 트레이너 21 — `FlowGrpoTrainer` 및 GRPO-Guard (`crates/synop-framework/src/rl/trainers/diffusion/flow_grpo.rs`)
- **논문 인용**: DDPO (**Black et al., ICLR 2024**, `arXiv:2305.13301`), Flow-GRPO (**Liu et al., NeurIPS 2025**, `arXiv:2505.05470`), DanceGRPO (**Xue et al., 2025**, `arXiv:2505.07818`), GRPO-Guard (**Wang et al., 2025**, `arXiv:2510.22319`).
- **동작 및 객체**: 5D `[B, T, C, H, W]` `DenoisingTrajectory`에 `ddpo_flow_grpo_loss`와 비디오 초기 스텝 가중치(`video_early_step_boost`)를 적용합니다. `with_grpo_guard(GrpoGuardConfig)` 활성화 시 그룹 내 타임스텝별 로그비 표준편차 $\sigma_t = \sqrt{\operatorname{Var}_g(\delta_t) + \epsilon_v}$로 스케일 $s_t = \max(1, \sigma_t/\sigma_{\text{target}})$을 계산해 규제 중요도비 $\tilde{r}_i = \operatorname{clip}(\exp(\delta_i / s_t), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$와 연쇄 법칙 기울기 스케일 $1/s_t$를 적용하여 암묵적 과최적화를 차단합니다. 객체: `GrpoGuardConfig`, `GrpoGuardRatioOutput`, `grpo_guard_regulated_ratio`, `FlowGrpoConfig`, `FlowGrpoTrainer<P>`.
- **FFI 노출**: `synop_grpo_guard_regulated_ratio` (`SynopGrpoGuardConfig`, `SynopGrpoGuardResult`), `synop_rl_ddpo_flow_grpo_loss`, `synop_rl_flow_grpo_trainer_{new,step,free}` (`SynopFlowGrpoTrainerHandle`, `SynopRlFlowGrpoConfig`).

#### 트레이너 22 — `VideoGrpoTrainer` (`crates/synop-framework/src/rl/trainers/video/video_grpo.rs`)
- **논문 인용**: DanceGRPO (`arXiv:2505.07818`), Diffusion Forcing (`arXiv:2407.01392`).
- **동작 및 객체**: `VideoTrajectory`에 대해 1차 이동 평활도 및 2차 깜빡임 페널티를 차감한 보상 $r_{\text{shaped}} = r_{\text{raw}} - \mathcal{L}_{\text{temp}}$으로 그룹 어드밴티지를 계산하고 초기 인과 청크 가중치(`early_chunk_weight`)와 `ddpo_flow_grpo_loss`로 갱신합니다. 객체: `VideoGrpoConfig`, `VideoGrpoTrainer<P>`.
- **FFI 노출**: `synop_rl_video_grpo_trainer_{new,step,free}` (`SynopVideoGrpoTrainerHandle`, `SynopRlVideoGrpoConfig`).

### 7.3 오디오 언어 모델 RL (1종)

#### 트레이너 23 — `AudioLmGrpoTrainer` (`crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`)
- **논문 인용**: DeepSeekMath (`arXiv:2402.03300`), SpeechAlign (`arXiv:2404.05600`).
- **동작 및 객체**: `audio_text_alignment_loss`로 듀플렉스 발화 속도 이탈을 페널티 셰이핑하고 `rvq_multi_codebook_grpo_loss`로 텍스트와 RVQ 코드북별 가중치 정책 갱신을 수행합니다. 검증 가능 ASR/TTS RLVR용 정확한 레벤슈타인 단어 편집 거리 보상 `negative_wer_reward`($-\mathrm{edit\_dist}(R, H)/\max(|R|, 1) \in (-\infty, 0]$)를 함께 제공합니다. 객체: `AudioLmGrpoConfig`, `negative_wer_reward`, `AudioLmGrpoTrainer<P>`.
- **FFI 노출**: `synop_negative_wer_reward`, `synop_rl_rvq_multi_codebook_grpo_loss`, `synop_rl_audio_text_alignment_loss`, `synop_rl_audio_lm_grpo_trainer_{new,step,free}` (`SynopAudioLmGrpoTrainerHandle`, `SynopRlAudioLmGrpoConfig`).

### 7.4 범용 온/오프폴리시 제어 RL (3종)

#### 트레이너 24 — `EnvPpoTrainer` (`crates/synop-framework/src/rl/trainers/control/env_ppo.rs`)
- **논문 인용**: PPO (`arXiv:1707.06347`), GAE (`arXiv:1506.02438`).
- **동작 및 객체**: `VecEnv`에서 `rollout_steps * num_envs` 전이를 수집하고 비종료 말단 가치 $V(s_T)$로 환경별 GAE를 계산한 뒤 `ControlActorCritic`에 `ppo_epochs`회 클립 PPO + 가치 MSE 갱신을 수행합니다. 객체: `ActorCriticAction`, `ActorCriticEval`, `ControlActorCritic`, `EnvPpoConfig`, `EnvPpoTrainer<A, E>`.
- **FFI 노출**: `synop_rl_env_ppo_trainer_{new,step,free}` (`SynopEnvPpoTrainerHandle`, `SynopRlEnvPpoConfig`).

#### 트레이너 25 — `SacTrainer` (`crates/synop-framework/src/rl/trainers/control/sac.rs`)
- **논문 인용**: SAC (**Haarnoja et al., ICML 2018**, `arXiv:1801.01290`; **2018 자동 온도**, `arXiv:1812.05905`), TD3 트윈 Q (`arXiv:1802.09477`), PER (`arXiv:1511.05952`).
- **동작 및 객체**: 트윈 타깃 Q 소프트 벨만 타깃 $y = r + \gamma(1-d)(\min(Q_{\bar{1}}, Q_{\bar{2}}) - \alpha \log \pi)$, PER 우선순위 갱신, `sac_critic_loss`/`sac_actor_loss`, 자동 엔트로피 온도 `sac_alpha_loss`($\log\alpha \in [-10, 4]$), Polyak 소프트 타깃 업데이트를 수행합니다. 객체: `SacActorSample`, `SacAgentBackend`, `SacConfig`, `SacTrainer<A, E, B>`.
- **FFI 노출**: `synop_rl_sac_{critic,actor,alpha}_loss`, `synop_rl_sac_trainer_{new,step,free}` (`SynopSacTrainerHandle`, `SynopRlSacConfig`).

#### 트레이너 26 — `DqnTrainer` (`crates/synop-framework/src/rl/trainers/control/dqn.rs`)
- **논문 인용**: Double DQN (**van Hasselt, Guez & Silver, AAAI 2016**, `arXiv:1509.06461`), PER (`arXiv:1511.05952`).
- **동작 및 객체**: 선형 감쇠 $\epsilon$-탐욕 탐색, 온라인 argmax와 타깃 평가를 분리한 Double-DQN 타깃 $y = r + \gamma(1-d)Q_{\text{target}}(s', \arg\max_{a'} Q_{\text{online}}(s', a'))$, `double_dqn_huber_loss`, PER 우선순위 피드백, 주기적 하드/Polyak 타깃 동기화를 수행합니다. 객체: `DqnAgentBackend`, `DqnConfig`, `DqnTrainer<A, E, B>`.
- **FFI 노출**: `synop_rl_double_dqn_huber_loss`, `synop_rl_dqn_trainer_{new,step,free}` (`SynopDqnTrainerHandle`, `SynopRlDqnConfig`).

### 7.5 멀티에이전트 CTDE RL (1종)

#### 트레이너 27 — `MappoTrainer` (`crates/synop-framework/src/rl/trainers/multi_agent/mappo.rs`)
- **논문 인용**: **Yu et al. (NeurIPS 2022)** — *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (`arXiv:2103.01955`).
- **동작 및 객체**: 중앙집중 학습·분산 실행(CTDE)을 구현합니다. `use_centralized_critic = true`이면 중앙 가치 함수 $V_i(s_{\text{global}})$를(MAPPO), `false`이면 국소 $V_i(o_i)$를(IPPO) 사용하며, 개인/팀 보상 혼합 $w r_i + (1-w)r_{\text{team}}$, 에이전트별 GAE, `ppo_clip_loss_masked`를 수행합니다. 객체: `MappoConfig`, `MappoTrainer<A, E>`.
- **FFI 노출**: FFI 노출 `ppo_clip_loss_masked` 및 `GaeEstimator` 위의 Rust 네이티브 트레이너입니다.

### 7.6 모델 기반 월드모델 RL (1종)

#### 트레이너 28 — `DreamerTrainer` (`crates/synop-framework/src/rl/trainers/world/dreamer.rs`)
- **논문 인용**: DreamerV3 (**Hafner et al., 2023 / Nature 2025**, `arXiv:2301.04104`), Dyna (**Sutton, 1991**, `DOI: 10.1145/122344.122377`).
- **동작 및 객체**: 실제 환경 수집 → 리플레이 배치로 `WorldModelBackend::update_world_model` 갱신 → `imagination_horizon` 길이의 잠재 상상 롤아웃 생성 → `dreamer_lambda_returns`와 어드밴티지 $R_t^\lambda - V(z_t)$로 상상 내부 액터-크리틱을 학습합니다. 객체: `DreamerConfig`, `DreamerTrainer<W, E, B>`.
- **FFI 노출**: `synop_rl_dreamer_lambda_returns`, `synop_rl_world_dynamics_kl_loss`, `synop_rl_symlog`, `synop_rl_symexp`, `synop_rl_dreamer_trainer_{new,step,free}` (`SynopDreamerTrainerHandle`, `SynopRlDreamerConfig`).

### 7.7 로보틱스·VLA 액션 청크 및 플로우 RL (3종)

#### 트레이너 29 — `RoboticsChunkPpoTrainer` (`crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`)
- **논문 인용**: ACT Action Chunking (**Zhao et al., RSS 2023**, `arXiv:2304.13705`), PPO (`arXiv:1707.06347`), Dyna (`DOI: 10.1145/122344.122377`).
- **동작 및 객체**: `[horizon * action_dim]` 후퇴 수평선 액션 청크에 대해 `clamp_action_chunk_safe`로 관절 한계 $[l_d, h_d]$와 연속 스텝 변화율(slew-rate) 한계 $|a_{t,d} - a_{t-1,d}| \le \Delta_{\max}$를 강제하고, 위반 횟수 기반 보상 셰이핑, 사전학습 VLA/BC 참조 KL 앵커링, 그리고 선택적 Dyna/WAM `ChunkWorldImaginer` 합성 청크 혼합(세그먼트별 GAE 및 $w_{\text{imag}}/(1+w_{\text{imag}})$ 기울기 가중)을 수행합니다. 객체: `clamp_action_chunk_safe`, `RoboticsChunkPpoConfig`, `RoboticsChunkPpoTrainer<P, E>`.
- **FFI 노출**: FFI 노출 `ppo_clip_loss_masked` 및 `GaeEstimator` 위의 Rust 네이티브 트레이너입니다.

#### 트레이너 30 — `ReinFlowTrainer` (`crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`)
- **논문 인용**: **Zhang et al. (NeurIPS 2025)** — *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* (`arXiv:2505.22094`).
- **목적식 및 객체**: $K$-스텝 결정론적 플로우 매칭 ODE 정책에 학습 가능 탐색 노이즈 $\sigma_{k,d} = \exp(\log\sigma_{k,d})$를 주입해 정확한 대각 가우시안 SDE 궤적 로그확률 $\log\pi_\theta(\tau)$와 결합 미분 엔트로피 $H(\pi_\theta)$를 계산합니다. 클립 PPO/GRPO 대리 손실 + 엔트로피 + 참조 KL에 대한 정확한 해석적 기울기 `(d_mu, d_log_sigma)`를 반환합니다. 객체: `ReinFlowConfig`, `ReinFlowStepOutput`, `ReinFlowTrajectoryInput<'a>`, `ReinFlowGroupReport`, `reinflow_gaussian_log_prob`, `reinflow_step_loss`, `ReinFlowTrainer`(`step_trajectory`, `step_group`).
- **FFI 노출**: `synop_reinflow_step_loss` (`SynopReinFlowConfig`, `SynopReinFlowResult`).

#### 트레이너 31 — `FlowQlearningTrainer` (`crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`)
- **논문 인용**: **Park, Li & Levine (UC Berkeley, ICML 2025)** — *Flow Q-Learning* (`arXiv:2502.02538`, FQL); Rectified Flow (`arXiv:2209.03003`).
- **목적식 및 객체**: 다스텝 ODE를 통과하는 불안정한 BPTT를 완전히 제거하는 정확한 3항 FQL 업데이트: (1) 다스텝 Flow BC 손실 $\frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2$ (`flow_bc_interpolant`), (2) 벨만 TD 크리틱 손실 $(Q_\psi - (r + \gamma(1-d)Q_{\bar{\psi}}))^2$, (3) 1스텝 증류 액터 손실 $-Q_\psi(s, a_{\text{1step}}) + \frac{\alpha_{\text{distill}}}{D}\|a_{\text{1step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2$ 및 정확한 해석적 기울기 `(d_v_pred, d_q_pred, d_a_1step)`. 객체: `FlowQlearningConfig`, `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `flow_bc_interpolant`, `fql_step`, `FlowQlearningTrainer`(`step_fql`, `step_fql_batch`).
- **FFI 노출**: `synop_fql_step` (`SynopFqlConfig`, `SynopFqlResult`).

---

## 8. 보정 System-1 의사결정(`synop-serve::exec::decision`) 및 Layer 6 RLCD(`synop-framework::rl::calibrated_decision`)

**검증된 논문**:
- **Gneiting & Raftery (JASA, 2007)** — *Strictly Proper Scoring Rules, Prediction, and Estimation* (`DOI: 10.1198/016214506000001437`)
- **Guo, Pleiss, Sun & Weinberger (Cornell, ICML 2017)** — *On Calibration of Modern Neural Networks* (`arXiv:1706.04599`)
- **Geifman & El-Yaniv (Technion, NeurIPS 2017)** — *Selective Classification for Deep Neural Networks* (`arXiv:1705.08500`)

### 8.1 Layer 5 순수 추론 런타임 (`crates/synop-serve/src/exec/decision.rs`)

Layer 5는 유한 후보 의사결정에서 자유 형식 텍스트 생성(언어화 세금)을 제거하고, 단일 토큰 후보에 대해 추가 디코딩 0스텝($O(1)$), 다중 토큰 후보에 대해 공유 접두사 간선 1회 평가로 정확한 후보 분포를 계산한 뒤, 보정 온도 스케일링과 신뢰도 경계 기권(abstention) 게이트를 적용합니다.

| Rust 객체 | 수학적·알고리즘 메커니즘 | 역할 및 FFI 노출 |
| :--- | :--- | :--- |
| `TrieNode`, `CandidateScoreVector`, `CandidateSuffixTrie` | 아레나 할당 접두사 자유 트라이(`nodes[0]` 루트). `from_candidates`는 접두사 중복을 거부하고 `from_candidates_with_eos`는 엄격 접두사 후보에 `eos_token_id`를 붙여 분리합니다. 단일 토큰 빠른 경로(`score_single_token_logits`)는 `f64`로 $\ell_k = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$를, 다중 토큰 경로(`score_trie_log_probs`)는 간선당 정확히 1회만 `node_log_probs`를 질의하여 $\ell_k = \sum_{e \in \text{path}(k)} \log P(e)$를 누적합니다. `confidence`, `margin`, `entropy`, `normalized_entropy`를 산출합니다. | 무-언어화-세금 후보 스코어링. FFI: `synop_serve_score_decision_candidates`. |
| `DecisionPrimitive`, `BinaryDecision`, `ChoiceDecision`, `OrdinalScoreDecision`, `DecisionOutput`, `evaluate_from_candidate_log_scores` | 강타입 3종 의사결정 스키마: `Binary`, `Choice`($K \ge 2$), `OrdinalScore`($K \ge 2$ 순서 척도에서 $\mathbb{E}[L] = \sum_k \ell_k p_k$, $\operatorname{Var}(L) = \sum_k p_k(\ell_k - \mathbb{E}[L])^2$, $\sigma_L = \sqrt{\operatorname{Var}(L)}$ 정확 계산). | 구조화 판정 결과 및 불확실성 통계. FFI: `synop_serve_score_decision_candidates` (`SynopServeDecisionSummary`). |
| `CalibrationMetrics` & `compute_calibration_metrics` | $M$개 균등 폭 신뢰 구간(Guo et al., 2017) 기반 정확한 다중 클래스 `ECE`, `MCE`, `Brier`, `NLL`, `accuracy`, `mean_confidence`. | 검증 배치 보정 진단. FFI: `synop_serve_compute_calibration_metrics` (`SynopServeCalibrationMetrics`). |
| `TemperatureScaler` (`new`, `fit_from_logits`, `apply`, `apply_batch`) | 로그 온도 $u = \ln T \in [-10, 10]$($\beta = e^{-u}$)에 대해 정확한 1차 도함수 $g(u) = \frac{1}{N}\sum_i \beta(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i])$, 피셔 곡률 $F(u) = \frac{\beta^2}{N}\sum_i \operatorname{Var}_{p_i}(Z_i)$, 정확한 헤시안 $H(u) = F(u) - g(u)$, 양정치 곡률 안전장치 및 Armijo 백트래킹 선탐색($c_1 = 10^{-4}$)을 사용하는 감쇠 뉴턴-랩슨 최적화기입니다. | Argmax 정확도를 보존하는 사후 온도 보정(Guo et al., 2017). FFI: `synop_serve_fit_temperature_newton`. |
| `EscalationReason`, `EscalationDecision`, `EscalationPolicy` | 선택적 분류 기권 게이트(Geifman & El-Yaniv, 2017): `min_confidence`(`0.70`), `min_margin`(`0.15`), `max_normalized_entropy`(`0.65`), 선택적 `max_ordinal_std` 4가지 직교 기준을 검사해 `FastAccept` 또는 위반 사유 목록을 담은 `EscalateSystem2`를 반환합니다. | System-1 $\to$ System-2 에스컬레이션 정책. FFI: `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`, `SYNOP_SERVE_ESCALATE_*`). |
| `DecisionGateTelemetry`, `DecisionGateTelemetrySnapshot`, `DecisionEvalReport`, `DecisionRuntime` | 락프리 `AtomicU64` 감사·텔레메트리 카운터(`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`)와 `TemperatureScaler`·`EscalationPolicy`를 통합한 최상위 Layer 5 퍼사드(`evaluate_single_token`, `evaluate_trie`, `evaluate_log_scores`)입니다. | 운영 감사 텔레메트리 및 통합 추론 진입점. |

### 8.2 Layer 6 RLCD 적정 스코어링 및 트라이 간선 역전파 (`crates/synop-framework/src/rl/calibrated_decision.rs`)

사후 온도 스케일링은 단일 스칼라 $T$만 조정하는 반면, **RLCD(Reinforcement Learning for Calibrated Decisions)**는 엄밀 적정 스코어링 규칙(Gneiting & Raftery, 2007)을 직접 최소화하여 예측 확률 $p_\theta = \operatorname{softmax}(s/\tau)$가 참 조건부 분포 $q^*$와 일치할 때 유일한 전역 최솟값을 갖도록 정책 가중치를 학습합니다.

1. **`ProperScoringRule` (`LogScore`, `BrierScore`, `SphericalScore`, `CalibratedHybrid`)**:
   하드 타깃(`DecisionTarget::Hard`)과 소프트 심플렉스 타깃(`DecisionTarget::Soft`)을 모두 지원하며, 로그 점수($-\sum_k q_k \log p_k$), 브라이어 점수($\sum_k (p_k - q_k)^2$), 구면 점수($1 - \langle q, p\rangle / \|p\|_2$) 각각에 대해 정확한 소프트맥스 야코비안 해석적 기울기를 계산합니다. `CalibratedHybrid`는 세 적정 규칙과 매끄러운 리스트와이즈 마진을 비음수 가중 결합합니다.
2. **`TreeListwiseMarginLoss`**:
   최대 경쟁 후보 매끄러운 상한 $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$로 $C^\infty$-매끄러운 마진 손실 $\operatorname{softplus}(m + M_{-y} - u_y)$와 정확한 기울기를 계산합니다.
3. **동결 참조 KL 앵커 (`CalibratedDecisionObjective`)**:
   $p_{\text{ref}} = \operatorname{softmax}(r/\tau)$에 대한 정확한 $\beta_{\text{kl}}\,\mathrm{KL}(p_\theta \,\|\, p_{\text{ref}})$와 기울기를 더해 $s = r + c\mathbf{1}$일 때 KL이 항등적으로 `0.0`이 되도록 보장합니다.
4. **트라이 간선 역전파 (`calibrated_decision_loss`, `tree_factorized_calibrated_loss`, `tree_factorized_calibrated_soft_loss`, `tree_path_calibrated_step`, `CalibratedDecisionLossOutput`, `CalibratedDecisionStepOutput`)**:
   후보 경로 총점이 가법적($s_k = \sum_{e \in \text{path}(k)} z_e$)이므로 `tree_path_calibrated_step`은 각 간선의 정확한 기울기 $g_e = \sum_{k:\, e \in \text{path}(k)} \frac{\partial \mathcal{L}}{\partial s_k}$를 집계합니다. 소프트맥스 이동 불변성($\sum_k \frac{\partial \mathcal{L}}{\partial s_k} = 0$)에 따라 **모든 후보가 공유하는 루트 접두사 간선은 자동으로 정확히 `0.0` 기울기**를 받습니다.
5. **유계 엄밀 적정 온라인 RLCD 보상 및 배치 보정 평가 (`rlcd_reward_from_outcome`, `evaluate_calibrated_batch`, `evaluate_calibrated_soft_batch`, `BatchCalibrationStats`)**:
   관측 결과 $y$에 대해 $[0, 1]$ 구간의 엄밀 적정 보상을 반환하며(`CalibratedHybrid`에서는 엄밀 적정성을 훼손하지 않도록 마진 항을 명시적으로 제외합니다), 배치 단위 `ECE`, `MCE`, `Brier`, `NLL`, `KL`, `accuracy`, `mean_confidence`를 집계합니다.
6. **FFI 노출 (`crates/synop-ffi/src/rl/calibrated_masked.rs`)**: `synop_rl_calibrated_decision_loss` (`SynopRlCalibratedLossResult`), `synop_rl_rlcd_reward`.

---

## 9. 라이브 트레이너 31종 마스터 매트릭스 및 검증 문헌 목록

### 9.1 라이브 트레이너 31종 전체 — 모듈 분류, 논문 및 FFI 패리티 표

| # | 라이브 트레이너 | 모듈 | 소스 파일 | 1차 논문 | FFI 노출 (`synop-ffi`) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `SftTrainer` | `supervised::` | `supervised/sft.rs` | Ouyang et al. (2022) | RAII 핸들 (`synop_rl_sft_trainer_*`) + `synop_rl_sft_masked_ce_loss` |
| 2 | `DpoTrainer` | `alignment::` | `alignment/dpo.rs` | Rafailov (2023); Azar (2024); Mitchell (2023); Meng (2024); Hong (2024); Ethayarajh (2024) | RAII 핸들 (`synop_rl_dpo_trainer_{new,step,kto_step,free}`) + `dpo/kto/orpo` 손실 |
| 3 | `RewardTrainer` | `alignment::` | `alignment/reward.rs` | Bradley & Terry (1952); Ouyang et al. (2022) | RAII 핸들 (`synop_rl_reward_trainer_*`) + `synop_rl_bradley_terry_reward_loss` |
| 4 | `DiffusionDpoTrainer` | `alignment::` | `alignment/diffusion_dpo.rs` | Wallace et al. (CVPR 2024) | RAII 핸들 (`synop_rl_diffusion_dpo_trainer_*`) + `synop_rl_diffusion_dpo_loss` |
| 5 | `AudioLmDpoTrainer` | `alignment::` | `alignment/audio_dpo.rs` | Zhang et al. (NeurIPS 2024, SpeechAlign) | RAII 핸들 (`synop_rl_audio_lm_dpo_trainer_*`) |
| 6 | `OpdTrainer` | `distill::` | `distill/opd.rs` | Agarwal (2024, GKD); Gu (2024, MiniLLM); Ko (2024, DistiLLM) | RAII 핸들 (`synop_rl_opd_trainer_*`) + `opd_divergence_loss(_ex)` + `opd_hybrid_advantage` |
| 7 | `DepthDistillationTrainer` | `distill::` | `distill/depth_distillation.rs` | Hinton (2015); Elhoushi (2024, LayerSkip); Geiping (2025); Leviathan (2023) | 무상태 C99 커널 (`synop_distill_depth_step`) |
| 8 | `DmdTrainer` | `distill::` | `distill/dmd.rs` | Yin et al. (CVPR 2024, DMD; NeurIPS 2024, DMD2) | RAII 핸들 (`synop_rl_dmd_trainer_*`) + DMD/DMD2 커널 5종 |
| 9 | `ScmTrainer` | `distill::` | `distill/scm.rs` | Lu & Song (ICLR 2025, sCM / TrigFlow) | RAII 핸들 (`synop_rl_scm_trainer_*`) + `synop_rl_scm_consistency_loss` |
| 10 | `MeanFlowTrainer` | `distill::` | `distill/mean_flow.rs` | Geng et al. (NeurIPS 2025, MeanFlow) | 무상태 C99 커널 (`synop_mean_flow_step`) |
| 11 | `ShortcutScfmTrainer` | `distill::` | `distill/shortcut_scfm.rs` | Frans et al. (ICLR 2025, Shortcut); Yang et al. (2024, CFM) | 무상태 C99 커널 (`synop_shortcut_scfm_step`) |
| 12 | `AudioLmOpdTrainer` | `distill::` | `distill/audio_opd.rs` | Agarwal et al. (2024); Gu et al. (2024) | RAII 핸들 (`synop_rl_audio_lm_opd_trainer_*`) |
| 13 | `OfflineStreamingConsistencyTrainer` | `distill::` | `distill/asr_consistency.rs` | Yu et al. (ICLR 2021, Dual-mode ASR) | Rust 네이티브 (`synop-framework::distill`) |
| 14 | `SelfForcingVideoTrainer` | `distill::` | `distill/self_forcing.rs` | Huang et al. (NeurIPS 2025, Self Forcing); Chen et al. (2024) | RAII 핸들 (`synop_rl_self_forcing_video_trainer_*`) |
| 15 | `CausVidWorldDistillTrainer` | `distill::` | `distill/causvid.rs` | Yin et al. (CVPR 2025, CausVid); Huang et al. (2025, Vid2World) | Rust 네이티브 (`synop-framework::distill`) |
| 16 | `ReflTrainer` | `distill::` | `distill/refl.rs` | Xu et al. (2023, ReFL); Clark et al. (2024, DRaFT) | RAII 핸들 (`synop_rl_refl_trainer_*`) + `synop_rl_refl_direct_reward_loss` |
| 17 | `PpoTrainer` | `rl::` | `rl/trainers/llm/ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO); Ouyang (2022) | RAII 핸들 (`synop_rl_ppo_trainer_*`) + `synop_rl_ppo_clip_loss` |
| 18 | `GrpoTrainer` | `rl::` | `rl/trainers/llm/grpo.rs` | Shao (2024); DeepSeek-R1 (2025); Liu (2025); Yu (2025); MiniMax (2025); Zheng (2025); Ahmadian (2024) | RAII 핸들 (`synop_rl_grpo_trainer_*`) + `grpo/cispo/gspo` 커널 |
| 19 | `AgenticGrpoTrainer` | `rl::` | `rl/trainers/llm/agentic_grpo.rs` | Jin (2025, Search-R1); Feng (2025, ReTool); Yu (2025); MiniMax (2025); Zheng (2025) | FFI 마스킹 커널(`ppo/cispo/gspo_loss_masked`) 위 Rust 네이티브 |
| 20 | `CascadeRlOrchestrator` | `rl::` | `rl/trainers/llm/cascade_rl.rs` | Wang et al. (2025, InternVL3.5 Cascade RL) | FFI `dpo_loss` + `grpo_loss_ex` 위 Rust 네이티브 |
| 21 | `FlowGrpoTrainer` | `rl::` | `rl/trainers/diffusion/flow_grpo.rs` | Black (2024, DDPO); Liu (2025, Flow-GRPO); Xue (2025, DanceGRPO); Wang (2025, GRPO-Guard) | RAII 핸들 (`synop_rl_flow_grpo_trainer_*`) + `synop_grpo_guard_regulated_ratio` |
| 22 | `VideoGrpoTrainer` | `rl::` | `rl/trainers/video/video_grpo.rs` | Xue et al. (2025, DanceGRPO); Chen et al. (2024) | RAII 핸들 (`synop_rl_video_grpo_trainer_*`) |
| 23 | `AudioLmGrpoTrainer` | `rl::` | `rl/trainers/audio_lm/audio_grpo.rs` | Shao et al. (2024); Zhang et al. (2024) | RAII 핸들 (`synop_rl_audio_lm_grpo_trainer_*`) + `synop_negative_wer_reward` |
| 24 | `EnvPpoTrainer` | `rl::` | `rl/trainers/control/env_ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO) | RAII 핸들 (`synop_rl_env_ppo_trainer_*`) |
| 25 | `SacTrainer` | `rl::` | `rl/trainers/control/sac.rs` | Haarnoja et al. (ICML 2018; 2018 auto-alpha); Fujimoto (2018); Schaul (2016) | RAII 핸들 (`synop_rl_sac_trainer_*`) + `sac_{critic,actor,alpha}_loss` |
| 26 | `DqnTrainer` | `rl::` | `rl/trainers/control/dqn.rs` | van Hasselt et al. (AAAI 2016); Schaul et al. (ICLR 2016) | RAII 핸들 (`synop_rl_dqn_trainer_*`) + `synop_rl_double_dqn_huber_loss` |
| 27 | `MappoTrainer` | `rl::` | `rl/trainers/multi_agent/mappo.rs` | Yu et al. (NeurIPS 2022, MAPPO) | FFI `ppo_clip_loss_masked` + `gae_advantages` 위 Rust 네이티브 |
| 28 | `DreamerTrainer` | `rl::` | `rl/trainers/world/dreamer.rs` | Hafner et al. (2023/2025, DreamerV3); Sutton (1991, Dyna) | RAII 핸들 (`synop_rl_dreamer_trainer_*`) + `dreamer_lambda_returns` + `world_dynamics_kl_loss` |
| 29 | `RoboticsChunkPpoTrainer` | `rl::` | `rl/trainers/robotics/chunk_ppo.rs` | Zhao et al. (RSS 2023, ACT); Schulman (2017); Sutton (1991) | FFI `ppo_clip_loss_masked` + `gae_advantages` 위 Rust 네이티브 |
| 30 | `ReinFlowTrainer` | `rl::` | `rl/trainers/robotics/reinflow.rs` | Zhang et al. (NeurIPS 2025, ReinFlow) | 무상태 C99 커널 (`synop_reinflow_step_loss`) |
| 31 | `FlowQlearningTrainer` | `rl::` | `rl/trainers/robotics/flow_qlearning.rs` | Park, Li & Levine (ICML 2025, FQL); Liu et al. (2023) | 무상태 C99 커널 (`synop_fql_step`) |

### 9.2 검증된 1차 연구 문헌 전체 목록 (66편)

1. **Schulman, J., Moritz, P., Levine, S., Jordan, M. I., & Abbeel, P.** (ICLR 2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. `arXiv:1506.02438`.
2. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O.** (2017). *Proximal Policy Optimization Algorithms*. `arXiv:1707.06347`.
3. **Schulman, J.** (2020). *Approximating KL Divergence*. `http://joschu.net/blog/kl-approx.html`.
4. **Ahmadian, A., et al.** (ACL 2024). *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. `arXiv:2402.14740`.
5. **Shao, Z., et al.** (DeepSeek-AI, 2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. `arXiv:2402.03300`.
6. **DeepSeek-AI** (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. `arXiv:2501.12948`.
7. **Liu, Z., et al.** (Sea AI Lab / NUS, 2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO). `arXiv:2503.20783`.
8. **Yu, Q., et al.** (ByteDance Seed / Tsinghua AIR, 2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. `arXiv:2503.14476`.
9. **Zheng, C., et al.** (Qwen Team, Alibaba, 2025). *Group Sequence Policy Optimization* (GSPO). `arXiv:2507.18071`.
10. **MiniMax** (2025). *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (CISPO). `arXiv:2506.13585`.
11. **Wang, W., et al.** (Shanghai AI Laboratory, 2025). *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (Cascade RL). `arXiv:2508.18265`.
12. **Jin, B., et al.** (UIUC et al., 2025). *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*. `arXiv:2503.09516`.
13. **Feng, J., et al.** (ByteDance Seed, 2025). *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs*. `arXiv:2504.11536`.
14. **Bradley, R. A., & Terry, M. E.** (Biometrika, 1952). *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. `DOI: 10.1093/biomet/39.3-4.324`.
15. **Ouyang, L., et al.** (OpenAI, NeurIPS 2022). *Training language models to follow instructions with human feedback* (InstructGPT). `arXiv:2203.02155`.
16. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C.** (NeurIPS 2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. `arXiv:2305.18290`.
17. **Azar, M. G., Guo, Z. D., Piot, B., Munos, R., Rowland, M., Valko, M., & Calandriello, D.** (Google DeepMind, AISTATS 2024). *A General Theoretical Paradigm to Understand Learning from Human Preferences* (IPO). `arXiv:2310.12036`.
18. **Mitchell, E.** (2023). *A Note on DPO with Noisy Preferences & Relationship to IPO* (cDPO). `https://ericmitchell.ai/cdpo.pdf`.
19. **Meng, Y., Xia, M., & Chen, D.** (Princeton / UVA, NeurIPS 2024). *SimPO: Simple Preference Optimization with a Reference-Free Reward*. `arXiv:2405.14734`.
20. **Hong, J., Lee, N., & Thorne, J.** (KAIST, EMNLP 2024). *ORPO: Monolithic Preference Optimization without Reference Model*. `arXiv:2403.07691`.
21. **Ethayarajh, K., Xu, W., Muennighoff, N., Jurafsky, D., & Kiela, D.** (ICML 2024). *KTO: Model Alignment as Prospect Theoretic Optimization*. `arXiv:2402.01306`.
22. **Wallace, B., et al.** (Salesforce AI / Stanford, CVPR 2024). *Diffusion Model Alignment Using Direct Preference Optimization*. `arXiv:2311.12908`.
23. **Zhang, D., et al.** (Fudan University, NeurIPS 2024). *SpeechAlign: Aligning Speech Generation to Human Preferences*. `arXiv:2404.05600`.
24. **Hinton, G., Vinyals, O., & Dean, J.** (2015). *Distilling the Knowledge in a Neural Network*. `arXiv:1503.02531`.
25. **Gu, Y., Dong, L., Wei, F., & Huang, M.** (ICLR 2024). *MiniLLM: Knowledge Distillation of Large Language Models*. `arXiv:2306.08543`.
26. **Agarwal, R., et al.** (Google DeepMind, ICLR 2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD). `arXiv:2306.13649`.
27. **Ko, J., Kim, S., Chen, T., & Yun, S.-Y.** (KAIST / Microsoft, ICML 2024). *DistiLLM: Towards Streamlined Distillation for Large Language Models* (Skew KL). `arXiv:2402.03898`.
28. **Elhoushi, M., et al.** (Meta FAIR, ACL 2024). *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*. `arXiv:2404.16710`.
29. **Geiping, J., et al.** (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. `arXiv:2502.05171`.
30. **Leviathan, Y., Kalman, M., & Matias, Y.** (Google Research, ICML 2023). *Fast Inference from Transformers via Speculative Decoding*. `arXiv:2211.17192`.
31. **Yin, T., et al.** (MIT / Adobe, CVPR 2024). *One-step Diffusion with Distribution Matching Distillation* (DMD). `arXiv:2311.18828`.
32. **Yin, T., et al.** (MIT / Adobe, NeurIPS 2024). *Improved Distribution Matching Distillation for Fast Image Synthesis* (DMD2). `arXiv:2405.14867`.
33. **Lu, C., & Song, Y.** (OpenAI, ICLR 2025). *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (sCM / TrigFlow). `arXiv:2410.11081`.
34. **Geng, Z., et al.** (CMU / MIT, NeurIPS 2025). *Mean Flows for One-step Generative Modeling*. `arXiv:2505.13447`.
35. **Frans, K., Hafner, D., Levine, S., & Abbeel, P.** (UC Berkeley, ICLR 2025). *One Step Diffusion via Shortcut Models*. `arXiv:2410.12557`.
36. **Yang, L., et al.** (2024). *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency*. `arXiv:2407.02398`.
37. **Liu, X., Gong, C., & Liu, Q.** (UT Austin, ICLR 2023). *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. `arXiv:2209.03003`.
38. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M.** (Meta AI, ICLR 2023). *Flow Matching for Generative Modeling*. `arXiv:2210.02747`.
39. **Yu, J., et al.** (Google, ICLR 2021). *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling*. `arXiv:2010.06030`.
40. **Chen, B., et al.** (MIT, NeurIPS 2024). *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*. `arXiv:2407.01392`.
41. **Huang, X., Li, Z., He, G., Zhou, M., & Shechtman, E.** (Adobe Research / UT Austin, NeurIPS 2025). *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. `arXiv:2506.08009`.
42. **Yin, T., et al.** (MIT / Adobe, CVPR 2025). *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (CausVid). `arXiv:2412.07772`.
43. **Huang, S., et al.** (2025). *Vid2World: Crafting Video Diffusion Models to Interactive World Models*. `arXiv:2505.14357`.
44. **Xu, J., et al.** (Tsinghua / Zhipu AI, NeurIPS 2023). *ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation* (ReFL). `arXiv:2304.05977`.
45. **Clark, K., Vicol, P., Swersky, K., & Fleet, D. J.** (Google DeepMind, ICLR 2024). *Directly Fine-Tuning Diffusion Models on Differentiable Rewards* (DRaFT). `arXiv:2309.17400`.
46. **van Hasselt, H., Guez, A., & Silver, D.** (DeepMind, AAAI 2016). *Deep Reinforcement Learning with Double Q-learning*. `arXiv:1509.06461`.
47. **Schaul, T., Quan, J., Antonoglou, I., & Silver, D.** (DeepMind, ICLR 2016). *Prioritized Experience Replay*. `arXiv:1511.05952`.
48. **Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S.** (UC Berkeley, ICML 2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. `arXiv:1801.01290`.
49. **Haarnoja, T., et al.** (UC Berkeley, 2018). *Soft Actor-Critic Algorithms and Applications*. `arXiv:1812.05905`.
50. **Fujimoto, S., van Hoof, H., & Meger, D.** (McGill / UvA, ICML 2018). *Addressing Function Approximation Error in Actor-Critic Methods* (TD3). `arXiv:1802.09477`.
51. **Kumar, A., Zhou, A., Tucker, G., & Levine, S.** (UC Berkeley, NeurIPS 2020). *Conservative Q-Learning for Offline Reinforcement Learning*. `arXiv:2006.04779`.
52. **Kostrikov, I., Nair, A., & Levine, S.** (UC Berkeley, ICLR 2022). *Offline Reinforcement Learning with Implicit Q-Learning*. `arXiv:2110.06169`.
53. **Yu, C., et al.** (Tsinghua / UC Berkeley, NeurIPS 2022). *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (MAPPO). `arXiv:2103.01955`.
54. **Sutton, R. S.** (ACM SIGART Bulletin, 1991). *Dyna, an integrated architecture for learning, planning, and reacting*. `DOI: 10.1145/122344.122377`.
55. **Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T.** (Google DeepMind, 2023 / Nature 2025). *Mastering Diverse Domains through World Models* (DreamerV3). `arXiv:2301.04104`.
56. **Black, K., Janner, M., Du, Y., Kostrikov, I., & Levine, S.** (UC Berkeley, ICLR 2024). *Training Diffusion Models with Reinforcement Learning* (DDPO). `arXiv:2305.13301`.
57. **Liu, J., et al.** (NeurIPS 2025). *Flow-GRPO: Training Flow Matching Models via Online RL*. `arXiv:2505.05470`.
58. **Xue, Z., et al.** (2025). *DanceGRPO: Unleashing GRPO on Visual Generation*. `arXiv:2505.07818`.
59. **Wang, J., et al.** (2025). *GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping*. `arXiv:2510.22319`.
60. **Zhao, T. Z., Kumar, V., Levine, S., & Finn, C.** (Stanford / UC Berkeley, RSS 2023). *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT). `arXiv:2304.13705`.
61. **Zhang, T., et al.** (NeurIPS 2025). *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning*. `arXiv:2505.22094`.
62. **Park, S., Li, Q., & Levine, S.** (UC Berkeley, ICML 2025). *Flow Q-Learning* (FQL). `arXiv:2502.02538`.
63. **Gneiting, T., & Raftery, A. E.** (JASA, 2007). *Strictly Proper Scoring Rules, Prediction, and Estimation*. `DOI: 10.1198/016214506000001437`.
64. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q.** (Cornell, ICML 2017). *On Calibration of Modern Neural Networks*. `arXiv:1706.04599`.
65. **Geifman, Y., & El-Yaniv, R.** (Technion, NeurIPS 2017). *Selective Classification for Deep Neural Networks*. `arXiv:1705.08500`.
66. **Hu, E. J., et al.** (Microsoft, ICLR 2022). *LoRA: Low-Rank Adaptation of Large Language Models*. `arXiv:2106.09685`.
