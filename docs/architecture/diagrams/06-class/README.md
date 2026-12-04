# 06. Class Diagrams (10-Part · 206-View Implementation-Ready Rust/C99/4-Language Type Blueprint — v1.3)

> **Status**: **50 / 206 Complete (Part 1 `001`–`036` & Part 2 `037`–`050` 100% Complete & Visually Verified · Legacy `01-dtype-and-quantization` Retired · Next: Part 3 `051`–`071`)**
> **상세 명세**: [10-class-architecture.md](../../10-class-architecture.md)

각 클래스 다이어그램은 **1장 = 1개 구체 소스 모듈(`crates/*/src/*.rs` · `bindings/*` · `xtask/src/*`, 6~11개 구체 타입)** 원칙으로 설계하며, 파트 단위 병렬 코드 수준 시그니처 검토·교차 충돌 해소 후 병렬 작성·Kroki PNG 렌더링(`< 4096px`)·전수 시각 검수로 완성한다.

## Completed Atomic Class Diagrams (`50 / 206`)

### Part 1 — Foundation & 4-Language Codegen (`001`–`036`, 36장 · 305타입 — ✅ 100% Complete)
| # | 모듈 / 파일 | PlantUML | PNG | 타입 | 핵심 불변식 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **001** | `crates/synop-dtype/src/format.rs` | [puml](puml/001-dtype-storage-format-and-abi-tags.puml) | [png](rendered/001-dtype-storage-format-and-abi-tags.png) | 9 | 8B `StorageFormat`(5-variant) · 25종 `ScalarDType`(`U16` 포함) · 32b `CompactFloatSpec` · `F8E4M3FN=32` · `const fn` 승격 |
| **002** | `crates/synop-dtype/src/softfloat.rs` | [puml](puml/002-dtype-softfloat-engine-and-philox.puml) | [png](rendered/002-dtype-softfloat-engine-and-philox.png) | 10 | 10속성 순수 정수 `FloatSpec` · `GenericSoftFloatEngine`(`qNaN=0x7FC0_0000`, `round_to_odd`) · 16B `PhiloxKey` & `Philox4x32_10` |
| **003** | `crates/synop-dtype/src/scalar.rs` | [puml](puml/003-dtype-standard-floats-and-complex.puml) | [png](rendered/003-dtype-standard-floats-and-complex.png) | 8 | `ScalarCodec` ↔ `ComplexScalar` 분리 · `F16`/`BF16`/`TF32`(bits[12:0]==0) · Zero-Copy `Complex64`(align 4)/`Complex128`(align 8) |
| **004** | `crates/synop-dtype/src/fp8.rs` | [puml](puml/004-dtype-fp8-nine-variant-wrappers.puml) | [png](rendered/004-dtype-fp8-nine-variant-wrappers.png) | 10 | `Fp8Codec`(`swar_has_nan_u64`) · 9종 1B FP8 · FNUZ `0x00`/`0x80` `Neg` 가드 · `F8E8M0FNU` `TiesAway` |
| **005** | `crates/synop-dtype/src/bitpacked.rs` | [puml](puml/005-dtype-bitpacked1-and-surrogate.puml) | [png](rendered/005-dtype-bitpacked1-and-surrogate.png) | 7 | 32× `BitPackedWord(u64)` · O(popcount) CTZ `ActiveBitIter` · `SurrogateKind(1..=6)` · 0-`libm` `SurrogateEvaluator` |
| **006** | `crates/synop-dtype/src/quant/spec.rs` | [puml](puml/006-dtype-quant-spec-alignment-and-amax.puml) | [png](rendered/006-dtype-quant-spec-alignment-and-amax.png) | 10 | 17종 `QuantScheme(u16)` · 4-variant `ScaleStorageMode` · `G1-Q1 BlockAlignmentGuard` · `DelayedAmaxCalculator` |
| **007** | `crates/synop-dtype/src/quant/gguf.rs` | [puml](puml/007-dtype-gguf-block-codecs.puml) | [png](rendered/007-dtype-gguf-block-codecs.png) | 10 | `GgufBlockCodec` · 7종 `[u8; N] align(1)` 무-`E0793` 와이어 블록(`Q4_0`..`IQ4_NL`) · `GgufScaleUnpacker` |
| **008** | `crates/synop-dtype/src/quant/microscaling.rs` | [puml](puml/008-dtype-ocp-mx-nvfp4-and-subbyte-codecs.puml) | [png](rendered/008-dtype-ocp-mx-nvfp4-and-subbyte-codecs.png) | 9 | 6종 OCP MX/NVFP4 ZST 코덱 · 4B `PackedSubByteCodec` · 분리 버퍼 `MicroscalingBlockView<'a>` |
| **009** | `crates/synop-dtype/src/quant/weight_only.rs` | [puml](puml/009-dtype-weight-only-and-codec-pair.puml) | [png](rendered/009-dtype-weight-only-and-codec-pair.png) | 8 | Fallible `QuantCodecPair` · 17-arm `QuantBlockRegistry` · `Nf4`/`Awq`/`Gptq`/`BitNet158`(`0x55` zero) · `QuantizedDotF32` |
| **010** | `crates/synop-opschema/src/descriptor.rs` | [puml](puml/010-opschema-descriptor-flags-and-core-slot.puml) | [png](rendered/010-opschema-descriptor-flags-and-core-slot.png) | 9 | 64B `align(64)` `OpDescriptor` · 14×256 `OpCode(u32)` · `OpFlags(0..=16)` · `CoreOpTableView::pin_core_op_table()` |
| **011** | `crates/synop-opschema/src/handles.rs` | [puml](puml/011-opschema-canonical-handles-and-symdim.puml) | [png](rendered/011-opschema-canonical-handles-and-symdim.png) | 9 | ARM64 TBI/MTE 안전 8B `SymDim` · `NonZeroU32` 핸들 · `RegionId` · `DeviceKind(CPU..WEBGPU+OOT)` · 8B `DeviceHandle` |
| **012** | `crates/synop-opschema/src/meta.rs` | [puml](puml/012-opschema-opmeta-layout-and-specs.puml) | [png](rendered/012-opschema-opmeta-layout-and-specs.png) | 10 | `OpMeta`/`SymDimResolver` DIP · 72B `TensorShapeSpec` · 88B `TensorMetaSpec` · `LayoutContract` · `AdjointPolicy` |
| **013** | `crates/synop-opschema/src/policy.rs` | [puml](puml/013-opschema-five-axis-policy-and-exec-ctx.puml) | [png](rendered/013-opschema-five-axis-policy-and-exec-ctx.png) | 9 | 12B `FiveAxisNumericPolicy`(`fp32_coord_operand_mask`) · 32B `ExecutionContext` · 88B `DeviceCapabilitiesSummary` · `CompileContext<'a>` |
| **014** | `crates/synop-opschema/src/ops/eltwise.rs` | [puml](puml/014-opschema-ops-eltwise.puml) | [png](rendered/014-opschema-ops-eltwise.png) | 9 | 순수 SSA 단항/이항/삼항/비교/캐스트/클램프/활성화/무상태 Philox PRNG (`Dropout`→`BitPacked1` 마스크) |
| **015** | `crates/synop-opschema/src/ops/reduce.rs` | [puml](puml/015-opschema-ops-reduce.puml) | [png](rendered/015-opschema-ops-reduce.png) | 8 | 인라인 `ReduceAxes(12B)` · FP32 온라인 `SoftmaxAttrs` · 순수 함수형 `BatchNormPure` · `WelfordSpec` |
| **016** | `crates/synop-opschema/src/ops/linalg.rs` | [puml](puml/016-opschema-ops-linalg.puml) | [png](rendered/016-opschema-ops-linalg.png) | 9 | `MatMulAttrs` · `ConvNdAttrs` · FlexAttention `SdpaAttrs`(0-copy GQA, `RegionId`, ln LSE) · 비동기 LAPACK · `u128` Einsum · Spectral Linalg |
| **017** | `crates/synop-opschema/src/ops/quant.rs` | [puml](puml/017-opschema-ops-quant.puml) | [png](rendered/017-opschema-ops-quant.png) | 8 | 6종 `ScalingType` 단일 SSOT · `ScaledMatMulAttrs` · `GroupedMmAttrs` · `FakeQuantSteAttrs` · `QUANT_FUSIBLE` |
| **018** | `crates/synop-opschema/src/ops/control.rs` | [puml](puml/018-opschema-ops-control-and-comm.puml) | [png](rendered/018-opschema-ops-control-and-comm.png) | 10 | StableHLO 1:1 `RegionSignature`/`Cond`/`While` · 선형 SSA `(TensorVal, AsyncToken)` 집합 통신 Start/Wait · `RedistributeAttrs` |
| **019** | `crates/synop-opschema/src/ops/view.rs` | [puml](puml/019-opschema-ops-view.puml) | [png](rendered/019-opschema-ops-view.png) | 8 | `VIEW_META_ONLY` 뷰 · `G1-Q1` `SliceAttrs` · `PermuteAttrs` · `PadAttrs` · `DATA_DEP_SHAPE` 인덱싱 |
| **020** | `crates/synop-opschema/src/ops/sparse_graph.rs` | [puml](puml/020-opschema-ops-sparse-graph.puml) | [png](rendered/020-opschema-ops-sparse-graph.png) | 11 | `SparseFormatKind` · `DegreeDispatchHint` · `SpMm`/`Sddmm` 0-`[|E|,d]` 퓨전 · 3D `ImplicitSparseConv` · `E(3)` `SegmentedTpAttrs` |
| **021** | `crates/synop-opschema/src/ops/spatial_index.rs` | [puml](puml/021-opschema-ops-spatial-index.puml) | [png](rendered/021-opschema-ops-spatial-index.png) | 7 | `Knn` · `BallQuery` · Philox `Fps` · `VoxelHashBuild` · `RadiusGraph` (`FP32_COORD_REQUIRED`) |
| **022** | `crates/synop-opschema/src/ops/deformable.rs` | [puml](puml/022-opschema-ops-deformable.puml) | [png](rendered/022-opschema-ops-deformable.png) | 8 | Zero-`im2col` `DCNv2`–`v4` · `MsDeformAttn` · `GridSampleNd`/`RoiAlign2D` (`0x0001_C001` `FP32_COORD_REQUIRED`) |
| **023** | `crates/synop-opschema/src/ops/event_driven.rs` | [puml](puml/023-opschema-ops-event-driven.puml) | [png](rendered/023-opschema-ops-event-driven.png) | 7 | Add-Only `SpikeMatMul` · `HeavisideSurrogate` · 순수 함수형 `LifStep`/`AlifStep` · 온라인 `e-prop` `EligibilityTraceUpdate` |
| **024** | `crates/synop-opschema/src/ops/spectral.rs` | [puml](puml/024-opschema-ops-spectral.puml) | [png](rendered/024-opschema-ops-spectral.png) | 8 | `FftNdAttrs`(`Option<NonZeroU32>` 16B) · `StftAttrs` · `FnoModeTruncation` · `WirtingerAdjointKind` |
| **025** | `crates/synop-opschema/src/ops/temporal_scan.rs` | [puml](puml/025-opschema-ops-temporal-scan.puml) | [png](rendered/025-opschema-ops-temporal-scan.png) | 8 | 3-모드 스캔(Binomial `Revolve` · `SSD`/DeltaNet/RWKV-7/`TTT` · FP32 `LogSemiringDpScan`) |
| **026** | `crates/synop-opschema/src/ops/scan_sort.rs` | [puml](puml/026-opschema-ops-scan-sort.puml) | [png](rendered/026-opschema-ops-scan-sort.png) | 8 | `RadixSort` · `ExclusiveScan` · `TopK` · `BoxNms` · 3DGS `DiffTileRasterAttrs` |
| **027** | `crates/synop-opschema/src/ops/ragged_embed.rs` | [puml](puml/027-opschema-ops-ragged-embed.puml) | [png](rendered/027-opschema-ops-ragged-embed.png) | 7 | DLRM `FusedRaggedEmbedding` · 3계층 `EmbeddingTierHint` · `Table/Col/Row` 샤딩 · 단조 오프셋 계약 |
| **028** | `crates/synop-opschema-macros/src/ast.rs` | [puml](puml/028-opschema-macros-ast.puml) | [png](rendered/028-opschema-macros-ast.png) | 9 | `define_opset!` 단일 AST (`OpsetBlockAst`..`AbiSinceAttrAst`, `&mut` 거부 `Span` 보존, 모노이드 `FeatureGateAst`) |
| **029** | `crates/synop-opschema-macros/src/validate.rs` | [puml](puml/029-opschema-macros-validator.puml) | [png](rendered/029-opschema-macros-validator.png) | 8 | 무상태 증분 `OpsetValidator` · 14×256 `OpCodeRangePolicy` · `FlagCoherenceRule` · `SsaPurityRule` · `AbiStabilityRule` |
| **030** | `crates/synop-opschema-macros/src/emit.rs` | [puml](puml/030-opschema-macros-emitter.puml) | [png](rendered/030-opschema-macros-emitter.png) | 8 | 64B `const_assert!` `DescriptorConstEmitter` · `E0084` 안전 `OpCodeEnumEmitter` · 전수 `SCHEMA_AST_RECORDS` |
| **031** | `xtask/src/codegen/runner.rs` | [puml](puml/031-xtask-codegen-runner.puml) | [png](rendered/031-xtask-codegen-runner.png) | 8 | 인메모리 `SchemaCatalogView`(2차 파서 0) · LF+SHA-256 `DriftDetector` · `ToolchainVerifier` |
| **032** | `xtask/src/codegen/c99.rs` | [puml](puml/032-xtask-codegen-c99-and-abi-linter.puml) | [png](rendered/032-xtask-codegen-c99-and-abi-linter.png) | 8 | 순수 C99 `include/synop.h`(무-raw-`enum`, LP64+LLP64) · 32B `SynopExecutionContext` · 3-OS Export Map(≤512) · 3-규칙 `AbiLinter` |
| **033** | `xtask/src/codegen/cpp20.rs` | [puml](puml/033-xtask-codegen-cpp20.puml) | [png](rendered/033-xtask-codegen-cpp20.png) | 7 | `include/synop.hpp` · `enum class : uint32_t` · 8B move-only RAII · `-fno-rtti -fno-exceptions` · 무할당 식 템플릿 |
| **034** | `xtask/src/codegen/python.rs` | [puml](puml/034-xtask-codegen-python.puml) | [png](rendered/034-xtask-codegen-python.png) | 8 | PEP 703 `gil_used=false` PyO3 (`py.allow_threads()`) · `.pyi` `NamedTuple` · 불멸 싱글톤 · `@synop.jit` `TracerTensor` |
| **035** | `xtask/src/codegen/java.rs` | [puml](puml/035-xtask-codegen-java-panama.puml) | [png](rendered/035-xtask-codegen-java-panama.png) | 7 | JDK 22+ Panama FFM `FunctionDescriptor` · 바이트 오프셋 `static {}` 단언 `StructLayout` · `AutoCloseable record` · `@Reflect` |
| **036** | `xtask/src/codegen/typescript.rs` | [puml](puml/036-xtask-codegen-typescript-napi-web.puml) | [png](rendered/036-xtask-codegen-typescript-napi-web.png) | 8 | Node-API v9 `napi-rs` `AsyncTask` · TS 5.2+ `Symbol.dispose` · `ops-core` 전용 `@synop-rs/synop-web`(0 L6/PAL 감사) |

### Part 2 — L0 HAL Part 1: 3-OS PAL & Parallel CPU (`037`–`050`, 14장 · 131타입 — ✅ 100% Complete)
| # | 모듈 / 파일 | PlantUML | PNG | 타입 | 핵심 불변식 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **037** | `crates/synop-hal/src/pal/{backend,linux,windows,macos}.rs` | [puml](puml/037-pal-backend-firewall-and-os-impls.puml) | [png](rendered/037-pal-backend-firewall-and-os-impls.png) | 11 | 단일 `OsPal` 셀렉터(`GATE-02`) · 6 서브-트레이트(`AtomicFs`→`PalSystemBackend`, `ThreadMeta`→`PalSyncBackend`) · 24B `Copy` `PalError` |
| **038** | `crates/synop-hal/src/pal/sync_topo.rs` | [puml](puml/038-pal-sync-topology-pinning-and-env.puml) | [png](rendered/038-pal-sync-topology-pinning-and-env.png) | 10 | 4B `FutexWord` · 16B `LogicalCoreInfo` · 136B `Copy` 1,024c `AffinityMask` · `!Send+!Sync` `ThreadPinGuard` · `OnceLock` `PalEnvReader` |
| **039** | `crates/synop-hal/src/pal/memory.rs` | [puml](puml/039-pal-memory-thp-mmap-and-jit-wx.puml) | [png](rendered/039-pal-memory-thp-mmap-and-jit-wx.png) | 10 | 0-`#[cfg]` `CacheLinePadded<T>`(`Align64`/`Align128`, `const fn new`) · 64B tail `AlignedMemoryBlock` · 64b `MappedFile` · 1-shot W^X `JitWxRegion` |
| **040** | `crates/synop-hal/src/pal/loader.rs` | [puml](puml/040-pal-dynamic-loader-probe-and-path.puml) | [png](rendered/040-pal-dynamic-loader-probe-and-path.png) | 8 | RFC 1857 `DynamicLib` · 0-CWD `LibrarySearchPolicy` · 0-TOCTOU `DriverProbeResult` · ZIP-Slip/UNC/symlink 차단 `PathNormalizer` |
| **041** | `crates/synop-hal/src/pal/ipc.rs` | [puml](puml/041-pal-ipc-handle-transfer-and-async-wait.puml) | [png](rendered/041-pal-ipc-handle-transfer-and-async-wait.png) | 10 | macOS bit-63 Mach 태깅 8B `OsHandle` · `HandleTransfer`(`pidfd`/64B MNNVL) · `LocalSecureIpc` · 0.0ms `PalAsyncWaitHandle`/`AsyncWaitSet`(Win≤64) |
| **042** | `crates/synop-hal/src/pal/system.rs` | [puml](puml/042-pal-csprng-clock-crash-process-fork.puml) | [png](rendered/042-pal-csprng-clock-crash-process-fork.png) | 10 | `CCRandomGenerateBytes` `Csprng` · `MonotonicClock` · 락프리 `ForkGuard` · `rfind(')')` `ProcessInspector` · 64 KiB `SigAltStack` · 명시 `AtomicFs` |
| **043** | `crates/synop-hal/src/cpu/driver.rs` | [puml](puml/043-cpu-driver-topology-and-core-partitions.puml) | [png](rendered/043-cpu-driver-topology-and-core-partitions.png) | 9 | Dyn-compatible `CpuDevice`(0 `E0191`) · 3-파티션 `CorePartition` · `Option<AffinityMask>`(`< 3`c QoS 폴백) · Drop-Safe `CpuBuffer` |
| **044** | `crates/synop-hal/src/cpu/pool.rs` | [puml](puml/044-cpu-isolated-work-stealing-pool-and-deque.puml) | [png](rendered/044-cpu-isolated-work-stealing-pool-and-deque.png) | 9 | 64B SBO `PoolTask`(락 외부 `run`/`drop`) · `[AtomicU64; 8]` TSan/Miri 무경합 `ChaseLevRing` · `O(1)` `WorkerTlsGuard` · `IsolatedWorkStealingPool` |
| **045** | `crates/synop-hal/src/cpu/dispatch.rs` | [puml](puml/045-cpu-cost-dispatcher-sync-barrier-and-waiter.puml) | [png](rendered/045-cpu-cost-dispatcher-sync-barrier-and-waiter.png) | 8 | 루프라인 `AdaptiveCostDispatcher` · 3-상태 스택 `SyncBarrier`(`wake_phase_done` + Dekker `SeqCst` + `Drop::wait()`) · 50μs `WorkerParker` |
| **046** | `crates/synop-hal/src/cpu/stream.rs` | [puml](puml/046-cpu-async-stream-queue-and-compiled-kernel.puml) | [png](rendered/046-cpu-async-stream-queue-and-compiled-kernel.png) | 8 | 64b `CpuEventTimeline`(D6 `Pooled` 비블로킹 continuation) · Vyukov MPSC `CpuStreamQueue` · NT-store `CpuCopyEngine` · `CpuCompiledKernel` |
| **047** | `crates/synop-hal/src/cpu/numa_alloc.rs` | [puml](puml/047-cpu-numa-slab-allocator-and-first-touch.puml) | [png](rendered/047-cpu-numa-slab-allocator-and-first-touch.png) | 7 | 32-클래스 `NumaSlabPool` · 2 MiB THP 병렬 `FirstTouchInitializer` · `WorkerScratchArena`/`ArenaLease<'a>` · `DeferredCpuBuf` 회수 |
| **048** | `crates/synop-hal/src/cpu/simd.rs` | [puml](puml/048-cpu-simd-dispatch-denormal-and-isa-backends.puml) | [png](rendered/048-cpu-simd-dispatch-denormal-and-isa-backends.png) | 11 | 다운그레이드 전용 `IsaCapabilityProbe`(`PalEnvReader`) · 64b `FPCR`/`MXCSR` `DenormalGuard` · `&'static SimdKernelVTable` · 안정 `asm!` `VlaSveRvvBackend` |
| **049** | `crates/synop-hal/src/cpu/blis.rs` | [puml](puml/049-cpu-blis-gemm-2d-attention-and-fused-dequant.puml) | [png](rendered/049-cpu-blis-gemm-2d-attention-and-fused-dequant.png) | 11 | 5-루프 `BlisGemmEngine` · L2 `B_pack` 온더플라이 `FusedDequantPacker` · `CpuScaledGemmRunner` · 128B `OnlineSoftmaxTileState` 2D `CpuTiledAttention2D` |
| **050** | `crates/synop-hal/src/cpu/kernels.rs` | [puml](puml/050-cpu-domain-kernels-fft-spike-spmm-deform-sort.puml) | [png](rendered/050-cpu-domain-kernels-fft-spike-spmm-deform-sort.png) | 9 | 7종 1급 도메인 커널(Stockham FFT · Add-Only SpikeMatMul · Degree `gSpMM`/`gSDDMM` · Zero-`im2col` Deform · ScanSort · 3-모드 TemporalScan · RaggedEmbed) |

## Remaining Legacy Baseline View (1 View Pending Decomposition into Part 8)

| 파일 | PlantUML | PNG | 승계 대상 |
| :--- | :---: | :---: | :--- |
| `02-inspect-platform-class` | [puml](puml/02-inspect-platform-class.puml) | [png](rendered/02-inspect-platform-class.png) | Part 8 `142`–`154` (`synop-inspect` 13종)로 정밀 승격 교체 예정 |

## 10-Part Master Class Roadmap (`001`–`206`, 1,872 Concrete Types)

- **Part 1 (`001`–`036`, 36장 · 305타입)**: Foundation (`synop-dtype`, `synop-opschema` 코어 + 14연산 도메인, `synop-opschema-macros`, `xtask/codegen` 4-언어 이미터) — **✅ `36/36` 완료 (100%)**
- **Part 2 (`037`–`050`, 14장 · 131타입)**: L0 HAL Part 1 (`synop-hal::pal` 3-OS 방화벽 + `synop-hal::cpu` 1급 병렬 CPU) — **✅ `14/14` 완료 (100%)**
- **Part 3 (`051`–`071`, 21장 · 198타입)**: L0 HAL Part 2 (`synop-hal::{core, sync, registry}` + 7개 독립 드라이버 + `coll` 집합/Symmetric/RDMA/Rendezvous) — *다음 예정*
- **Part 4 (`072`–`091`, 20장 · 191타입)**: L1 Compute (`synop-compute::{op_registry, graph, memory, mesh}`)
- **Part 5 (`092`–`105`, 14장 · 129타입)**: L2 Tensor (`synop-tensor` 독립 텐서·팩토리·인덱싱·BLAS·Linalg·Sparse·등변·FFT)
- **Part 6 (`106`–`121`, 16장 · 166타입)**: L3a NN Modules & State (`synop-nn::{state, module}` 전 레이어군·손실함수)
- **Part 7 (`122`–`141`, 20장 · 188타입)**: L3a Autograd & JIT/AOT (`synop-nn::{autograd, jit}` + 7타깃 백엔드 코드젠 이미터)
- **Part 8 (`142`–`154`, 13장 · 120타입)**: L3b Inspect (`synop-inspect::{session, param_grad, ext}`)
- **Part 9 (`155`–`186`, 32장 · 273타입)**: L4 `synop-model` · L5 `synop-serve` · L6 `synop-framework` · `synop` Facade
- **Part 10 (`187`–`206`, 20장 · 171타입)**: Interop-1 `synop-translate` · Interop-2 `synop-ffi` Core + 4-언어 개별 바인딩 + `synop-web` WASM

전체 206종 모듈 매핑 및 Gate 0 규칙은 [10-class-architecture.md](../../10-class-architecture.md)를 참조한다.
