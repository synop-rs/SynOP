# `PagedKvPool`과 `PrefixRadixCache`

:::tldr
- **해결하는 문제** | LLM·멀티모달 추론 서버가 요청마다 최대 컨텍스트 길이만큼 연속 KV 캐시를 사전 할당하면 미사용 예약과 외부 단편화로 VRAM의 60~80%가 낭비됩니다. 또한 동일 시스템 프롬프트의 중복 프리필, LoRA/멀티모달/양자화 간 캐시 오염, DMA 전송 중 페이지 축출 크래시가 발생합니다.
- **통합 설계** | `synop-serve`는 물리 블록 풀(`PagedKvPool`, OOM 우선순위 `48`)과 논리 페이지 테이블(`PagedKvBlockTable`, 16B `KvPageEntry`)을 분리하고, 4튜플 격리 키(`RadixEdgeKey`) 기반의 `PrefixRadixCache`(OOM 우선순위 `8`)와 하이브리드 순환 상태 풀(`PagedStatePool`)을 결합해 제로카피 CoW 공유와 DMA 안전 축출을 보장합니다.
- **런타임·언어 지원** | 추론 전용 경계(`synop-serve`), `FP8` / `INT4` / `MLA` / **TurboQuant(3·4비트 직교 회전+QJL)** 9종 KV 레이아웃 지원, 투기적 디코딩 롤백(`KvRewindReceipt`), Prefill-Decode 분리 전송(`DisaggregatedKvTransferPort`), **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6개 개발용 언어 동등 지원.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **KV 캐시 (Key-Value Cache)**: 자기회귀 디코딩 시 이전 토큰들의 어텐션 Key·Value 벡터를 다시 계산하지 않도록 GPU 메모리에 보관해 두는 버퍼입니다. 긴 문맥과 큰 배치에서는 모델 가중치보다 KV 캐시가 VRAM을 더 많이 차지합니다.
- **내부/외부 단편화 (Fragmentation)**: 요청마다 `max_seq_len` 크기로 연속 버퍼를 미리 잡아 두면 짧은 요청이 남긴 빈 공간(**내부 단편화**)과, 요청 종료 시점이 달라 중간중간 생기는 비연속 빈틈(**외부 단편화**) 때문에 실제 사용량보다 훨씬 빨리 OOM이 납니다.
- **페이징 KV 메모리 (PagedAttention 방식)**: OS의 가상 메모리 페이지처럼 논리적 토큰 순서를 고정 크기 **물리 블록(`PagedBlockId`)**에 비연속적으로 매핑합니다. 시퀀스가 자랄 때만 블록을 하나씩 할당하므로 외부 단편화가 사라집니다.
- **래딕스 트리 프리픽스 캐시 (Radix Prefix Cache)**: 여러 요청이 공유하는 앞부분(시스템 프롬프트, RAG 공통 문서 등)을 트리 형태로 인덱싱해 두고, KV를 복사하지 않고 참조 카운트만 올려(**Copy-on-Write 리스**) 재사용하는 구조입니다.
- **DMA 핀 (`dma_pin_count`)**: 프리필-디코드 분리 전송(RDMA/NVLink)이나 호스트 오프로드 중 하드웨어가 특정 물리 블록을 직접 읽고 있을 때, 그 블록이 LRU 축출이나 롤백으로 해제되지 않도록 고정해 두는 카운터입니다.
- **하이브리드 순환 상태 (`PagedStatePool`)**: Mamba/SSM이나 선형 어텐션 모델은 토큰별 KV 대신 고정 크기 은닉 상태(recurrent state)를 유지합니다. 투기적 디코딩 롤백이나 분기(beam/tree)를 지원하려면 이 순환 상태 역시 스냅샷/CoW 포크가 필요합니다.

---

## 2. 발생하는 문제와 SynOP의 해결 방향

실무 추론 서빙에서 KV 캐시 관리가 실패하는 지점은 크게 4가지입니다.

1. **연속 사전 할당에 따른 VRAM 60~80% 낭비**: 128토큰만 생성할 요청에도 32K 토큰 버퍼를 묶어 두면 동시 처리 배치 크기가 급감합니다.
2. **동일 시스템 프롬프트의 중복 프리필**: 수백 명의 사용자가 같은 지침·툴 스키마로 요청할 때마다 앞부분 Prefill 연산을 처음부터 다시 수행해 TTFT(첫 토큰 지연)가 악화됩니다.
3. **토큰 ID만 해시하는 프리픽스 캐시의 교차 오염**: 두 요청의 텍스트 토큰이 같더라도 LoRA 어댑터, 이미지/오디오 입력(`ModalityHash`), KV 양자화 포맷(`FP8`/`INT4`/`MLA`/`TurboQuant3Bit`/`TurboQuant4Bit`)이 다르면 계산 결과가 완전히 다릅니다. 토큰만 비교해 캐시를 재사용하면 **조용한 정답 오염**이 발생합니다.
4. **비동기 전송·롤백 중 Use-After-Free**: Prefill 워커에서 Decode 워커로 KV 페이지를 DMA 전송 중이거나 투기적 디코딩(Speculative Decoding)에서 드래프트 토큰을 폐기(`truncate_to_tokens`)할 때, 핀 체크 없이 블록을 회수하면 잘못된 메모리를 읽거나 크래시가 납니다.

SynOP은 이를 `synop-serve`의 4중 메커니즘으로 해결합니다.
- **논리/물리 분리**: 16바이트 `KvPageEntry` 테이블과 `PagedKvPool`로 고정 크기 페이지를 지연 할당합니다.
- **4튜플 `RadixEdgeKey` 격리**: `(page_tokens, adapter_slot_id, 32B ModalityHash, quant_fingerprint)` 중 하나라도 다르면 프리픽스 매칭을 즉시 끊어 교차 오염을 원천 차단합니다.
- **2단계 OOM 회수 우선순위**: 메모리 압박 시 유휴 `PrefixRadixCache`(`OOM_PRIORITY = 8`)를 먼저 회수하고, 활성 시퀀스가 쓰는 `PagedKvPool`(`OOM_PRIORITY = 48`)은 마지막까지 보호합니다.
- **RAII DMA 핀 + 지연 롤백**: `RadixEvictionGuard`와 `dma_pin_count`로 전송 중 블록을 잠그고, 핀된 상태에서 롤백이 발생하면 즉시 회수하지 않고 `FLAG_DEFERRED_REWIND`로 표시해 전송 종료 후 안전하게 회수합니다.

---

## 3. 핵심 구조

:::cards
- **`PagedKvPool` (`core/kv.rs`)** | 4B `PagedBlockId` 기반 물리 페이지 풀(`OOM_PRIORITY = 48`). `UnquantizedDense`, `FP8(E4M3/E5M2/FNUZ)`, `INT4(Sym/Asym)`, `MlaCompressedLatent`, **`TurboQuant3Bit` · `TurboQuant4Bit`** 9종 KV 레이아웃과 `dma_pin_count`·`ref_count` 관리
- **`PagedKvBlockTable` & `KvPageEntry`** | 16B `#[repr(C)]` 논리→물리 매핑 엔트리. 제로카피 `cow_fork()`와 투기적 디코딩용 `truncate_to_tokens()`(32B `KvRewindReceipt` 반환) 지원
- **`PrefixRadixCache` (`core/prefix_radix.rs`)** | 4튜플 `RadixEdgeKey` 기반 공유 프리픽스 트리(`OOM_PRIORITY = 8`). 페이지당 O(1) CoW 리스 포크, `RadixEvictionGuard`, 64B `PrefixCacheMetrics` 제공
- **확장 서빙 계층 (`state_and_online.rs`, `disagg.rs`, `offload_kv.rs`)** | 하이브리드 SSM용 `PagedStatePool`, Prefill-Decode 분리 전송(`DisaggregatedKvTransferPort`), 호스트 오프로드 선행 프리페치(`OffloadedSparseKvPrefetcher`), 멀티-LoRA(`MultiLoraBatchDispatcher`) 연동
:::

```mermaid
flowchart TD
    R1["요청 A (adapter 0, 동일 시스템 프롬프트)"]:::copper
    R2["요청 B (adapter 0, 동일 시스템 프롬프트)"]:::copper
    R3["요청 C (adapter 7 LoRA, 동일 텍스트)"]:::copper
    KEY["4튜플 RadixEdgeKey: tokens + adapter_id + mm_hash + quant_fp"]:::teal
    ROOT["공유 노드 (adapter 0)"]:::teal
    ISO["격리 노드 (adapter 7)"]:::slate
    B0["물리 블록 #12 (ref_count = 2 공유)"]:::copper
    B1["물리 블록 #19 (요청 A 전용)"]:::slate
    B2["물리 블록 #24 (요청 B 전용)"]:::slate
    B3["물리 블록 #31 (요청 C LoRA 격리)"]:::slate

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY --> ROOT
    KEY --> ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
```

---

## 4. 기존 방식과 차이

:::compare
- **연속 사전 할당 / 단순 토큰 해시 캐시** | 요청당 `max_seq_len` 예약으로 VRAM의 60~80%가 낭비됩니다. 시스템 프롬프트를 매 요청마다 재계산하거나, 토큰 ID만 비교해 LoRA·멀티모달·정밀도가 다른 요청 간 KV가 섞일 위험이 있습니다.
- **`PagedKvPool` + `PrefixRadixCache`** | 실제 생성 길이만큼만 고정 크기 블록을 할당해 외부 단편화를 제거합니다. 4튜플 `RadixEdgeKey`로 테넌트·모달리티·양자화 경계를 엄격히 격리하고, `dma_pin_count`와 2단계 OOM 우선순위(`8` vs `48`)로 안전한 축출과 롤백을 보장합니다.
:::

---

## 5. 실행 흐름과 6개 개발용 언어 매핑

:::steps
1. **양자화 레이아웃 검증 및 지문 생성**: `KvBlockQuantDesc`(48B)가 `page_size_tokens`가 2의 거듭제곱인지 확인하고 32비트 `quant_fingerprint()`를 산출합니다. `KvBlockQuantDesc::turboquant_3bit()` / `turboquant_4bit()`를 선택하면 `head_dim`의 2의 거듭제곱 제약까지 함께 검증해 블록별 min/max 메타데이터 없이(`16×8×128` 기준 페이지당 `13,824 B` / `17,920 B`, FP16 대비 `~4.74×` / `~3.66×` 압축) 전용 지문을 부여하므로, 기존 FP16/FP8 프리픽스 페이지와 절대 섞이지 않습니다.
2. **프리픽스 조회 및 제로카피 포크**: `PrefixRadixCache::match_prefix_and_fork()`가 4튜플 `RadixEdgeKey`로 트리를 내려가며 일치한 페이지에 대해 KV 복사 없이 `PagedBlockLease` 참조 카운트만 올려 `FLAG_SHARED_PREFIX`로 연결합니다.
3. **신규 페이지 할당 및 커밋**: 캐시 미스 접미사 구간만 `PagedKvPool::alloc_block()`으로 새 블록을 할당해 프리필/디코드를 수행하고, 페이지가 가득 차면 `insert_committed_prefix()`로 래딕스 트리에 등록합니다.
4. **롤백 · 분리 전송 · OOM 축출**: 투기적 디코딩 실패 시 `truncate_to_tokens()`로 꼬리 블록을 즉시(또는 핀 해제 후 지연) 회수합니다. Prefill-Decode 분리 환경에서는 `DisaggregatedKvTransferPort`가 `dma_pin_count`를 올린 채 전송하며, OOM 압박 시 `PrefixRadixCache`(`OOM_PRIORITY = 8`)가 핀이 0인 유휴 리프 페이지부터 축출합니다.
5. **6개 개발용 언어 동등 호출**: `PagedKvPool`, `PrefixRadixCache`, `PagedKvBlockTable`, `KvBlockQuantDesc`, `ContinuousBatchScheduler` 등은 C99 ABI(`synop_c_serve.h`)를 통해 **Rust · Python(`synop.serve`) · TypeScript(`synop-node`) · C99/C++20(`synop/serve.hpp`) · C#/Unity(`SynOP.Serve`) · Java 23(`rs.synop.serve`)** 6개 언어에서 동일하게 제어할 수 있습니다.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant_fp)
    alt 프리픽스 히트 (동일 4튜플 RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else 캐시 미스 (신규 접미사)
        Sched->>Pool: alloc_block()
        Pool-->>Table: append_private_leases(new_leases)
    end
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes) [OOM 우선순위 8]
    alt active_seq_refs == 0 and dma_pin_count == 0
        Radix->>Pool: PagedBlockLease 해제 (자유 풀 반환)
    else DMA 핀 유지 중
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 6. 현재 제약과 주의점

- **페이지 경계 정렬**: `PrefixRadixCache`는 고정 크기 **완성된 페이지(`page_size_tokens`) 단위**로만 커밋·공유합니다. 페이지 크기를 채우지 못한 마지막 자투리(tail) 토큰 구간은 공유되지 않고 각 요청의 전용 블록에 남습니다.
- **분리 전송 백엔드**: `exec/disagg.rs`의 기본 구현인 `InProcessKvTransferBackend`는 단일 머신/프로세스 내 풀 간 전송 검증용입니다. 실제 멀티노드 RDMA/NVLink-over-IB 기반 KV 전송은 동일한 `KvTransferBackend` 트레이트 구현체를 연결해 사용합니다.
- **호스트 오프로드 지연**: `OffloadedSparseKvPrefetcher`로 CPU 호스트에 내린 페이지는 `schedule_lookahead_prefetch()`로 미리 당겨 오지 않으면 다음 어텐션 스텝에서 PCIe 전송 지연이 그대로 노출됩니다.

---

:::details 구현 명세 (고정 레이아웃 POD · 상수 · 핵심 타입 매트릭스)

| 심볼 | 크기 / 값 | 용도 및 레이아웃 보장 |
| :--- | :--- | :--- |
| `PagedBlockId` | `4B` | `PagedKvPool` 내 `#[repr(transparent)]` `u32` 물리 페이지 식별자 |
| `PageLeaseKind` / `KvQuantKind` | 각 `1B` | `#[repr(u8)]` DMA 방향 및 9종 KV 양자화 판별자(`Dense` / `FP8` 3종 / `INT4` 2종 / `MLA` / `TurboQuant3Bit` / `TurboQuant4Bit`) |
| `KvPageEntry` | `16B` | `#[repr(C)]` 페이지 테이블 엔트리(`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`) |
| `KvRewindReceipt` | `32B` | 즉시 회수 및 `FLAG_DEFERRED_REWIND` 지연 핀 페이지를 추적하는 투기적 롤백 영수증 |
| `KvBlockQuantDesc` | `48B` | `quant_fingerprint()`를 산출하는 `#[repr(C)]` 레이아웃·양자화 기술자(`turboquant_3bit` / `turboquant_4bit` 생성자 포함) |
| `SeqLayerReady` | `64B` | `ContinuousBatchScheduler`에 전달되는 `#[repr(C)]` 순수 C99 POD 알림 |
| `PrefixCacheMetrics` | `64B` (`align 8`) | 조회 수, 히트/미스 토큰, 축출 수, DMA 핀 차단 횟수를 담는 스냅샷 |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | OOM 복구 사다리에서 유휴 프리픽스 페이지를 최우선 회수 |
| `PagedKvPool::OOM_PRIORITY` | `48` | 프리픽스 회수 완료 전까지 활성 시퀀스 블록을 보호 |
| `PagedStatePool` | — | 하이브리드 SSM/선형 어텐션 순환 상태의 CoW 스냅샷·롤백·포크 관리 |
:::
