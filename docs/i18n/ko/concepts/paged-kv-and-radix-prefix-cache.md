# `PagedKvPool`과 `PrefixRadixCache`

:::tldr
- **목표** | 연속 KV 사전 할당이 왜 VRAM의 60~80%를 낭비하는지, 그리고 SynOP이 `PagedKvPool`과 `PrefixRadixCache`로 동시 요청 간 시스템 프롬프트를 안전하게 공유하는 원리를 이해합니다.
- **파이프라인** | `AdmissionRequest` -> `PrefixRadixCache::match_prefix_and_fork` -> `PagedKvBlockTable` (O(1) CoW 리스) -> `PagedKvPool` -> `evict_lru_pages` (OOM 우선순위 `8`)
- **보장** | 순수 추론 전용(`synop-serve`, INV-5), 충돌 방지 4튜플 `RadixEdgeKey`, RAII DMA 핀 봉인(`PageLeaseGuard` / `RadixEvictionGuard`), 고정 레이아웃 POD 영수증(`16B`/`32B`/`48B`/`64B`).
:::

---

## 1. 블록 페이징 KV 메모리와 공유 프리픽스

자기회귀 서빙은 활성 시퀀스마다 과거 키·값 벡터를 보관합니다. `max_seq_len` 크기의 연속 버퍼를 미리 잡아 두면 대부분의 VRAM이 비어 있거나 외부 단편화에 묶입니다.

`synop-serve`는 물리 KV 저장소와 논리 시퀀스 순서를 분리합니다. `PagedKvPool`이 고정 크기 물리 블록을 관리하고, `PrefixRadixCache`가 재사용 가능한 프롬프트 블록을 인덱싱해 메모리 복사 없이 동일한 시스템 프롬프트를 공유합니다.

:::cards
@card [풀] `PagedKvPool` (`core/kv.rs`)
4바이트 `PagedBlockId`로 식별되는 CPU/GPU `DenseTensor` 기반 고정 토큰 블록을 관리합니다. `KvQuantKind`(`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`)와 OOM 사다리 우선순위 `48`을 지원합니다.

@card [테이블] `PagedKvBlockTable` 및 `KvPageEntry`
정확히 16바이트인 `#[repr(C)]` `KvPageEntry`로 각 시퀀스의 논리 토큰 페이지를 물리 블록에 매핑합니다. 제로카피 `cow_fork()`와 32바이트 `KvRewindReceipt`를 반환하는 `truncate_to_tokens()` 롤백을 제공합니다.

@card [래딕스] `PrefixRadixCache` (`core/prefix_radix.rs`)
커밋된 KV 페이지 블록을 래딕스 트리에 인덱싱해 요청 간 프리픽스 재사용과 페이지당 O(1) CoW 리스 포크를 제공합니다. OOM 복구 사다리 우선순위 `8`로 동작해 `PagedKvPool`(우선순위 `48`)보다 먼저 회수됩니다.

@card [격리] `RadixEdgeKey` 및 가드
모든 엣지를 4튜플 `(page_tokens, adapter_slot_id, mm_hash, quant_fingerprint)`로 키잉합니다. `PageLeaseGuard`와 RAII `RadixEvictionGuard`로 진행 중인 DMA 페이지 축출을 차단하며, 64바이트 `PrefixCacheMetrics` 스냅샷을 노출합니다.
:::

```mermaid
flowchart TD
    subgraph REQ["동시 요청 (동일 시스템 프롬프트)"]
        R1["요청 A<br/>adapter 0 + 시스템 + 사용자 A"]:::copper
        R2["요청 B<br/>adapter 0 + 시스템 + 사용자 B"]:::copper
        R3["요청 C<br/>adapter 7 (LoRA) + 시스템 + 사용자 C"]:::copper
    end

    subgraph RADIX["PrefixRadixCache (OOM 우선순위 8)"]
        KEY["4튜플 RadixEdgeKey<br/>tokens + adapter_slot_id + 32B ModalityHash + quant_fingerprint"]:::teal
        ROOT["공유 프리픽스 노드<br/>adapter 0 + 시스템 블록"]:::teal
        ISO["격리된 노드<br/>adapter 7 + 시스템 블록"]:::teal
        MET["PrefixCacheMetrics (64B POD)<br/>히트/미스 토큰 + 축출 + DMA 핀 차단"]:::teal
    end

    subgraph POOL["PagedKvPool (OOM 우선순위 48)"]
        B0["물리 블록 #12<br/>ref_count = 2 (공유)"]
        B1["물리 블록 #19<br/>전용 꼬리 (요청 A)"]
        B2["물리 블록 #24<br/>전용 꼬리 (요청 B)"]
        B3["물리 블록 #31<br/>격리된 LoRA 블록 (요청 C)"]
    end

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY -->|"adapter 0 히트"| ROOT
    KEY -->|"adapter 7 격리"| ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
    RADIX --> MET
```

---

## 2. 왜 연속 사전 할당이 VRAM의 60~80%를 낭비하는가?

정적 서빙 엔진은 각 요청 버퍼를 모델 최대 컨텍스트 길이(예: 4K 또는 32K 토큰)로 미리 확보합니다. 실제 트래픽은 짧은 질의와 중간 대화가 섞여 있어 예약 공간 대부분이 요청 종료까지 비어 있습니다.

동적 할당자가 도착 시점의 정확한 크기를 요청해도 완료 시점 차이로 VRAM 곳곳에 비연속 빈틈이 생깁니다. 이 빈틈은 긴 신규 시퀀스를 수용하지 못해 내부·외부 단편화 합산 60~80% 낭비를 유발합니다.

:::compare
@col bad 시퀀스별 연속 사전 할당
- 128토큰만 생성하고 끝나도 요청마다 `max_seq_len` 바이트를 예약합니다.
- 미사용 꼬리 예약과 가변 길이 단편화로 VRAM의 60~80%가 낭비됩니다.
- 동일한 시스템 프롬프트를 동시 사용자 요청마다 중복 계산합니다.
- 토큰 ID만 해시하는 프리픽스 캐시는 테넌트·정밀도 간 오염 위험이 있습니다.

@col good `PagedKvPool` + `PrefixRadixCache`
- 토큰 증가에 따라 물리 `PagedBlockId` 페이지를 지연 할당해 외부 단편화를 제거합니다.
- 페이지당 O(1) `match_prefix_and_fork()` CoW 리스로 시스템 프롬프트를 공유합니다.
- 4튜플 `RadixEdgeKey`(`tokens`, `adapter_slot_id`, 32B `ModalityHash`, `quant_fingerprint`)로 엣지를 격리합니다.
- 축출 시 `dma_pin_count`를 준수하고 핀된 되감기는 `FLAG_DEFERRED_REWIND`로 지연 표시합니다.
:::

---

## 3. 수명 주기: 프리픽스 히트, CoW 포크, 커밋, DMA 안전 축출

요청이 도착하면 `PrefixRadixCache::match_prefix_and_fork()`가 토큰 페이지 단위로 래딕스 트리를 순회합니다. 일치하는 엣지는 KV 바이트를 복사하지 않고 참조 카운트만 올려 `PagedBlockLease`를 반환합니다.

요청의 LoRA `adapter_slot_id`, 멀티모달 `ModalityHash`, `KvBlockQuantDesc::quant_fingerprint()` 중 하나라도 다르면 경계에서 매칭을 중단합니다. 이를 통해 교차 LoRA, 교차 멀티모달, 교차 정밀도 KV 오염을 원천 차단합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant)
    alt 프리픽스 히트 (동일 4튜플 RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else 캐시 미스 (신규 접미사 페이지)
        Sched->>Pool: alloc_block() -&gt; PagedBlockLease
        Pool-->>Table: append_private_leases(new_leases)
    end
    Note over Radix,Pool: 프리필/디코드가 전체 페이지를 커밋한 뒤:
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Note over Radix,Pool: 메모리 압박 시 (OOM 우선순위 8 우선 회수):
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes)
    Radix->>Pool: can_evict_prefix_block(block_id)?
    alt active_seq_refs == 0 and dma_pin_count == 0
        Radix->>Pool: PagedBlockLease 드롭 (물리 블록을 자유 풀로 반환)
    else DMA 핀 유지 중
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 4. 운영 보장 및 축출 순서

:::steps
#### 1. 캐싱 전 양자화 레이아웃 검증
`KvBlockQuantDesc::dense_f32`는 2의 거듭제곱 `page_size_tokens`와 0이 아닌 헤드·차원·레이어 수를 강제합니다. 산출된 32비트 `quant_fingerprint()`는 곧바로 `RadixEdgeKey`에 투입됩니다.

#### 2. CoW 리스로 읽기 전용 프리픽스 블록 공유
`PagedKvBlockTable::attach_prefix_leases()`는 공유 항목에 `KvPageEntry::FLAG_SHARED_PREFIX`를 기록합니다. `cow_fork()` 호출은 VRAM 페이지를 복제하지 않고 분기 시퀀스용 리스만 복제합니다.

#### 3. 진행 중 DMA 전송의 축출 보호
`PagedBlockLease::acquire_dma_pin()`은 호스트 스왑이나 분리 전송 동안 `dma_pin_count`를 올립니다. `evict_lru_pages()`는 `RadixEvictionGuard`로 봉인되었거나 `dma_pin_count`가 0이 아닌 노드를 건너뜁니다.

#### 4. 활성 풀 압박 전 프리픽스 캐시 우선 회수
OOM 압박 시 `PrefixRadixCache`(`OOM_PRIORITY = 8`)가 유휴 LRU 리프 페이지를 먼저 축출합니다. 활성 `PagedKvPool` 할당(`OOM_PRIORITY = 48`)은 프리픽스 회수가 끝난 뒤에만 압박받습니다.
:::

---

## 5. 고정 레이아웃 POD 및 상수 레퍼런스

:::details `synop-serve` KV 풀 및 프리픽스 캐시 매트릭스
| 심볼 | 크기 / 값 | 용도 / 레이아웃 보장 |
| :--- | :--- | :--- |
| `PagedBlockId` | `4`바이트 | `PagedKvPool` 내 `#[repr(transparent)]` `u32` 물리 페이지 식별자. |
| `PageLeaseKind` / `KvQuantKind` | 각 `1`바이트 | `#[repr(u8)]` DMA 방향 및 KV 정밀도 판별자. |
| `KvPageEntry` | `16`바이트 | `#[repr(C)]` 페이지 테이블 엔트리 (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`). |
| `KvRewindReceipt` | `32`바이트 | 즉시 회수 및 지연 핀 페이지를 추적하는 `#[repr(C)]` 투기적 롤백 영수증. |
| `KvBlockQuantDesc` | `48`바이트 | `quant_fingerprint()`를 산출하는 `#[repr(C)]` 레이아웃·양자화 기술자. |
| `SeqLayerReady` | `64`바이트 | `ContinuousBatchScheduler`에 전달되는 `#[repr(C)]` 순수 C99 POD 알림. |
| `PrefixCacheMetrics` | `64`바이트 (`align 8`) | 조회 수, 히트·미스 토큰, 축출 수, DMA 핀 차단을 담는 `#[repr(C)]` 스냅샷. |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | 8단계 OOM 복구 사다리에서 가장 먼저 회수되는 1순위 계층. |
| `PagedKvPool::OOM_PRIORITY` | `48` | 유휴 프리픽스 페이지 회수 전까지 보호되는 후순위 계층. |
:::
