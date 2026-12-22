# LLM 로컬 서빙과 Paged KV · Prefix 캐시

긴 프롬프트가 반복되는 LLM 서빙 환경에서는 KV 캐시의 메모리 단편화와 중복 prefill 연산을 줄이는 것이 핵심입니다.

---

## 기본 구성 요소

| 클래스 | 역할 |
| :--- | :--- |
| `serve.KvBlockQuantDesc` | KV 블록 크기·헤드·양자화 포맷 및 지문(`quant_fingerprint`) 정의 |
| `serve.PagedKvPool` | 고정 크기 블록 단위로 KV 메모리를 할당·재사용 |
| `serve.PrefixRadixCache` | 동일한 앞부분 프롬프트의 KV 블록을 요청 간에 안전하게 공유 |
| `serve.ContinuousBatchScheduler` | prefill과 decode 요청을 한 배치로 스케줄링 |

---

## Python 최소 구성

```python
from synop import serve

qdesc = serve.KvBlockQuantDesc.dense_f32(
    page_size_tokens=16,
    num_kv_heads=8,
    head_dim=64,
    num_layers=4,
)
pool = serve.PagedKvPool(qdesc, total_blocks=256)
prefix_cache = serve.PrefixRadixCache(pool, qdesc, max_cached_pages=128)
print("blocks:", pool.total_blocks)
```

---

## 체크리스트

- 서로 다른 양자화 포맷(`F32`, `FP8`, `TurboQuant`)이 같은 캐시를 공유하지 않도록 `quant_fingerprint`가 자동 분리됩니다.
- Rust에서는 `synop_serve::CompiledServingRunner`로 `DTypeCompatibilityResolver`와 `TieredJitEngine`을 함께 묶어 실행할 수 있습니다.
