# TurboQuant 3·4비트 KV 캐시 압축

TurboQuant는 무작위 직교 회전과 Lloyd-Max 스칼라 양자화(및 1비트 QJL 잔차 보정)로 블록별 min/max 메타데이터 없이 KV 캐시를 압축하는 온라인 기법입니다.

---

## Python 라운드트립 및 내적 검증

```python
import math
from synop import dtype

x = [math.sin(i * 0.13) + (12.0 if i == 7 else 0.0) for i in range(128)]
reconstructed, norm, packed_bytes = dtype.turboquant_mse_roundtrip(x, bits=3, seed=42)
print(f"norm={norm:.4f}, packed={packed_bytes}B, len={len(reconstructed)}")
```

---

## Rust에서 `PagedKvPool`에 바로 적용하기

```rust
use synop_hal::{DeviceHandle, DeviceId, DeviceKind};
use synop_serve::{KvBlockQuantDesc, PagedKvPool};

let dev = DeviceHandle::new(DeviceKind::CPU, DeviceId(0));
let qdesc = KvBlockQuantDesc::turboquant_3bit(16, 8, 128, 32)?;
let pool = PagedKvPool::new(dev, qdesc, 2048)?;
```

- `head_dim`은 2의 거듭제곱이어야 합니다(`96`처럼 2의 거듭제곱이 아니면 오류를 반환합니다).
- 3비트와 4비트는 서로 다른 `quant_fingerprint`를 가지므로 `PrefixRadixCache`에서 섞이지 않습니다.
