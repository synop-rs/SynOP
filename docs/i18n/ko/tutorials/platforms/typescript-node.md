# TypeScript / Node.js 통합 가이드

`@synop-rs/synop`은 순수 C **Node-API v9** (`crates/synop-node`) 애드온으로 V8 C++ 헤더나 `node-gyp` 없이 Node.js 20+ / Bun / Deno에서 동작합니다.

---

## 빌드 및 테스트

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
cd ts && npm run build && npm test
```

---

## 기본 사용과 메모리 해제 (`using`)

모든 네이티브 핸들은 TC39 `using` / `[Symbol.dispose]()`를 지원해 스코프를 벗어나는 즉시 Rust 메모리를 해제합니다.

```ts
import { NormChecker, Tensor } from "@synop-rs/synop";

using a = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [2, 2]);
using b = Tensor.fromFloat32Array(new Float32Array([5, 6, 7, 8]), [2, 2]);
using c = a.matmul(b);
console.log(c.shape, c.toFloat32Array());
```

전체 실행 예제는 `examples/typescript/minimal_inference.ts`에서 확인할 수 있습니다.

---

## HTTP 추론 API 서버로 붙일 때

- 요청 본문의 숫자 배열은 `Float32Array`로 받아 복사 횟수를 줄입니다.
- 핸들러 내부에서 생성한 임시 `Tensor`는 반드시 `using` 블록 안에 두어 장시간 실행 서버의 메모리 누적을 방지합니다.
- 서브패스 임포트(`@synop-rs/synop/dtype`, `@synop-rs/synop/compute`, `@synop-rs/synop/dist` 등)는 `ts/package.json`의 `exports`에 정의되어 있습니다.
