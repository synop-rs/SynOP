# C++20 및 C99 통합 가이드

네이티브 엔진·임베디드·고성능 서버 환경에서는 `crates/synop-ffi`가 제공하는 **순수 C99 ABI** 헤더와 **C++20 RAII 래퍼** (`cpp/include/synop/*.hpp`)를 사용합니다.

---

## 빌드 산출물과 헤더 위치

- Rust FFI 라이브러리 빌드:

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
```

- 헤더 디렉터리: `cpp/include/synop/`
  - C99 헤더: `synop_c_*.h`
  - C++20 래퍼: `tensor.hpp`, `compute.hpp`, `nn.hpp`, `serve.hpp`, `dtype.hpp`, `dist.hpp`, `hal.hpp`, `framework.hpp` 등

---

## `-fno-exceptions -fno-rtti` 환경 설계

C++20 래퍼는 예외나 RTTI를 사용하지 않고 `Expected<T>`(`cpp/include/synop/expected.hpp`)로 오류 상태를 반환합니다.

```cpp
#include <synop/tensor.hpp>
#include <synop/compute.hpp>

int main() {
    auto a = synop::Tensor::from_f32_finite({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
    if (!a) return 1;
    // 스코프를 벗어나면 소멸자가 대응하는 synop_*_free()를 자동 호출합니다.
    return 0;
}
```

---

## C99 직접 호출 시 체크리스트

1. 모든 생성 함수(`synop_*_new`)가 반환한 핸들은 반드시 대응하는 `synop_*_free`로 해제합니다(`NULL` 전달은 안전한 no-op입니다).
2. 반환 상태 코드(`SynopStatus`)가 `SYNOP_OK`인지 확인한 뒤 출력 포인터를 읽습니다.
3. Rust 패닉은 `ffi_guard`에서 포착되어 상태 코드와 스레드 로컬 오류 버퍼로 변환되므로 C/C++ 경계를 넘지 않습니다.
