# 05. NaN · Inf 안전성 실습

딥러닝 학습이 한 번 `NaN`이나 `Inf`에 오염되면 그 뒤의 모든 가중치 업데이트가 조용히 망가집니다.
이 문서에서는 **일부러 잘못된 값(`NaN`, `Inf`)을 넣어 보고 SynOP이 가중치 갱신 전에 차단·진단하는 과정**을 실습합니다.

---

## 1. 입력 슬라이스 즉시 검증

```python
from synop._core import dtype as dtype_core

# 정상 값: 통과
dtype_core.validate_slice_f32([1.0, 2.0, 0.5, 1.5])

# 비유한 값: 즉시 예외로 차단
try:
    dtype_core.validate_slice_f32([1.0, float("nan"), 0.5])
except Exception as err:
    print("차단됨:", err)
```

---

## 2. 학습 지표 감시 콜백 (`DiagnosticsCallback`)

`framework.DiagnosticsCallback`을 학습 루프에 붙이면 매 스텝 손실과 기울기 노름의 급등·비유한 값을 자동으로 감지하고, `stop_on_critical=True`일 때 즉시 학습을 멈춥니다.

```python
from synop import framework

cb = framework.DiagnosticsCallback(
    model_name="safety_lab",
    every_n_steps=1,
    max_history=16,
    spike_z_threshold=4.0,
    stop_on_critical=True,
)
chain = framework.CallbackChain()
chain.push_diagnostics(cb)

print("정상 스텝:", chain.emit_step_end(1, 0.5, {"grad_norm": 1.0}))   # "continue"
print("NaN 스텝:", cb.on_step_end(2, {"loss": float("nan")}))          # "stop"
print(cb.export_latest_markdown())
```

---

## 3. 하드웨어·CUDA DType 호환성 점검

구형 GPU에서 지원하지 않는 정밀도(예: Volta에서 `bf16`, Ampere에서 `fp8`)를 요청하면 충돌 전에 안전한 폴백 정밀도를 제안받거나 즉시 오류로 중단할 수 있습니다.

```python
from synop import dist

volta = dist.RuntimeSystemProfile.from_cuda(7, 0, (12, 4), (2, 24))
rep = dist.resolve_dtype_rank(volta, "bf16", "auto_fallback")
print("fallback:", rep.was_fallback, "compute:", rep.resolved_compute, "grad_scaler:", rep.recommend_grad_scaler)
```

---

## 다음 단계

- [06. 데이터셋과 미니배치 파이프라인](06-dataset-and-dataloader.md)
