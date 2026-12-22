# 단백질 3D 구조 모델: IPA · Triangle Attention · FAPE

AlphaFold2 / RFdiffusion 계열의 SE(3) 불변 3D 기하 어텐션과 구조 손실 함수(`fape_loss`) 사용법입니다.

---

## FAPE (Frame Aligned Point Error) 손실 계산

```python
from synop import nn

identity_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
zero_trans = [0.0, 0.0, 0.0]

true_pts = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
pred_pts = [[4.0, 2.0, 3.0], [7.0, 5.0, 6.0]]  # x축 방향으로 3.0 이동

loss = nn.fape_loss(
    [identity_rot], [zero_trans],
    [identity_rot], [zero_trans],
    pred_pts, true_pts,
    clamp_dist=10.0,
    length_scale=10.0,
    eps=0.0,
)
print(f"fape_loss={loss:.4f}")  # 0.3000
```

---

## 주요 구조 모듈 (`synop.nn`)

- `nn.InvariantPointAttention` — 잔기 로컬 강체 프레임 기반 3D 점 거리 어텐션
- `nn.TriangleAttention` — 쌍(pair) 표현 `[N, N, C_z]`에 대한 축별 어텐션
- `nn.TriangleMultiplicativeUpdate` — Outgoing / Incoming 게이트 삼각 업데이트
- 3D 좌표는 정밀도 손실을 막기 위해 FP32 유지를 권장합니다.
