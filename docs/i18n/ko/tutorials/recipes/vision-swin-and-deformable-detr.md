# 비전 모델: Swin 윈도우 어텐션과 Deformable DETR

고해상도 이미지 처리에서는 전역 Self-Attention의 $O(N^2)$ 비용을 줄이기 위해 윈도우 분할이나 희소 참조점 샘플링을 사용합니다.

---

## Swin Window Attention

```python
import synop
from synop import nn

attn = nn.SwinWindowAttention(d_model=16, n_heads=2, window_size=2, shift_size=0, seed=42)
x = synop.Tensor.ones([1, 4, 4, 16])
out = attn.forward(x)
print("swin out:", out.shape)
```

---

## Multi-Scale Deformable Attention (Deformable DETR)

다중 스케일 특징 맵에서 참조점 주변의 소수 포인트만 샘플링합니다.

```python
import synop
from synop import nn

msda = nn.MultiScaleDeformableAttention(d_model=8, n_levels=2, n_heads=2, n_points=2, seed=7)
query = synop.Tensor.ones([1, 3, 8])
ref_points = synop.Tensor.from_list([0.5] * (1 * 3 * 2 * 2), [1, 3, 2, 2])
input_flatten = synop.Tensor.ones([1, 6, 8])  # (2*2) + (1*2) = 6

out = msda.forward(query, ref_points, input_flatten, [(2, 2), (1, 2)])
print("msda out:", out.shape)
```
