# 디퓨전 및 비디오 멀티모달 생성

텍스트·이미지·비디오를 함께 다루는 DiT/MMDiT 생성 파이프라인의 핵심 블록 조합입니다.

---

## 3D 비디오 튜브릿 패치화 및 복원

```python
import synop
from synop import nn

patch_embed = nn.PatchEmbed3d(in_channels=3, d_model=16, patch_size=(2, 2, 2), seed=13)
unpatchify = nn.Unpatchify3d(d_model=16, out_channels=3, patch_size=(2, 2, 2), seed=17)

video = synop.Tensor.ones([1, 3, 4, 4, 4])
tokens, coords = patch_embed.forward(video)
reconstructed = unpatchify.forward(tokens, (2, 2, 2))
print("tokens:", tokens.shape, "coords:", len(coords), "recon:", reconstructed.shape)
```

---

## 타임스텝 임베딩 · CFG · 3D 업샘플링

```python
import synop
from synop import nn

temb = nn.SinusoidalTimestepEmbed(freq_dim=8, d_out=16, seed=19)
t_vec = temb.forward([0.0, 0.5, 1.0])

uncond = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
cond = synop.Tensor.from_list([3.0, 4.0, 5.0, 6.0], [2, 2])
guided = nn.cfg_combine(uncond, cond, 2.5)  # uncond + 2.5 * (cond - uncond)

deconv3d = nn.ConvTranspose3d(2, 4, kernel_size=(2, 2, 2), stride=(2, 2, 2), seed=11)
up = deconv3d.forward(synop.Tensor.ones([1, 2, 2, 2, 2]))
print("t_vec:", t_vec.shape, "guided:", guided.shape, "up:", up.shape)
```

---

## 2-GPU CFG 병렬화

조건/무조건 분기를 두 GPU에서 동시에 계산할 때는 `dist.CfgParallelExecutor`로 디바이스 간 `AllGather`와 CFG 결합을 한 번에 수행할 수 있습니다.
