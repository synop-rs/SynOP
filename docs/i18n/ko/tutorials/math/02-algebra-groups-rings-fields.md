# 02. 대수학 1 — 유한체 · 잉여환과 3D 리 군(SO3 · SE3)

이 장에서는 SynOP Layer 1(`synop.algebra`)이 제공하는 이산 대수 구조(**유한체 `PrimeField`**, **잉여환 `ModRing`**)와 연속 대칭 군(**3D 회전군 `SO3`**, **3D 강체변환군 `SE3`**)의 사용법을 다룹니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **유한체 `PrimeField(p)` ($\mathbb{F}_p$)** | 소수 $p$에 대해 $\{0, 1, \dots, p-1\}$ 위에서 덧셈·뺄셈·곱셈뿐 아니라 0이 아닌 모든 원소의 **곱셈 역원**($a \cdot a^{-1} \equiv 1 \pmod p$)이 항상 존재하는 체입니다. |
| **잉여환 `ModRing(m)` ($\mathbb{Z}/m\mathbb{Z}$)** | 합성수 $m$에서도 정의되는 모듈러 덧셈·곱셈 환입니다. 양자화 인덱스·해시·주기적 위상 계산 등에 쓰입니다. |
| **리 군 `SO3` ($SO(3)$)** | 3차원 공간의 회전 전체가 이루는 군입니다. 행렬 $R \in \mathbb{R}^{3 \times 3}$가 $R^\top R = I$, $\det(R) = +1$을 만족합니다. |
| **리 대수 $\mathfrak{so}(3)$와 `exp_map` / `log_map`** | 3D 회전축·회전각 벡터 $\omega \in \mathbb{R}^3$를 회전 행렬 $R = \exp([\omega]_\times) \in SO(3)$로 보내는 것이 `exp_map`, 반대로 회전 행렬에서 회전 벡터를 꺼내는 것이 `log_map`입니다. |
| **강체변환군 `SE3` ($SE(3)$)** | 회전 $R \in SO(3)$와 평행이동 $t \in \mathbb{R}^3$의 반직접곱(semidirect product)으로, 3D 점 $p$에 $T \cdot p = R p + t$로 작용합니다. 로보틱스·단백질 3D 구조(`Rigid3D`)의 기본 군입니다. |

---

## 2. SynOP API 구성 (`synop.algebra`)

| 클래스 | 주요 메서드 | 용도 |
| :--- | :--- | :--- |
| `algebra.PrimeField(p)` | `add`, `sub`, `mul`, `inv`, `pow` | 유한체 정확 연산(부동소수점 오차 0) |
| `algebra.ModRing(m)` | `add`, `sub`, `mul` | 모듈러 환 연산 |
| `algebra.SO3` | `exp_map(omega)`, `log_map()`, `act(vec)`, `compose(other)`, `inverse()` | 3D 회전과 접공간 매핑 |
| `algebra.SE3(rot, trans)` | `act(pt)`, `compose(other)`, `inverse()` | 3D 강체 자세(pose) 합성 |

---

## 3. 실전 코드 예제

전체 실행 가능 스크립트: `examples/python/03_algebra_and_geometry.py`

```python
import math
from synop import algebra

# 1. 유한체 F_17: 소수 법에서 곱셈 역원과 페르마 소정리 확인
fp = algebra.PrimeField(17)
inv5 = fp.inv(5)
print(f"F_17: 5^-1 = {inv5}, 5 * 5^-1 mod 17 = {fp.mul(5, inv5)}")
print(f"F_17: (12 + 9) mod 17 = {fp.add(12, 9)}, 3^16 mod 17 = {fp.pow(3, 16)}")

# 2. 잉여환 Z/12Z
ring = algebra.ModRing(12)
print(f"Z/12Z: (7 + 8) mod 12 = {ring.add(7, 8)}, (5 * 5) mod 12 = {ring.mul(5, 5)}")

# 3. SO(3) 회전: z축으로 45도(pi/4) 회전을 두 번 적용하면 90도(pi/2)
r1 = algebra.SO3.exp_map([0.0, 0.0, math.pi / 4.0])
r2 = algebra.SO3.exp_map([0.0, 0.0, math.pi / 4.0])
v_rot = r2.act(r1.act([1.0, 0.0, 0.0]))
print("SO3 90deg 회전 결과:", [round(x, 6) for x in v_rot])

# 4. SE(3) 강체 변환: 회전 + 평행이동 합성
t1 = algebra.SE3(r1, [1.0, 0.0, 0.0])
t2 = algebra.SE3(r2, [0.0, 2.0, 0.0])
p_out = t2.act(t1.act([1.0, 0.0, 0.0]))
print("SE3 순차 변환 결과:", [round(x, 6) for x in p_out])
```

실행 결과 (검증 완료):

```text
F_17: 5^-1 = 7, 5 * 5^-1 mod 17 = 1
F_17: (12 + 9) mod 17 = 4, 3^16 mod 17 = 1
Z/12Z: (7 + 8) mod 12 = 3, (5 * 5) mod 12 = 1
SO3 90deg 회전 결과: [0.0, 1.0, 0.0]
SE3 순차 변환 결과: [0.707107, 3.707107, 0.0]
```

---

## 4. 자주 만나는 함정과 체크리스트

- **`PrimeField`에 합성수 입력**: `PrimeField(12)`처럼 소수가 아닌 법을 넣으면 생성 시점에서 거부됩니다. 합성수 모듈러 연산은 반드시 `ModRing(m)`을 사용합니다.
- **회전 합성 순서(비교환성)**: 3D 회전 $R_2 R_1$과 $R_1 R_2$는 일반적으로 다릅니다. 벡터 $v$에 $R_1$을 먼저 적용하고 $R_2$를 나중에 적용할 때는 `r2.act(r1.act(v))` 순서가 맞습니다.
- **`log_map`의 $\pi$ 라디안 특이점**: 회전각이 정확히 $\pi$에 가까울 때는 축 부호 모호성이 생길 수 있으므로, 연속 최적화에서는 `SO3` 자체의 곱셈 업데이트 $R_{k+1} = R_k \exp(\Delta \omega)$를 사용하는 편이 안전합니다.

---

## 관련 문서

- [이전 장: 01. 수학 단방향 DAG와 Tensor 분류 체계](01-math-dag-and-tensor-taxonomy.html)
- [다음 장: 03. 대수학 2 — AlgebraEngine 사상 합성·접기·등변성 검증](03-algebra-engine-and-equivariance.html)
- [단백질 3D 구조 예측(IPA · FAPE) 레시피](../recipes/protein-3d-ipa-and-fape.html)
