"""SynOP Math Tutorial Example 04: Space-Aware Parameters (mHC) & TensorController.

Demonstrates:
  1. Declaring `SpaceSpec` constraints on `nn.Module` parameters
     (unit sphere, probability simplex, doubly-stochastic Birkhoff polytope for mHC).
  2. Auditing parameter health and manifold membership with `TensorController.audit`.
  3. Injecting deliberate off-manifold drift and recovering via `enforce_spaces`.
  4. Running a full Space-Aware controlled training loop (`controlled_step`).
"""

from __future__ import annotations

import synop
from synop import geometry, nn, optim
from synop.controller import TensorController


class SpaceControlledMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 4, bias=True, seed=7)
        self.fc2 = nn.Linear(4, 2, bias=True, seed=13)
        # fc1 가중치(4x4)를 이중확률 행렬(mHC / Birkhoff polytope) 내재 다양체 위에 제약합니다.
        self.fc1.weight_param.space = geometry.SpaceSpec.intrinsic(
            geometry.Manifold.birkhoff(4, 60)
        )
        # fc2 가중치(2x4)는 단위 구면(L2 norm = 1) 내재 리만(intrinsic) 다양체 위에 제약합니다.
        self.fc2.weight_param.space = geometry.SpaceSpec.intrinsic(
            geometry.Manifold.sphere()
        )

    def forward(self, x: synop.Tensor) -> synop.Tensor:
        h = nn.functional.relu(self.fc1(x))
        return self.fc2(h)


def main() -> None:
    model = SpaceControlledMLP()
    controller = TensorController(model)

    print("=== 1. 초기 상태 감사(audit) 및 다양체 투영(enforce_spaces) ===")
    audit_init = controller.audit(tol=1e-4)
    print(f"초기 healthy={audit_init['healthy']}, drift_params={audit_init['drift_params']}")

    repaired = controller.enforce_spaces(tol=1e-4)
    print(f"초기 투영 복원 완료: {repaired}")

    audit_after = controller.audit(tol=1e-4)
    print(f"복원 후 healthy={audit_after['healthy']}, drift_params={audit_after['drift_params']}")

    # fc1 가중치 행/열 합 검증 (이중확률 행렬이면 모든 행합·열합이 1.0)
    w1 = model.fc1.weight.tolist()
    row_sums = [round(sum(w1[r * 4 : (r + 1) * 4]), 6) for r in range(4)]
    col_sums = [round(sum(w1[r * 4 + c] for r in range(4)), 6) for c in range(4)]
    print(f"fc1.weight(mHC) 행합={row_sums}, 열합={col_sums}")

    print("\n=== 2. Space-Aware controlled_step 학습 루프 (5 스텝) ===")
    opt = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
    x = synop.Tensor.from_list(
        [
            1.0, 0.2, -0.3, 0.5,
            -0.8, 0.9, 0.1, -0.4,
            0.3, -0.6, 1.1, 0.2,
            -0.2, -0.5, -0.9, 0.8,
        ],
        [4, 4],
    )
    targets = synop.Tensor.from_u32_list([0, 1, 0, 1], [4])

    for step in range(1, 6):
        res = controller.controlled_step(opt, x, targets, tol=1e-3)
        post = res["post_audit"]
        w2_l2 = post["per_param"]["fc2.weight"]["l2_norm"]
        print(
            f"step {step} | loss={res['loss']:.4f} | healthy={post['healthy']} "
            f"| fc2.weight L2={w2_l2:.6f} | drift={post['drift_params']}"
        )

    print("\n=== 3. 의도적 이탈(drift) 주입 및 자동 복원 확인 ===")
    bad_w2 = synop.Tensor.from_list([3.0] * 8, [2, 4])
    model.fc2.weight_param.set_data(bad_w2)
    drift_audit = controller.audit(tol=1e-4)
    print(f"이탈 주입 직후: healthy={drift_audit['healthy']}, drift={drift_audit['drift_params']}")

    fixed = controller.enforce_spaces(tol=1e-4)
    clean_audit = controller.audit(tol=1e-4)
    print(
        f"자동 복원 결과: repaired={fixed}, healthy={clean_audit['healthy']}, "
        f"fc2.weight L2={clean_audit['per_param']['fc2.weight']['l2_norm']:.6f}"
    )


if __name__ == "__main__":
    main()
