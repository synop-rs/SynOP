/**
 * SynOP TypeScript / Node.js 최소 추론 예제 (Node-API v9, TC39 `using` 자동 해제).
 *
 * 빌드 및 실행:
 *   CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
 *   SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
 *   cd ts && npm run build
 */

import { Tensor } from "@synop-rs/synop";

function main(): void {
  using input = Tensor.fromFloat32Array(
    new Float32Array([1.0, -0.5, 0.25, 2.0, 0.1, -1.2, 0.8, 0.3]),
    [2, 4],
  );
  using weight = Tensor.fromFloat32Array(
    new Float32Array([
      0.5, -0.2,
      0.1, 0.4,
      -0.3, 0.7,
      0.2, -0.1,
    ]),
    [4, 2],
  );
  using output = input.matmul(weight);
  console.log("shape:", output.shape);
  console.log("values:", output.toFloat32Array());
}

main();
