import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  rl,
  GrpoTrainer,
  PpoTrainer,
  DpoTrainer,
  SftTrainer,
  OpdTrainer,
  RewardTrainer,
  EnvPpoTrainer,
  SacTrainer,
  DqnTrainer,
  DreamerTrainer,
  FlowGrpoTrainer,
  DiffusionDpoTrainer,
  ReflTrainer,
  VideoGrpoTrainer,
  SelfForcingVideoTrainer,
  AudioLmGrpoTrainer,
  AudioLmDpoTrainer,
  AudioLmOpdTrainer,
  DmdTrainer,
  ScmTrainer,
  type RlStepSummary,
} from "../src/index.js";

function assertValidSummary(s: RlStepSummary, expectedStep: number, label: string): void {
  assert.equal(s.step, expectedStep, `${label}: step mismatch`);
  assert.ok(Number.isFinite(s.loss), `${label}: loss not finite (${s.loss})`);
  assert.ok(Number.isFinite(s.gradNorm), `${label}: gradNorm not finite (${s.gradNorm})`);
  assert.ok(s.gradNorm >= 0, `${label}: gradNorm negative (${s.gradNorm})`);
  assert.equal(typeof s.weightGeneration, "bigint", `${label}: weightGeneration must be bigint`);
  assert.ok(Object.keys(s.metrics).length > 0, `${label}: metrics must be non-empty`);
  for (const [k, v] of Object.entries(s.metrics)) {
    assert.ok(Number.isFinite(v), `${label}: metric '${k}' not finite (${v})`);
  }
}

function l2Norm(grads: readonly Float32Array[]): number {
  let acc = 0;
  for (const g of grads) {
    for (let i = 0; i < g.length; i++) {
      const v = g[i] ?? 0;
      acc += v * v;
    }
  }
  return Math.sqrt(acc);
}

describe("Layer 6 RL Trainers — 20 / 20 Live Callback-Bridged Parity", () => {
  it("exports all 20 RL trainer classes on both top-level package and rl namespace", () => {
    const pairs: ReadonlyArray<readonly [string, unknown, unknown]> = [
      ["GrpoTrainer", GrpoTrainer, rl.GrpoTrainer],
      ["PpoTrainer", PpoTrainer, rl.PpoTrainer],
      ["DpoTrainer", DpoTrainer, rl.DpoTrainer],
      ["SftTrainer", SftTrainer, rl.SftTrainer],
      ["OpdTrainer", OpdTrainer, rl.OpdTrainer],
      ["RewardTrainer", RewardTrainer, rl.RewardTrainer],
      ["EnvPpoTrainer", EnvPpoTrainer, rl.EnvPpoTrainer],
      ["SacTrainer", SacTrainer, rl.SacTrainer],
      ["DqnTrainer", DqnTrainer, rl.DqnTrainer],
      ["DreamerTrainer", DreamerTrainer, rl.DreamerTrainer],
      ["FlowGrpoTrainer", FlowGrpoTrainer, rl.FlowGrpoTrainer],
      ["DiffusionDpoTrainer", DiffusionDpoTrainer, rl.DiffusionDpoTrainer],
      ["ReflTrainer", ReflTrainer, rl.ReflTrainer],
      ["VideoGrpoTrainer", VideoGrpoTrainer, rl.VideoGrpoTrainer],
      ["SelfForcingVideoTrainer", SelfForcingVideoTrainer, rl.SelfForcingVideoTrainer],
      ["AudioLmGrpoTrainer", AudioLmGrpoTrainer, rl.AudioLmGrpoTrainer],
      ["AudioLmDpoTrainer", AudioLmDpoTrainer, rl.AudioLmDpoTrainer],
      ["AudioLmOpdTrainer", AudioLmOpdTrainer, rl.AudioLmOpdTrainer],
      ["DmdTrainer", DmdTrainer, rl.DmdTrainer],
      ["ScmTrainer", ScmTrainer, rl.ScmTrainer],
    ];
    assert.equal(pairs.length, 20);
    for (const [name, top, ns] of pairs) {
      assert.equal(typeof top, "function", `${name} missing at top-level`);
      assert.equal(top, ns, `${name} mismatch between top-level and rl namespace`);
    }
  });

  // =========================================================================
  // Group A: LLM / Text RL & Distillation (6 Trainers)
  // =========================================================================

  it("1. GrpoTrainer runs live rollouts, rewards, KL, clipped updates & Symbol.dispose", () => {
    let theta = -0.8;
    let disposedRef: GrpoTrainer | null = null;
    {
      using trainer = new GrpoTrainer(
        {
          generate: (prompt, idx) => ({
            promptIds: prompt.tokenIds ?? [1, 2],
            responseIds: [10 + idx, 11 + idx, 12 + idx],
            oldLogProbs: [theta - 0.05 * idx, theta - 0.03 * idx, theta - 0.01 * idx],
            refLogProbs: [-0.9, -0.85, -0.8],
          }),
          score: (sample) => (sample.responseIds[0] ?? 10) * 0.25,
          computeLogProbs: (sample) =>
            sample.responseIds.map((_, i) => theta - 0.02 * i),
          applyStep: (_samples, grads, lr) => {
            const gn = l2Norm(grads);
            theta -= lr * gn * 0.1;
            return gn;
          },
        },
        { groupSize: 4, ppoEpochs: 2, klBeta: 0.04, klKind: "k3", useCachedRef: true, weightSyncEvery: 1 },
      );
      disposedRef = trainer;

      const s1 = trainer.step([{ promptId: 1, tokenIds: [1, 2, 3] }]);
      assertValidSummary(s1, 1, "GrpoTrainer step 1");
      assert.equal(trainer.stepCount, 1);
      assert.equal(s1.weightGeneration, 2n); // 2 ppoEpochs
      assert.ok("grpo/loss" in s1.metrics);
      assert.ok("grpo/reward_mean" in s1.metrics);

      const s2 = trainer.step([{ promptId: 2, tokenIds: [4, 5] }]);
      assertValidSummary(s2, 2, "GrpoTrainer step 2");
      assert.equal(trainer.stepCount, 2);
      assert.ok(s2.weightGeneration > s1.weightGeneration);
    }
    assert.equal(disposedRef.isDisposed, true);
    assert.throws(() => disposedRef.step([{ promptId: 3, tokenIds: [1] }]), /disposed/i);
  });

  it("2. PpoTrainer runs live GAE-lambda, value regression & policy clip updates", () => {
    let theta = -0.7;
    let vBias = 0.2;
    using trainer = new PpoTrainer(
      {
        generate: (prompt) => ({
          promptIds: prompt.tokenIds ?? [1],
          responseIds: [20, 21, 22, 23],
          oldLogProbs: [-0.7, -0.72, -0.68, -0.75],
          refLogProbs: [-0.75, -0.75, -0.75, -0.75],
          values: [0.1, 0.2, 0.3, 0.4],
        }),
        score: (s) => 1.0 + 0.1 * s.responseIds.length,
        computeLogProbs: (s) => s.responseIds.map((_, i) => theta - 0.01 * i),
        computeValues: (s) => s.responseIds.map((_, i) => vBias + 0.05 * i),
        applyStep: (_samples, grads, lr) => {
          const gn = l2Norm(grads);
          theta -= lr * 0.05;
          vBias += lr * 0.02;
          return gn;
        },
      },
      { ppoEpochs: 2, gamma: 0.99, gaeLambda: 0.95, vfCoef: 0.5, useCachedRef: true },
    );

    const s1 = trainer.step([{ promptId: 10n, tokenIds: [1, 2] }]);
    assertValidSummary(s1, 1, "PpoTrainer step 1");
    assert.ok("ppo/value_loss" in s1.metrics);
    assert.equal(s1.weightGeneration, 2n);

    const s2 = trainer.step([{ promptId: 11n, tokenIds: [3, 4] }]);
    assertValidSummary(s2, 2, "PpoTrainer step 2");
    assert.equal(s2.weightGeneration, 4n);
  });

  it("3. DpoTrainer runs paired DPO and unpaired KTO steps", () => {
    let bias = 0.0;
    using dpo = new DpoTrainer(
      {
        computeLogProbs: (s) =>
          s.responseIds.map((tok) => (tok >= 50 ? -0.3 + bias : -1.1 - bias)),
        refLogProbs: (s) => s.responseIds.map(() => -0.7),
        applyStep: (_samples, grads, lr) => {
          const gn = l2Norm(grads);
          bias += lr * 0.1;
          return gn;
        },
      },
      { beta: 0.1, algorithm: "sigmoid", lengthNormalize: true },
    );

    const s1 = dpo.step([
      {
        promptId: 1,
        chosen: { promptIds: [1], responseIds: [50, 51, 52], oldLogProbs: [-0.3, -0.3, -0.3] },
        rejected: { promptIds: [1], responseIds: [10, 11, 12], oldLogProbs: [-1.1, -1.1, -1.1] },
      },
    ]);
    assertValidSummary(s1, 1, "DpoTrainer step 1");
    assert.ok("dpo/accuracy" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);

    using kto = new DpoTrainer(
      {
        computeLogProbs: (s) => s.responseIds.map(() => -0.5),
        refLogProbs: (s) => s.responseIds.map(() => -0.6),
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { beta: 0.1, algorithm: "kto", ktoDesirableWeight: 1.0, ktoUndesirableWeight: 1.0 },
    );
    const sk = kto.stepKto([
      {
        promptId: 1,
        sample: { promptIds: [1], responseIds: [5, 6], oldLogProbs: [-0.5, -0.5] },
        desirable: true,
      },
      {
        promptId: 2,
        sample: { promptIds: [2], responseIds: [7, 8], oldLogProbs: [-0.5, -0.5] },
        desirable: false,
      },
    ]);
    assertValidSummary(sk, 1, "DpoTrainer stepKto");
    assert.ok("kto/loss" in sk.metrics);
  });

  it("4. SftTrainer runs completion-only masked cross-entropy updates", () => {
    let lp = -1.2;
    using trainer = new SftTrainer(
      {
        computeLogProbs: (s) => s.responseIds.map(() => lp),
        applyStep: (_samples, grads, lr) => {
          const gn = l2Norm(grads);
          lp += lr * gn;
          return gn;
        },
      },
      { learningRate: 1e-2, completionOnly: true },
    );

    const s1 = trainer.step([
      { inputIds: [1, 2, 3, 4], targetIds: [2, 3, 4, 5], lossMask: [false, false, true, true] },
    ]);
    assertValidSummary(s1, 1, "SftTrainer step 1");
    assert.ok("sft/perplexity" in s1.metrics);
    assert.equal(s1.metrics["sft/active_tokens"], 2);
    assert.equal(s1.weightGeneration, 1n);

    const s2 = trainer.step([
      { inputIds: [1, 2, 3, 4], targetIds: [2, 3, 4, 5], lossMask: [false, true, true, true] },
    ]);
    assertValidSummary(s2, 2, "SftTrainer step 2");
    assert.equal(s2.weightGeneration, 2n);
  });

  it("5. OpdTrainer runs hybrid on-policy distillation (student + teacher + RLVR reward)", () => {
    let shift = 0.0;
    using trainer = new OpdTrainer(
      {
        generate: (prompt, idx) => ({
          promptIds: prompt.tokenIds ?? [1],
          responseIds: [30 + idx, 31 + idx, 32 + idx],
          oldLogProbs: [-0.8, -0.7, -0.6],
        }),
        computeLogProbs: (s) => s.responseIds.map((_, i) => -0.8 + shift - 0.05 * i),
        teacherLogProbs: (s) => s.responseIds.map((_, i) => -0.5 - 0.03 * i),
        score: (s) => (s.responseIds[0] ?? 30) * 0.1,
        applyStep: (_samples, grads, lr) => {
          const gn = l2Norm(grads);
          shift += lr * 0.1;
          return gn;
        },
      },
      { groupSize: 2, divergence: "reverse_kl", distillWeight: 1.0, rlWeight: 0.5 },
    );

    const s1 = trainer.step([{ promptId: 1, tokenIds: [1, 2] }]);
    assertValidSummary(s1, 1, "OpdTrainer step 1");
    assert.ok("opd/distill_loss" in s1.metrics);
    assert.ok("opd/reward_mean" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  it("6. RewardTrainer runs Bradley-Terry pairwise reward modeling", () => {
    let w = 0.5;
    using trainer = new RewardTrainer(
      {
        computeValues: (s) => [w * (s.responseIds[0] ?? 1)],
        applyStep: (_samples, grads, lr) => {
          const gn = l2Norm(grads);
          w += lr * 0.1;
          return gn;
        },
      },
      { margin: 0.1, learningRate: 1e-3 },
    );

    const s1 = trainer.step([
      {
        promptId: 1,
        chosen: { promptIds: [1], responseIds: [10, 11], oldLogProbs: [0, 0] },
        rejected: { promptIds: [1], responseIds: [2, 3], oldLogProbs: [0, 0] },
      },
    ]);
    assertValidSummary(s1, 1, "RewardTrainer step 1");
    assert.ok("rm/loss" in s1.metrics);
    assert.equal(s1.metrics["rm/accuracy"], 1.0);
    assert.equal(s1.weightGeneration, 1n);
  });

  // =========================================================================
  // Group B: Control & World-Model RL (4 Trainers)
  // =========================================================================

  it("7. EnvPpoTrainer runs SyncVecEnv rollouts, GAE & ControlActorCritic updates", () => {
    const envStates = [0.0, 0.0];
    let stepCalls = 0;
    using trainer = new EnvPpoTrainer(
      {
        envReset: (envIdx) => {
          envStates[envIdx] = 0.1 * (envIdx + 1);
          return [envStates[envIdx]!, 0.0, 0.0, 0.0];
        },
        envStep: (envIdx, action) => {
          stepCalls++;
          const a0 = action[0] ?? 0;
          const next = (envStates[envIdx] ?? 0) + 0.1 * a0;
          envStates[envIdx] = next;
          return {
            obs: [next, a0, 0.0, 0.0],
            reward: 1.0 - Math.abs(next),
            terminated: stepCalls % 10 === 0,
            truncated: false,
          };
        },
        act: (obs) => ({
          action: [-(obs[0] ?? 0) * 0.5, 0.1],
          logProb: -0.5,
          value: 0.4,
        }),
        value: (obs) => 0.4 - 0.1 * Math.abs(obs[0] ?? 0),
        evaluate: (_obs, _act) => ({ logProb: -0.48, value: 0.42, entropy: 0.3 }),
        update: (batch) => l2Norm([batch.logProbGrads]),
      },
      { obsDim: 4, actionDim: 2, isDiscrete: false, numEnvs: 2, rolloutSteps: 4, ppoEpochs: 2 },
    );

    const s1 = trainer.step();
    assertValidSummary(s1, 1, "EnvPpoTrainer step 1");
    assert.equal(trainer.envStepsTotal, 8);
    assert.equal(s1.weightGeneration, 2n);
    assert.ok("env_ppo/mean_step_reward" in s1.metrics);
  });

  it("8. SacTrainer runs continuous control with PER replay, twin Q & auto-alpha", () => {
    let pos = 0.0;
    let softUpdates = 0;
    using trainer = new SacTrainer(
      {
        envReset: () => {
          pos = 0.0;
          return [pos, 0.0, 0.0, 0.0];
        },
        envStep: (action) => {
          pos += 0.1 * (action[0] ?? 0);
          return { obs: [pos, 0.0, 0.0, 0.0], reward: 0.5, terminated: false };
        },
        sampleAction: (obs) => ({
          action: [Math.tanh(-(obs[0] ?? 0)), 0.0],
          logProb: -0.7,
        }),
        evalQPair: (obs, act) => [0.6 - Math.abs(obs[0] ?? 0), 0.55 + 0.1 * (act[0] ?? 0)],
        evalTargetQPair: (obs, act) => [0.58 - Math.abs(obs[0] ?? 0), 0.53 + 0.1 * (act[0] ?? 0)],
        updateCritics: (batch) => l2Norm([batch.targets]) * 0.1,
        updateActor: (obsBatch) => obsBatch.length * 0.05,
        softUpdateTargets: () => {
          softUpdates++;
        },
      },
      {
        obsDim: 4,
        actionDim: 2,
        batchSize: 4,
        learningStarts: 4,
        autoAlpha: true,
        usePrioritizedReplay: true,
        replayCapacity: 64,
      },
    );

    const s1 = trainer.step(4);
    assertValidSummary(s1, 1, "SacTrainer step 1");
    assert.equal(trainer.replayLen, 4);
    assert.equal(softUpdates, 1);
    assert.ok(trainer.alpha > 0);
    assert.equal(s1.weightGeneration, 2n); // critic + actor
  });

  it("9. DqnTrainer runs Double-DQN discrete control with epsilon-greedy & target sync", () => {
    let state = 0;
    let syncs = 0;
    using trainer = new DqnTrainer(
      {
        envReset: () => {
          state = 0;
          return [0, 0, 0, 0];
        },
        envStep: (action) => {
          state = (state + action + 1) % 5;
          return { obs: [state * 0.2, 0, 0, 0], reward: action === 1 ? 1.0 : 0.2, terminated: false };
        },
        qValues: (obs) => [0.2, 0.8 + (obs[0] ?? 0), 0.4],
        targetQValues: (obs) => [0.15, 0.75 + (obs[0] ?? 0), 0.35],
        updateQNetwork: (batch) => l2Norm([batch.targets]) * 0.1,
        syncTargetNetwork: () => {
          syncs++;
        },
      },
      {
        obsDim: 4,
        numActions: 3,
        batchSize: 4,
        learningStarts: 4,
        targetUpdateEvery: 1,
        replayCapacity: 64,
      },
    );

    const s1 = trainer.step(4);
    assertValidSummary(s1, 1, "DqnTrainer step 1");
    assert.equal(syncs, 1);
    assert.ok(trainer.epsilon <= 1.0 && trainer.epsilon >= 0.05);
    assert.equal(s1.weightGeneration, 1n);
  });

  it("10. DreamerTrainer runs world model update, latent imagination & lambda-return AC", () => {
    let x = 0.0;
    using trainer = new DreamerTrainer(
      {
        envReset: () => {
          x = 0.0;
          return [x, 0, 0, 0];
        },
        envStep: (act) => {
          x += 0.1 * (act[0] ?? 0);
          return { obs: [x, 0, 0, 0], reward: 0.7, terminated: false };
        },
        actReal: () => ({ action: [0.2, -0.1], logProb: -0.4, value: 0.5 }),
        updateWorldModel: () => ({
          dynamicsKl: 0.12,
          reconLoss: 0.08,
          rewardLoss: 0.04,
          continueLoss: 0.02,
          gradNorm: 0.3,
        }),
        imagineRollouts: (startObs, horizon) =>
          startObs.map(() => ({
            latentStates: Array.from({ length: horizon }, (_, t) => [0.1 * t, 0.2 * t]),
            actions: Array.from({ length: horizon }, () => [0.1, 0.0]),
            predictedRewards: Array.from({ length: horizon }, () => 0.5),
            predictedContinues: Array.from({ length: horizon }, () => 0.99),
            values: Array.from({ length: horizon }, () => 0.4),
            logProbs: Array.from({ length: horizon }, () => -0.5),
          })),
        updateActorCriticImagined: () => ({
          actorLoss: 0.15,
          criticLoss: 0.09,
          gradNorm: 0.25,
        }),
      },
      {
        obsDim: 4,
        actionDim: 2,
        batchSize: 4,
        learningStarts: 4,
        imaginationHorizon: 4,
        replayCapacity: 32,
      },
    );

    const s1 = trainer.step(4);
    assertValidSummary(s1, 1, "DreamerTrainer step 1");
    assert.ok("dreamer/world_model_loss" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  // =========================================================================
  // Group C: Diffusion / Flow RL (3 Trainers)
  // =========================================================================

  it("11. FlowGrpoTrainer runs image/video denoising trajectory GRPO", () => {
    using trainer = new FlowGrpoTrainer(
      {
        generate: (prompt, idx) => ({
          latentShape: [1, 2, 1, 2, 2],
          timesteps: [1.0, 0.66, 0.33],
          stepLogProbs: [-0.5 - 0.05 * idx, -0.4, -0.3],
          stepRefLogProbs: [-0.55, -0.45, -0.35],
          finalSample: [0.1 * idx, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
          promptEmbedding: prompt.conditioning ?? [1.0, 0.0],
        }),
        score: (s) => 0.5 + (s.finalSample[0] ?? 0),
        computeLogProbs: (s) => Array.from(s.stepLogProbs).map((v) => v + 0.02),
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { groupSize: 2, ppoEpochs: 1, videoEarlyStepBoost: 1.5, useCachedRef: true },
    );

    const s1 = trainer.step([{ promptId: 1, conditioning: [0.5, -0.5] }]);
    assertValidSummary(s1, 1, "FlowGrpoTrainer step 1");
    assert.ok("flow_grpo/video_ratio" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  it("12. DiffusionDpoTrainer runs pairwise diffusion/flow preference updates", () => {
    using trainer = new DiffusionDpoTrainer(
      {
        computeLogProbs: (s) => Array.from(s.predVelocityOrEps),
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { beta: 10.0 },
    );

    const s1 = trainer.step([
      {
        promptId: 1,
        chosen: {
          timesteps: [0.5],
          stepLogProbs: [-0.2],
          predVelocityOrEps: [0.9, 0.9, 0.9, 0.9],
          refVelocityOrEps: [0.7, 0.7, 0.7, 0.7],
          targetVelocityOrEps: [1.0, 1.0, 1.0, 1.0],
          finalSample: [1.0, 1.0, 1.0, 1.0],
        },
        rejected: {
          timesteps: [0.5],
          stepLogProbs: [-0.2],
          predVelocityOrEps: [0.1, 0.1, 0.1, 0.1],
          refVelocityOrEps: [0.5, 0.5, 0.5, 0.5],
          targetVelocityOrEps: [1.0, 1.0, 1.0, 1.0],
          finalSample: [0.1, 0.1, 0.1, 0.1],
        },
      },
    ]);
    assertValidSummary(s1, 1, "DiffusionDpoTrainer step 1");
    assert.ok("diffusion_dpo/accuracy" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  it("13. ReflTrainer runs direct differentiable reward backpropagation", () => {
    using trainer = new ReflTrainer(
      {
        computeLogProbs: (s) => Array.from(s.predVelocityOrEps),
        scoreAndGrad: (_traj, pred) => ({
          reward: 0.85,
          grad: Array.from(pred).map((v) => 0.1 * v),
        }),
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { rewardScale: 1.0, anchorWeight: 0.1, truncBackpropSteps: 2 },
    );

    const s1 = trainer.step([
      {
        timesteps: [0.4, 0.2],
        stepLogProbs: [-0.3, -0.2],
        predVelocityOrEps: [0.5, 0.4, 0.3, 0.2],
        refVelocityOrEps: [0.4, 0.4, 0.4, 0.4],
        targetVelocityOrEps: [0.6, 0.5, 0.4, 0.3],
        finalSample: [0.5, 0.4, 0.3, 0.2],
      },
    ]);
    assertValidSummary(s1, 1, "ReflTrainer step 1");
    assert.ok("refl/reward_mean" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  // =========================================================================
  // Group D: Video-Native RL & Self-Forcing Distillation (2 Trainers)
  // =========================================================================

  it("14. VideoGrpoTrainer runs Diffusion Forcing video GRPO with temporal penalties", () => {
    using trainer = new VideoGrpoTrainer(
      {
        generate: (prompt, idx) => ({
          latentShape: [1, 4, 1, 1, 3],
          chunkLogProbs: [-0.4 - 0.05 * idx, -0.35],
          chunkRefLogProbs: [-0.45, -0.4],
          frameLatents: [
            [0.1, 0.2, 0.3],
            [0.12, 0.21, 0.31],
            [0.14 + 0.05 * idx, 0.22, 0.32],
            [0.16, 0.23, 0.33],
          ],
          conditioning: prompt.conditioning ?? [1.0],
          fps: 24.0,
        }),
        score: (s) => 1.0 + 0.1 * s.frameLatents.length,
        computeLogProbs: (s) => Array.from(s.chunkLogProbs).map((v) => v + 0.01),
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { groupSize: 2, temporalSmoothnessPenalty: 0.1, flickerPenalty: 0.2, useCachedRef: true },
    );

    const s1 = trainer.step([{ promptId: 1, conditioning: [1.0, 0.5] }]);
    assertValidSummary(s1, 1, "VideoGrpoTrainer step 1");
    assert.ok("video_grpo/temporal_penalty_mean" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  it("15. SelfForcingVideoTrainer runs causal chunk DMD + boundary continuity", () => {
    using trainer = new SelfForcingVideoTrainer(
      {
        generate: (noise, cond, t) =>
          Array.from(noise).map((z, i) => 0.5 * z + 0.1 * (cond[i % cond.length] ?? 0) * t),
        applyGeneratorStep: (batch) => l2Norm(batch.outputGrads),
        predictRealScore: (noisyX) => Array.from(noisyX).map((v) => v * 0.9),
        predictFakeScore: (noisyX) => Array.from(noisyX).map((v) => v * 0.8),
        updateFakeScore: (batch) => batch.noisyBatch.length * 0.1,
      },
      {
        fakeScoreLr: 1e-4,
        fakeScoreStepsPerGenStep: 2,
        boundaryContinuityWeight: 0.1,
        gradHorizonChunks: 2,
      },
    );

    const s1 = trainer.step([
      {
        chunkNoises: [
          [0.2, -0.1, 0.3, 0.4],
          [-0.2, 0.3, 0.1, -0.4],
        ],
        chunkDiffNoises: [
          [0.1, 0.1, -0.1, 0.2],
          [-0.1, 0.2, 0.1, -0.1],
        ],
        chunkTimesteps: [0.5, 0.4],
        promptConditioning: [0.5, -0.5],
      },
    ]);
    assertValidSummary(s1, 1, "SelfForcingVideoTrainer step 1");
    assert.ok("self_forcing/boundary_loss" in s1.metrics);
    assert.equal(s1.metrics["self_forcing/total_chunks"], 2);
    assert.equal(s1.weightGeneration, 1n);
  });

  // =========================================================================
  // Group E: Audio Language Model RL & OPD (3 Trainers)
  // =========================================================================

  it("16. AudioLmGrpoTrainer runs text + multi-codebook RVQ GRPO with alignment penalty", () => {
    using trainer = new AudioLmGrpoTrainer(
      {
        generate: (_prompt, idx) => ({
          textIds: [10, 11],
          textOldLogProbs: [-0.5 - 0.05 * idx, -0.6],
          textRefLogProbs: [-0.55, -0.6],
          codebookTokens: [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
          ],
          codebookOldLogProbs: [
            [-0.4, -0.45, -0.5, -0.55],
            [-0.7, -0.75, -0.8, -0.85],
          ],
          codebookRefLogProbs: [
            [-0.42, -0.46, -0.51, -0.56],
            [-0.72, -0.76, -0.81, -0.86],
          ],
          alignmentSpans: [{ textStart: 0, textEnd: 2, audioFrameStart: 0, audioFrameEnd: 4 }],
          sampleRateHz: 24000,
          frameRateHz: 25.0,
        }),
        score: (s) => 0.8 + Number(s.sampleId) * 0.2,
        computeLogProbs: (s) => [
          ...Array.from(s.textOldLogProbs).map((v) => v + 0.02),
          ...s.codebookOldLogProbs.flatMap((cb) => Array.from(cb).map((v) => v + 0.01)),
        ],
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { groupSize: 2, codebookWeights: [1.0, 0.5], alignmentPenaltyWeight: 0.05 },
    );

    const s1 = trainer.step([{ promptId: 1, tokenIds: [1, 2] }]);
    assertValidSummary(s1, 1, "AudioLmGrpoTrainer step 1");
    assert.ok("audio_lm_grpo/alignment_penalty" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  it("17. AudioLmDpoTrainer runs paired text + RVQ audio DPO", () => {
    const makeAudio = (offset: number) => ({
      textIds: [1, 2],
      textOldLogProbs: [-0.4 + offset, -0.5 + offset],
      textRefLogProbs: [-0.5, -0.5],
      codebookTokens: [
        [10, 11, 12],
        [20, 21, 22],
      ],
      codebookOldLogProbs: [
        [-0.3 + offset, -0.3 + offset, -0.3 + offset],
        [-0.6 + offset, -0.6 + offset, -0.6 + offset],
      ],
      codebookRefLogProbs: [
        [-0.4, -0.4, -0.4],
        [-0.6, -0.6, -0.6],
      ],
    });

    using trainer = new AudioLmDpoTrainer(
      {
        computeLogProbs: (s) => [
          ...Array.from(s.textOldLogProbs),
          ...s.codebookOldLogProbs.flatMap((c) => Array.from(c)),
        ],
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { beta: 0.1, lossKind: "sigmoid", codebookWeights: [1.0, 0.5], useCachedRef: true },
    );

    const s1 = trainer.step([
      { promptId: 1, chosen: makeAudio(0.15), rejected: makeAudio(-0.2) },
    ]);
    assertValidSummary(s1, 1, "AudioLmDpoTrainer step 1");
    assert.ok("audio_lm_dpo/accuracy" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  it("18. AudioLmOpdTrainer runs both speech_to_speech and text_to_audio OPD", () => {
    const genAudio = () => ({
      textIds: [1, 2],
      textOldLogProbs: [-0.5, -0.6],
      codebookTokens: [
        [3, 4, 5],
        [6, 7, 8],
      ],
      codebookOldLogProbs: [
        [-0.4, -0.4, -0.4],
        [-0.7, -0.7, -0.7],
      ],
    });

    using s2s = new AudioLmOpdTrainer(
      {
        generate: genAudio,
        computeLogProbs: (s) => [
          ...Array.from(s.textOldLogProbs),
          ...s.codebookOldLogProbs.flatMap((c) => Array.from(c)),
        ],
        teacherLogProbs: (s) => [
          ...Array.from(s.textOldLogProbs).map((v) => v + 0.1),
          ...s.codebookOldLogProbs.flatMap((c) => Array.from(c).map((v) => v + 0.05)),
        ],
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { mode: "speech_to_speech", groupSize: 2, codebookWeights: [1.0, 0.5] },
    );
    const r1 = s2s.step([{ promptId: 1, tokenIds: [1] }]);
    assertValidSummary(r1, 1, "AudioLmOpdTrainer speech_to_speech");
    assert.ok("audio_lm_opd/audio_loss" in r1.metrics);

    using t2a = new AudioLmOpdTrainer(
      {
        generate: genAudio,
        computeLogProbs: (s) => [
          ...Array.from(s.textOldLogProbs),
          ...s.codebookOldLogProbs.flatMap((c) => Array.from(c)),
        ],
        teacherLogProbs: (s) => Array.from(s.textOldLogProbs).map((v) => v + 0.1),
        acousticRefLogProbs: (s) => [
          ...Array.from(s.textOldLogProbs),
          ...s.codebookOldLogProbs.flatMap((c) => Array.from(c).map((v) => v - 0.02)),
        ],
        applyStep: (_samples, grads) => l2Norm(grads),
      },
      { mode: "text_to_audio", groupSize: 1, acousticAnchorWeight: 0.25 },
    );
    const r2 = t2a.step([{ promptId: 2, tokenIds: [2] }]);
    assertValidSummary(r2, 1, "AudioLmOpdTrainer text_to_audio");
    assert.equal(r2.weightGeneration, 1n);
  });

  // =========================================================================
  // Group F: Distribution Matching & Consistency Distillation (2 Trainers)
  // =========================================================================

  it("19. DmdTrainer runs DMD2 two-time-scale score matching + GAN + ODE anchor", () => {
    let ganCriticCalls = 0;
    using trainer = new DmdTrainer(
      {
        generate: (noise, cond) =>
          Array.from(noise).map((z, i) => 0.4 * z + 0.2 * (cond[i % cond.length] ?? 0)),
        applyGeneratorStep: (batch) => l2Norm(batch.outputGrads),
        predictRealScore: (noisyX) => Array.from(noisyX).map((v) => v * 0.95),
        predictFakeScore: (noisyX) => Array.from(noisyX).map((v) => v * 0.75),
        updateFakeScore: () => 0.2,
        ganLogit: (noisyX) => (noisyX[0] ?? 0) * 0.5,
        updateGanCritic: () => {
          ganCriticCalls++;
          return 0.15;
        },
      },
      {
        fakeScoreLr: 2e-4,
        fakeScoreStepsPerGenStep: 2,
        ganWeight: 0.05,
        regressionAnchorWeight: 0.1,
      },
    );

    const s1 = trainer.step([
      {
        noise: [0.5, -0.3, 0.2, 0.1],
        conditioning: [1.0, -1.0],
        diffusionNoise: [0.1, 0.2, -0.1, 0.05],
        timestep: 0.5,
        realSample: [0.3, -0.2, 0.1, 0.0],
        odeAnchor: [0.25, -0.15, 0.1, 0.05],
      },
    ]);
    assertValidSummary(s1, 1, "DmdTrainer step 1");
    assert.equal(ganCriticCalls, 1);
    assert.ok("dmd/gan_critic_loss" in s1.metrics);
    assert.ok("dmd/anchor_loss" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);
  });

  it("20. ScmTrainer runs TrigFlow continuous-time consistency distillation", () => {
    using trainer = new ScmTrainer(
      {
        generate: (x, cond, t) =>
          Array.from(x).map((v, i) => (1 - 0.1 * t) * v + 0.05 * (cond[i % cond.length] ?? 0)),
        applyGeneratorStep: (batch) => l2Norm(batch.outputGrads),
      },
      { huberC: 0.05, tangentWarmupSteps: 5 },
    );

    const s1 = trainer.step([
      {
        cleanSample: [0.5, -0.5, 0.25, -0.25],
        noise: [0.1, 0.2, -0.1, -0.2],
        conditioning: [1.0, 0.0],
        tHigh: 0.6,
        tLow: 0.4,
      },
    ]);
    assertValidSummary(s1, 1, "ScmTrainer step 1");
    assert.ok("scm/warmup_scale" in s1.metrics);
    assert.equal(s1.weightGeneration, 1n);

    const s2 = trainer.step([
      {
        cleanSample: [0.5, -0.5, 0.25, -0.25],
        noise: [0.1, 0.2, -0.1, -0.2],
        conditioning: [1.0, 0.0],
        tHigh: 0.2,
        tLow: 0.0,
      },
    ]);
    assertValidSummary(s2, 2, "ScmTrainer step 2");
    assert.equal(s2.weightGeneration, 2n);
  });

  // =========================================================================
  // Error Propagation & Safety Verification
  // =========================================================================

  it("propagates JavaScript callback errors cleanly across the N-API boundary", () => {
    using trainer = new SftTrainer({
      computeLogProbs: () => {
        throw new Error("boom-from-js-callback");
      },
      applyStep: () => 0.0,
    });

    assert.throws(
      () =>
        trainer.step([
          { inputIds: [1, 2], targetIds: [2, 3], lossMask: [true, true] },
        ]),
      /boom-from-js-callback/,
    );

    // Also verify errors thrown during constructor envReset propagate cleanly
    assert.throws(
      () =>
        new DqnTrainer({
          envReset: () => {
            throw new Error("boom-in-env-reset");
          },
          envStep: () => ({ obs: [0], reward: 0, terminated: false }),
          qValues: () => [0, 0],
          targetQValues: () => [0, 0],
          updateQNetwork: () => 0,
          syncTargetNetwork: () => {},
        }),
      /boom-in-env-reset/,
    );
  });
});
