"""SynOP Zero-NumPy Python Example: 6-Domain Multimodal, Looped Diffusion,
Streaming ASR, Video/World Models & Physical AI Quickstart.

Exercises all 15 new cross-domain polyglot symbols using strictly Python's
standard library plus SynOP's pure-Rust native extension (0 NumPy, 0 PyTorch,
0 SciPy, 0 JAX).

Run:
    CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/multimodal_6domains_quickstart.py
"""

from __future__ import annotations

import math
import sys

# Enforce strict zero-NumPy execution before importing synop.
sys.modules["numpy"] = None  # type: ignore[assignment]

import synop
from synop import Tensor, compute, distill, nn, rl


def _wave(count: int, seed: float, scale: float = 0.5) -> list[float]:
    return [scale * math.sin(0.37 * (i + 1) + 1.13 * seed) for i in range(count)]


def main() -> None:
    print(
        f"=== SynOP 6-Domain Multimodal & Physical AI Zero-NumPy Quickstart "
        f"(version={synop.__version__}, abi=0x{synop.abi_version():08x}) ==="
    )

    # 1. Image Diffusion & Flow Matching: SageAttention, MeanFlow, Shortcut/SCFM, GRPO-Guard
    b, h_q, h_kv, n_tok, d = 1, 4, 2, 16, 16
    q = Tensor.from_list(_wave(b * h_q * n_tok * d, 1.0), [b, h_q, n_tok, d])
    k = Tensor.from_list(_wave(b * h_kv * n_tok * d, 2.0), [b, h_kv, n_tok, d])
    v = Tensor.from_list(_wave(b * h_kv * n_tok * d, 3.0), [b, h_kv, n_tok, d])

    sage_out = compute.sage_smooth_quant_attn(q, k, v, block_size=8, causal=False)
    assert sage_out.shape == [b, h_q, n_tok, d]
    assert all(math.isfinite(x) for x in sage_out.tolist())

    mf = distill.mean_flow_step(
        u_pred=[0.5, -0.2, 0.3, 0.1],
        v_t=[0.6, -0.1, 0.25, 0.15],
        jvp_du_dt=[0.1, 0.05, -0.02, 0.04],
        r=0.2,
        t=0.8,
    )
    sc = distill.shortcut_scfm_step(
        s_2d=[0.4, 0.2, -0.1, 0.3],
        s_1=[0.5, 0.1, -0.2, 0.4],
        s_2=[0.3, 0.3, 0.0, 0.2],
        t=0.25,
        step_size_d=0.25,
    )
    gg = rl.grpo_guard_regulated_ratio([-0.6, -0.1, 0.2, 0.7])
    assert math.isfinite(mf["loss"]) and math.isfinite(sc["total_loss"])
    assert len(gg["regulated_ratios"]) == 4
    print(
        f"1. Diffusion & Flow: sage_shape={sage_out.shape}, "
        f"mean_flow_loss={mf['loss']:.5f}, scfm_loss={sc['total_loss']:.5f}, "
        f"grpo_guard_scale={gg['normalization_scale']:.4f}"
    )

    # 2. Looped Diffusion: Seamless Looping Video Latent Cycle Shift (4D [B, F, S, D] round-trip)
    vid_shape = [1, 4, 4, 2]
    vid_vals = [float(i) * 0.1 for i in range(1 * 4 * 4 * 2)]
    vid = Tensor.from_list(vid_vals, vid_shape)
    shifted = nn.latent_cycle_shift_frames(vid, shift_offset=1, inverse=False)
    restored = nn.latent_cycle_shift_frames(shifted, shift_offset=1, inverse=True)
    max_cycle_err = max(abs(a - b_) for a, b_ in zip(vid_vals, restored.tolist()))
    assert max_cycle_err < 1e-6
    print(f"2. Looped Diffusion: latent_cycle_shift_frames shape={shifted.shape}, roundtrip_err={max_cycle_err:.2e}")

    # 3. Video Generation & World Models: Radial O(n log n) & SVG2 Semantic Block-Sparse Attention
    frames, spatial = 4, 4  # frames * spatial == n_tok == 16
    rad_out, rad_density = compute.radial_spatiotemporal_attn(
        q, k, v, frames=frames, spatial_tokens=spatial, base_band_width=2, causal_temporal=True
    )
    svg_out, svg_density = compute.svg2_semantic_block_sparse_attn(
        q, k, v, num_clusters=4, top_k_clusters=2, kmeans_iters=4, causal=False
    )
    assert rad_out.shape == [b, h_q, n_tok, d] and 0.0 < rad_density < 1.0
    assert svg_out.shape == [b, h_q, n_tok, d] and 0.0 < svg_density < 1.0
    print(
        f"3. Video Sparse Attn: radial_density={rad_density:.3f} (causal), "
        f"svg2_density={svg_density:.3f}"
    )

    # 4. Streaming Speech Recognition (ASR): TDT Forward Loss, Greedy Decode & -WER Reward
    durations = [0, 1, 2]
    b_asr, t_max, u_p1, vocab, d_dur = 1, 4, 3, 5, 3
    tok_logits = Tensor.from_list([0.0] * (b_asr * t_max * u_p1 * vocab), [b_asr, t_max, u_p1, vocab])
    dur_logits = Tensor.from_list([0.0] * (b_asr * t_max * u_p1 * d_dur), [b_asr, t_max, u_p1, d_dur])
    tdt_loss = compute.tdt_transducer_forward_loss(
        tok_logits, dur_logits, targets=[[1, 2]], input_lengths=[4], durations=durations, blank_id=0
    )

    frame_tok = [-5.0] * (4 * vocab)
    frame_dur = [-5.0] * (4 * d_dur)
    frame_tok[0 * vocab + 2] = 5.0
    frame_dur[0 * d_dur + 2] = 5.0  # emit token 2, skip 2 -> t=2
    frame_tok[2 * vocab + 3] = 5.0
    frame_dur[2 * d_dur + 2] = 5.0  # emit token 3, skip 2 -> t=4
    dec_tokens, dec_ts, frames_skipped = compute.tdt_greedy_decode(
        Tensor.from_list(frame_tok, [4, vocab]),
        Tensor.from_list(frame_dur, [4, d_dur]),
        durations=durations,
        blank_id=0,
        max_symbols_per_step=4,
    )
    wer_reward = rl.negative_wer_reward("pick up the red cube", "pick up the blue cube")
    assert math.isfinite(tdt_loss) and tdt_loss > 0.0
    assert dec_tokens == [2, 3] and dec_ts == [0, 2] and frames_skipped == 2
    assert abs(wer_reward - (-0.2)) < 1e-9
    print(
        f"4. Streaming ASR: tdt_loss={tdt_loss:.4f}, greedy_tokens={dec_tokens}, "
        f"timestamps={dec_ts}, frames_skipped={frames_skipped}, negative_wer_reward={wer_reward:.3f}"
    )

    # 5. Physical AI / Robotics VLA & WAM: FAST DCT Codec, RTC Prefix Inpainting, ReinFlow, FQL
    act_vals = [0.1, -0.2, 0.3, -0.1, 0.4, 0.0, 0.2, 0.3]
    actions = Tensor.from_list(act_vals, [1, 4, 2])
    tok_i32, coeffs_f32 = compute.fast_dct_action_encode(actions, scale=10.0)
    recon = compute.fast_dct_action_decode(tok_i32, scale=10.0)
    dct_mae = sum(abs(a - b_) for a, b_ in zip(act_vals, recon.tolist())) / len(act_vals)
    assert tok_i32.shape == [1, 4, 2] and coeffs_f32.shape == [1, 4, 2] and dct_mae < 0.1

    prev_chunk = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    prop_chunk = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    blended = nn.rtc_blend_prefix_inpaint(
        prev_chunk, prop_chunk, horizon=4, action_dim=2, committed_prefix_len=1, delay_steps=1, soft_mask_decay=2.0
    )
    assert abs(blended[0] - prev_chunk[0]) < 1e-6 and abs(blended[1] - prev_chunk[1]) < 1e-6

    rf = rl.reinflow_step_loss(
        mu=[[0.1, -0.2], [0.2, -0.1]],
        log_sigma=[[-1.0, -1.0], [-1.0, -1.0]],
        next_actions=[[0.12, -0.18], [0.19, -0.09]],
        old_log_prob=-0.5,
        advantage=1.0,
        ref_log_prob=-0.55,
    )
    fq = rl.fql_step(
        v_pred=[0.4, -0.3],
        a0_noise=[0.1, 0.2],
        a1_data=[0.5, -0.1],
        q_pred=1.1,
        reward=0.8,
        done=False,
        next_target_q=0.9,
        a_1step=[0.45, -0.12],
        a_flow_sg=[0.48, -0.1],
        q_1step=1.25,
        d_q_da=[0.2, -0.1],
    )
    assert math.isfinite(rf["total_loss"]) and math.isfinite(fq["total_loss"])
    assert sys.modules.get("numpy") is None
    print(
        f"5. Physical AI & Robotics: fast_dct_mae={dct_mae:.4f}, "
        f"rtc_blended={[round(v, 3) for v in blended[:4]]}, "
        f"reinflow_loss={rf['total_loss']:.5f}, fql_loss={fq['total_loss']:.5f}"
    )
    print("ALL 15 6-DOMAIN SYMBOLS VERIFIED WITH 0 NUMPY IMPORTS.")


if __name__ == "__main__":
    main()
