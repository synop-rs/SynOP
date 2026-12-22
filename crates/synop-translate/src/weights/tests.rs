use std::collections::BTreeMap;

use super::*;
use crate::ir::{CanonicalDType, FrameworkDialect, LayerKind, SynopCanonicalModel};

#[test]
fn test_transpose_2d_exact_roundtrip_and_linear_equivalence() {
    let rows = 5usize; // out_features
    let cols = 7usize; // in_features
    let w_pt: Vec<f32> = (0..(rows * cols))
        .map(|idx| (idx as f32) * 0.125 - 1.5)
        .collect();

    let w_flax = transpose_2d_f32(&w_pt, rows, cols).expect("2d transpose failed");
    let w_back = transpose_2d_f32(&w_flax, cols, rows).expect("2d inverse transpose failed");
    assert_eq!(w_pt, w_back);

    // Verify x @ W_pt^T == x @ W_flax across batch = 3
    let batch = 3usize;
    let x: Vec<f32> = (0..(batch * cols))
        .map(|idx| ((idx as f32) * 0.37).sin())
        .collect();

    for b in 0..batch {
        for o in 0..rows {
            let mut y_pt = 0.0f64;
            let mut y_flax = 0.0f64;
            for i in 0..cols {
                let xv = x[b * cols + i] as f64;
                y_pt += xv * (w_pt[o * cols + i] as f64);
                y_flax += xv * (w_flax[i * rows + o] as f64);
            }
            assert_eq!(y_pt.to_bits(), y_flax.to_bits());
        }
    }
}

#[test]
fn test_transpose_4d_oihw_hwio_roundtrip() {
    let (o, i, kh, kw) = (4, 3, 5, 2);
    let src: Vec<f32> = (0..(o * i * kh * kw)).map(|v| v as f32 * 0.5).collect();
    let hwio = transpose_oihw_to_hwio_f32(&src, o, i, kh, kw).expect("oihw->hwio");
    assert_eq!(hwio.len(), src.len());
    // Spot-check exact element placement: src[oo, ii, h, w] == hwio[h, w, ii, oo]
    for oo in 0..o {
        for ii in 0..i {
            for h in 0..kh {
                for w in 0..kw {
                    let s = src[((oo * i + ii) * kh + h) * kw + w];
                    let d = hwio[((h * kw + w) * i + ii) * o + oo];
                    assert_eq!(s.to_bits(), d.to_bits());
                }
            }
        }
    }
    let back = transpose_hwio_to_oihw_f32(&hwio, kh, kw, i, o).expect("hwio->oihw");
    assert_eq!(src, back);
}

#[test]
fn test_qkv_split_and_fuse_roundtrip() {
    let (q_dim, k_dim, v_dim, in_dim) = (8, 4, 4, 6);
    let q: Vec<f32> = (0..(q_dim * in_dim)).map(|v| 1.0 + v as f32).collect();
    let k: Vec<f32> = (0..(k_dim * in_dim)).map(|v| 100.0 + v as f32).collect();
    let v: Vec<f32> = (0..(v_dim * in_dim)).map(|v| 200.0 + v as f32).collect();

    let fused = fuse_qkv_f32(&q, &k, &v, q_dim, k_dim, v_dim, in_dim).expect("fuse");
    assert_eq!(fused.len(), (q_dim + k_dim + v_dim) * in_dim);

    let (q2, k2, v2) =
        split_fused_qkv_f32(&fused, q_dim, k_dim, v_dim, in_dim).expect("split");
    assert_eq!(q, q2);
    assert_eq!(k, k2);
    assert_eq!(v, v2);
}

#[test]
fn test_rope_interleaved_half_roundtrip_and_odd_head_dim_rejected() {
    let (num_heads, head_dim, in_dim) = (3, 6, 4);
    let w: Vec<f32> = (0..(num_heads * head_dim * in_dim))
        .map(|v| v as f32)
        .collect();

    let half = rope_interleaved_to_half_f32(&w, num_heads, head_dim, in_dim)
        .expect("interleaved->half");
    // Head 0: interleaved rows [0, 1, 2, 3, 4, 5] -> half rows [0, 2, 4, 1, 3, 5]
    for c in 0..in_dim {
        assert_eq!(half[0 * in_dim + c], w[0 * in_dim + c]);
        assert_eq!(half[1 * in_dim + c], w[2 * in_dim + c]);
        assert_eq!(half[2 * in_dim + c], w[4 * in_dim + c]);
        assert_eq!(half[3 * in_dim + c], w[1 * in_dim + c]);
        assert_eq!(half[4 * in_dim + c], w[3 * in_dim + c]);
        assert_eq!(half[5 * in_dim + c], w[5 * in_dim + c]);
    }

    let back = rope_half_to_interleaved_f32(&half, num_heads, head_dim, in_dim)
        .expect("half->interleaved");
    assert_eq!(w, back);

    assert!(rope_interleaved_to_half_f32(&[0.0; 12], 1, 3, 4).is_err());
    assert!(rope_half_to_interleaved_f32(&[0.0; 12], 1, 3, 4).is_err());
}

#[test]
fn test_overflow_and_length_mismatch_guards() {
    assert!(transpose_2d_f32(&[1.0; 5], 2, 3).is_err());
    assert!(transpose_2d_f32(&[], usize::MAX, 2).is_err());
    assert!(transpose_oihw_to_hwio_f32(&[1.0; 7], 2, 2, 2, 2).is_err());
    assert!(split_fused_qkv_f32(&[1.0; 3], 2, 2, 2, 2).is_err());
    assert!(fuse_qkv_f32(&[1.0; 2], &[1.0; 2], &[1.0; 2], 2, 2, 2, 2).is_err());
}

fn build_mixed_model() -> SynopCanonicalModel {
    let mut m = SynopCanonicalModel::new("TinyMixed", FrameworkDialect::PyTorch, "hybrid");
    m.metadata
        .insert("tie_word_embeddings".to_owned(), "true".to_owned());
    m.add_input("x", vec![-1, 4], CanonicalDType::F32);
    m.add_layer(
        "embed_tokens",
        LayerKind::Embedding {
            vocab_size: 8,
            embed_dim: 4,
        },
    );
    m.add_layer(
        "conv1",
        LayerKind::Conv2d {
            in_channels: 2,
            out_channels: 3,
            kernel_h: 2,
            kernel_w: 2,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 0,
            bias: true,
        },
    );
    m.add_layer("norm", LayerKind::RmsNorm { dim: 4, eps: 1e-6 });
    m.add_layer(
        "proj",
        LayerKind::Linear {
            in_features: 4,
            out_features: 6,
            bias: true,
        },
    );
    m.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: 4,
            out_features: 8,
            bias: false,
        },
    );
    m.synthesize_canonical_params();
    m
}

#[test]
fn test_flax_linen_and_nnx_remap_plan_apply_and_linear_equivalence() {
    let m = build_mixed_model();
    let linen_plan = build_remap_plan(&m, FrameworkDialect::JaxFlaxLinen);
    let nnx_plan = build_remap_plan(&m, FrameworkDialect::JaxFlaxNnx);
    let hf_plan = build_remap_plan(&m, FrameworkDialect::HuggingFace);

    // Verify key naming rules
    assert!(linen_plan
        .entries
        .iter()
        .any(|e| e.source_key == "embed_tokens.weight"
            && e.target_key == "params/embed_tokens/embedding"));
    assert!(linen_plan
        .entries
        .iter()
        .any(|e| e.source_key == "norm.weight" && e.target_key == "params/norm/scale"));
    assert!(linen_plan.entries.iter().any(|e| e.source_key == "proj.weight"
        && e.target_key == "params/proj/kernel"
        && e.target_shape == vec![4, 6]
        && matches!(e.transform, WeightTransform::Transpose2d { rows: 6, cols: 4 })));
    assert!(linen_plan.entries.iter().any(|e| e.source_key == "conv1.weight"
        && e.target_key == "params/conv1/kernel"
        && e.target_shape == vec![2, 2, 2, 3]
        && matches!(
            e.transform,
            WeightTransform::Transpose4dOihwToHwio {
                o: 3,
                i: 2,
                kh: 2,
                kw: 2
            }
        )));
    assert!(nnx_plan
        .entries
        .iter()
        .any(|e| e.source_key == "proj.weight" && e.target_key == "proj.kernel"));
    assert!(nnx_plan
        .entries
        .iter()
        .any(|e| e.source_key == "norm.weight" && e.target_key == "norm.scale"));
    assert!(hf_plan
        .entries
        .iter()
        .any(|e| e.source_key == "embed_tokens.weight"
            && e.target_key == "model.embed_tokens.weight"));
    assert!(hf_plan
        .entries
        .iter()
        .any(|e| e.source_key == "lm_head.weight" && e.target_key == "lm_head.weight"));

    // Populate concrete canonical weights
    let mut src_tensors = BTreeMap::new();
    for (idx, p) in m.params.iter().enumerate() {
        let numel: usize = p.shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..numel)
            .map(|j| ((idx * 31 + j) as f32) * 0.05 - 0.5)
            .collect();
        src_tensors.insert(p.name.clone(), (p.shape.clone(), data));
    }

    let linen_out = apply_remap_plan(&linen_plan, &src_tensors).expect("apply linen");
    let nnx_out = apply_remap_plan(&nnx_plan, &src_tensors).expect("apply nnx");

    // Verify tied alias copied embed_tokens.weight verbatim
    let (_, emb_data) = &src_tensors["embed_tokens.weight"];
    assert_eq!(&linen_out["params/lm_head/kernel"].1, emb_data);

    // Verify x @ W_pt^T == x @ W_flax for both Linen and NNX
    let (_, w_pt) = &src_tensors["proj.weight"];
    let (linen_shape, w_linen) = &linen_out["params/proj/kernel"];
    let (nnx_shape, w_nnx) = &nnx_out["proj.kernel"];
    assert_eq!(linen_shape, &vec![4, 6]);
    assert_eq!(nnx_shape, &vec![4, 6]);
    assert_eq!(w_linen, w_nnx);

    let x = [0.25f32, -0.5, 1.25, 0.75];
    for o in 0..6 {
        let mut y_pt = 0.0f64;
        let mut y_flax = 0.0f64;
        for i in 0..4 {
            y_pt += (x[i] as f64) * (w_pt[o * 4 + i] as f64);
            y_flax += (x[i] as f64) * (w_linen[i * 6 + o] as f64);
        }
        assert_eq!(y_pt.to_bits(), y_flax.to_bits());
    }

    // Verify JSON & Python script emission contain valid structure
    let json = linen_plan.to_json();
    assert!(json.contains("\"target_dialect\":\"jax_flax_linen\""));
    assert!(json.contains("\"transpose_2d\""));
    assert!(json.contains("\"transpose_4d_oihw_to_hwio\""));

    let py = linen_plan.to_python_script();
    assert!(py.contains("from safetensors.numpy import load_file, save_file"));
    assert!(py.contains("params/proj/kernel"));
    assert!(py.contains("np.transpose("));

    // Verify non-finite corruption is rejected cleanly
    let mut bad = src_tensors.clone();
    if let Some((_, ref mut vals)) = bad.get_mut("proj.weight") {
        vals[0] = f32::NAN;
    }
    assert!(apply_remap_plan(&linen_plan, &bad).is_err());
}

#[test]
fn test_apply_remap_plan_all_advanced_transforms() {
    let mut src = BTreeMap::new();
    // Fused QKV: (q=4, k=2, v=2) x in=3 => [8, 3]
    let fused_qkv: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 + 1.0).collect();
    src.insert("attn.qkv.weight".to_owned(), (vec![8, 3], fused_qkv.clone()));

    // Interleaved RoPE Q: num_heads=2, head_dim=4, in_dim=3 => [8, 3]
    let rope_inter: Vec<f32> = (0..24).map(|i| (i as f32) - 5.0).collect();
    src.insert("attn.q.weight".to_owned(), (vec![8, 3], rope_inter.clone()));

    // HWIO Conv2d: kh=2, kw=2, i=2, o=3 => [2, 2, 2, 3]
    let hwio: Vec<f32> = (0..24).map(|i| (i as f32) * 0.1).collect();
    src.insert("conv.kernel".to_owned(), (vec![2, 2, 2, 3], hwio.clone()));

    let plan_fwd = WeightRemapPlan {
        model_name: "AdvancedTransforms".to_owned(),
        source_dialect: FrameworkDialect::PyTorch,
        target_dialect: FrameworkDialect::HuggingFace,
        entries: vec![
            WeightRemapEntry {
                source_key: "attn.qkv.weight".to_owned(),
                target_key: "attn.q_proj.weight,attn.k_proj.weight,attn.v_proj.weight"
                    .to_owned(),
                source_shape: vec![8, 3],
                target_shape: vec![8, 3],
                transform: WeightTransform::SplitFusedQkv {
                    q_dim: 4,
                    k_dim: 2,
                    v_dim: 2,
                    in_dim: 3,
                },
            },
            WeightRemapEntry {
                source_key: "attn.q.weight".to_owned(),
                target_key: "attn.q_half.weight".to_owned(),
                source_shape: vec![8, 3],
                target_shape: vec![8, 3],
                transform: WeightTransform::RopeInterleavedToHalf {
                    num_heads: 2,
                    head_dim: 4,
                    in_dim: 3,
                },
            },
            WeightRemapEntry {
                source_key: "conv.kernel".to_owned(),
                target_key: "conv.weight".to_owned(),
                source_shape: vec![2, 2, 2, 3],
                target_shape: vec![3, 2, 2, 2],
                transform: WeightTransform::Transpose4dHwioToOihw {
                    kh: 2,
                    kw: 2,
                    i: 2,
                    o: 3,
                },
            },
        ],
    };

    let mid = apply_remap_plan(&plan_fwd, &src).expect("forward advanced remap");
    assert_eq!(mid["attn.q_proj.weight"].0, vec![4, 3]);
    assert_eq!(mid["attn.k_proj.weight"].0, vec![2, 3]);
    assert_eq!(mid["attn.v_proj.weight"].0, vec![2, 3]);
    assert_eq!(mid["conv.weight"].0, vec![3, 2, 2, 2]);

    let plan_inv = WeightRemapPlan {
        model_name: "AdvancedTransformsInv".to_owned(),
        source_dialect: FrameworkDialect::HuggingFace,
        target_dialect: FrameworkDialect::PyTorch,
        entries: vec![
            WeightRemapEntry {
                source_key: "attn.q_proj.weight,attn.k_proj.weight,attn.v_proj.weight"
                    .to_owned(),
                target_key: "attn.qkv.weight".to_owned(),
                source_shape: vec![8, 3],
                target_shape: vec![8, 3],
                transform: WeightTransform::FuseQkv {
                    q_dim: 4,
                    k_dim: 2,
                    v_dim: 2,
                    in_dim: 3,
                },
            },
            WeightRemapEntry {
                source_key: "attn.q_half.weight".to_owned(),
                target_key: "attn.q.weight".to_owned(),
                source_shape: vec![8, 3],
                target_shape: vec![8, 3],
                transform: WeightTransform::RopeHalfToInterleaved {
                    num_heads: 2,
                    head_dim: 4,
                    in_dim: 3,
                },
            },
            WeightRemapEntry {
                source_key: "conv.weight".to_owned(),
                target_key: "conv.kernel".to_owned(),
                source_shape: vec![3, 2, 2, 2],
                target_shape: vec![2, 2, 2, 3],
                transform: WeightTransform::Transpose4dOihwToHwio {
                    o: 3,
                    i: 2,
                    kh: 2,
                    kw: 2,
                },
            },
        ],
    };

    let back = apply_remap_plan(&plan_inv, &mid).expect("inverse advanced remap");
    assert_eq!(back["attn.qkv.weight"].1, fused_qkv);
    assert_eq!(back["attn.q.weight"].1, rope_inter);
    assert_eq!(back["conv.kernel"].1, hwio);

    let py_fwd = plan_fwd.to_python_script();
    assert!(py_fwd.contains("_rope_interleaved_to_half"));
    let py_inv = plan_inv.to_python_script();
    assert!(py_inv.contains("np.concatenate("));
    assert!(py_inv.contains("_rope_half_to_interleaved"));
}
