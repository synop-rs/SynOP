use super::*;
use crate::ir::{LayerKind, ParamRole};
use crate::verifier::DialectVerifier;

fn ingest_and_verify(json: &str, name_override: Option<&str>) -> SynopCanonicalModel {
    let mut model = ingest_hf_config_json(json, name_override).expect("HF ingest must succeed");
    let report = DialectVerifier::purify_and_verify(&mut model).expect("verify ok");
    assert!(
        report.passed,
        "model `{}` failed DialectVerifier: {:?}",
        model.name, report.inspect_report.findings
    );
    assert_eq!(report.custom_op_count, 0);
    assert!((report.coverage_pct - 100.0).abs() < 1e-9);
    assert!(!model.inputs.is_empty());
    assert!(!model.outputs.is_empty());
    assert!(!model.layers.is_empty());
    assert!(!model.nodes.is_empty());
    assert!(!model.params.is_empty());
    assert_eq!(model.source_dialect, FrameworkDialect::HuggingFace);
    model
}

#[test]
fn test_family_01_llama() {
    let cfg = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 128256,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "tie_word_embeddings": false
        }"#;
    let m = ingest_and_verify(cfg, None);
    assert_eq!(m.name, "LlamaForCausalLM");
    assert_eq!(m.architecture_family, "llama");
    assert!(m
        .layers
        .iter()
        .any(|l| matches!(l.kind, LayerKind::TransformerBlock { swiglu: true, .. })));
}

#[test]
fn test_family_02_qwen2_and_qwen3() {
    let cfg_q2 = r#"{
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_hidden_layers": 2,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": true
        }"#;
    let m2 = ingest_and_verify(cfg_q2, Some("Qwen2Custom"));
    assert_eq!(m2.name, "Qwen2Custom");
    assert_eq!(m2.architecture_family, "qwen2");
    assert!(m2
        .params
        .iter()
        .any(|p| p.name == "lm_head.weight" && p.role == ParamRole::TiedAlias));

    let cfg_q3 = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }"#;
    let m3 = ingest_and_verify(cfg_q3, None);
    assert_eq!(m3.architecture_family, "qwen3");
    assert!(m3.layers.iter().any(|l| matches!(
        l.kind,
        LayerKind::MultiHeadAttention {
            head_dim: 128,
            bias: false,
            ..
        }
    )));
}

#[test]
fn test_family_03_mistral() {
    let cfg = r#"{
            "model_type": "mistral",
            "architectures": ["MistralForCausalLM"],
            "vocab_size": 32000,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 3,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "sliding_window": 4096,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0
        }"#;
    let m = ingest_and_verify(cfg, None);
    assert_eq!(m.architecture_family, "mistral");
    assert_eq!(m.metadata.get("sliding_window").map(String::as_str), Some("4096"));
}

#[test]
fn test_family_04_gemma_gemma2_gemma3() {
    let cfg = r#"{
            "model_type": "gemma2",
            "architectures": ["Gemma2ForCausalLM"],
            "vocab_size": 256000,
            "hidden_size": 2304,
            "intermediate_size": 9216,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }"#;
    let m = ingest_and_verify(cfg, None);
    assert_eq!(m.architecture_family, "gemma2");
    assert!(m.layers.iter().any(|l| matches!(
        l.kind,
        LayerKind::MultiHeadAttention { head_dim: 256, .. }
    )));

    // Gemma3 with nested `text_config`
    let cfg_g3 = r#"{
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "text_config": {
                "vocab_size": 262208,
                "hidden_size": 1152,
                "intermediate_size": 6912,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": 256
            }
        }"#;
    let m3 = ingest_and_verify(cfg_g3, None);
    assert_eq!(m3.architecture_family, "gemma3");
}

#[test]
fn test_family_05_deepseek_v2_and_v3() {
    let cfg = r#"{
            "model_type": "deepseek_v3",
            "architectures": ["DeepseekV3ForCausalLM"],
            "vocab_size": 129280,
            "hidden_size": 2048,
            "intermediate_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_rope_head_dim": 64,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-6
        }"#;
    let m = ingest_and_verify(cfg, None);
    assert_eq!(m.architecture_family, "deepseek_v3");
    assert!(m
        .layers
        .iter()
        .any(|l| matches!(l.kind, LayerKind::MlaAttention { kv_lora_rank: 512, q_lora_rank: 1536, rope_head_dim: 64, .. })));
    assert!(m
        .layers
        .iter()
        .any(|l| matches!(l.kind, LayerKind::MoeBlock { num_experts: 8, top_k: 2, .. })));
}

#[test]
fn test_family_06_mixtral() {
    let cfg = r#"{
            "model_type": "mixtral",
            "architectures": ["MixtralForCausalLM"],
            "vocab_size": 32000,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000.0
        }"#;
    let m = ingest_and_verify(cfg, None);
    assert_eq!(m.architecture_family, "mixtral");
    assert!(m
        .layers
        .iter()
        .any(|l| matches!(l.kind, LayerKind::MultiHeadAttention { num_kv_heads: 8, .. })));
    assert!(m
        .layers
        .iter()
        .any(|l| matches!(l.kind, LayerKind::MoeBlock { num_experts: 8, top_k: 2, .. })));
}

#[test]
fn test_family_07_mamba_and_mamba2() {
    let cfg = r#"{
            "model_type": "mamba2",
            "architectures": ["Mamba2ForCausalLM"],
            "vocab_size": 50288,
            "hidden_size": 768,
            "num_hidden_layers": 4,
            "state_size": 128,
            "conv_kernel": 4
        }"#;
    let m = ingest_and_verify(cfg, None);
    assert_eq!(m.architecture_family, "mamba2");
    assert!(m
        .layers
        .iter()
        .any(|l| matches!(l.kind, LayerKind::SsmMamba { state_size: 128, conv_kernel: 4, .. })));
}

#[test]
fn test_family_08_gpt2_and_gpt_neox() {
    let cfg = r#"{
            "model_type": "gpt2",
            "architectures": ["GPT2LMHeadModel"],
            "vocab_size": 50257,
            "n_embd": 768,
            "n_layer": 2,
            "n_head": 12,
            "layer_norm_epsilon": 1e-5
        }"#;
    let m = ingest_and_verify(cfg, None);
    assert_eq!(m.architecture_family, "gpt2");
    assert!(m.layers.iter().any(|l| matches!(l.kind, LayerKind::LayerNorm { .. })));
    assert!(m.layers.iter().any(|l| matches!(l.kind, LayerKind::GeluMlp { .. })));

    let cfg_neox = r#"{
            "model_type": "gpt_neox",
            "architectures": ["GPTNeoXForCausalLM"],
            "vocab_size": 50432,
            "hidden_size": 512,
            "intermediate_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "layer_norm_epsilon": 1e-5
        }"#;
    let mn = ingest_and_verify(cfg_neox, None);
    assert_eq!(mn.architecture_family, "gpt_neox");
}

#[test]
fn test_family_09_vit_dinov2_siglip() {
    let cfg_vit = r#"{
            "model_type": "vit",
            "architectures": ["ViTForImageClassification"],
            "image_size": 224,
            "patch_size": 16,
            "num_channels": 3,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 2,
            "num_attention_heads": 12,
            "num_labels": 1000
        }"#;
    let m_vit = ingest_and_verify(cfg_vit, None);
    assert_eq!(m_vit.architecture_family, "vit");
    assert!(m_vit.layers.iter().any(|l| matches!(
        l.kind,
        LayerKind::Conv2d {
            in_channels: 3,
            out_channels: 768,
            kernel_h: 16,
            stride_h: 16,
            ..
        }
    )));
    assert_eq!(m_vit.outputs[0].name, "logits");

    let cfg_siglip = r#"{
            "model_type": "siglip",
            "architectures": ["SiglipModel"],
            "vision_config": {
                "image_size": 384,
                "patch_size": 14,
                "num_channels": 3,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 2,
                "num_attention_heads": 16
            }
        }"#;
    let m_sig = ingest_and_verify(cfg_siglip, None);
    assert_eq!(m_sig.architecture_family, "siglip");
}

#[test]
fn test_family_10_whisper() {
    let cfg = r#"{
            "model_type": "whisper",
            "architectures": ["WhisperForConditionalGeneration"],
            "num_mel_bins": 80,
            "d_model": 512,
            "encoder_layers": 2,
            "encoder_attention_heads": 8,
            "encoder_ffn_dim": 2048
        }"#;
    let m = ingest_and_verify(cfg, None);
    assert_eq!(m.architecture_family, "whisper");
    assert_eq!(m.inputs[0].name, "input_features");
    assert!(m
        .layers
        .iter()
        .any(|l| matches!(l.kind, LayerKind::Conv2d { in_channels: 80, out_channels: 512, .. })));
}

#[test]
fn test_family_11_dit_and_flux() {
    let cfg_dit = r#"{
            "model_type": "dit",
            "architectures": ["DiTTransformer2DModel"],
            "in_channels": 4,
            "patch_size": 2,
            "sample_size": 32,
            "hidden_size": 1152,
            "num_attention_heads": 16,
            "num_hidden_layers": 2
        }"#;
    let m_dit = ingest_and_verify(cfg_dit, None);
    assert_eq!(m_dit.architecture_family, "dit");
    assert_eq!(m_dit.outputs[0].name, "noise_pred");

    let cfg_flux = r#"{
            "model_type": "flux",
            "architectures": ["FluxTransformer2DModel"],
            "in_channels": 64,
            "patch_size": 1,
            "sample_size": 16,
            "num_attention_heads": 8,
            "attention_head_dim": 64,
            "num_layers": 2
        }"#;
    let m_flux = ingest_and_verify(cfg_flux, None);
    assert_eq!(m_flux.architecture_family, "flux");
}

#[test]
fn test_layer_expansion_cap_and_roundtrip_json() {
    let cfg = r#"{
            "model_type": "llama",
            "vocab_size": 32000,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 80,
            "num_attention_heads": 8,
            "num_key_value_heads": 4
        }"#;
    let m_default = ingest_hf_config_json(cfg, None).expect("ingest ok");
    assert_eq!(
        m_default.metadata.get("num_hidden_layers").map(String::as_str),
        Some("80")
    );
    assert_eq!(
        m_default.metadata.get("expanded_layers").map(String::as_str),
        Some("64")
    );

    let m_capped = ingest_hf_config_json_with_max_layers(cfg, Some("TinyLlama"), 4)
        .expect("capped ingest ok");
    assert_eq!(
        m_capped.metadata.get("expanded_layers").map(String::as_str),
        Some("4")
    );

    // Verify strict JSON roundtrip preserves the model cleanly
    let json = m_capped.to_json();
    let mut reloaded = SynopCanonicalModel::from_json(&json).expect("roundtrip parse ok");
    let report = DialectVerifier::purify_and_verify(&mut reloaded).expect("verify ok");
    assert!(report.passed);
    assert_eq!(reloaded.layers.len(), m_capped.layers.len());
}

#[test]
fn test_unsupported_model_type_returns_error() {
    let cfg = r#"{"model_type": "totally_unknown_arch_xyz", "hidden_size": 128}"#;
    let err = ingest_hf_config_json(cfg, None).expect_err("must fail");
    assert!(matches!(err, TranslateError::UnsupportedDialect(_)));
}
