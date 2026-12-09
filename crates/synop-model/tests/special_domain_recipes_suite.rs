//! CPU-only verification test for all 5 newly added L4 special-domain Architecture Recipes
//! (22-26: Spikformer SNN, GraphTransformer GPS, FNO2D PDE, Conformer Audio, TTT/Titans).

use synop_compute::{ComputeContext, DenseTensor};
use synop_model::{ArchitectureRegistry, HfConfig, NetRole};
use synop_nn::TensorPacket;

#[test]
fn test_l4_special_domain_recipes_22_to_26_build_and_forward() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let reg = ArchitectureRegistry::with_builtin_recipes();
    assert_eq!(reg.recipe_count(), 31);

    let cases = [
        (
            r#"{"model_type":"spikformer","hidden_size":16,"num_attention_heads":4,"intermediate_size":32,"vocab_size":24,"snn_timesteps":3}"#,
            "spikformer_snn",
            [6i64, 16],
        ),
        (
            r#"{"model_type":"graph_gps","hidden_size":16,"num_attention_heads":4,"intermediate_size":32,"vocab_size":24}"#,
            "graph_transformer_gps",
            [6i64, 16],
        ),
        (
            r#"{"model_type":"fno2d","hidden_size":8,"grid_height":4,"grid_width":4,"modes_h":2,"modes_w":2,"vocab_size":16}"#,
            "fno2d_pde",
            [16i64, 8],
        ),
        (
            r#"{"model_type":"conformer","hidden_size":16,"num_attention_heads":4,"intermediate_size":32,"conv_kernel_size":5,"vocab_size":24}"#,
            "conformer_audio",
            [6i64, 16],
        ),
        (
            r#"{"model_type":"titans","hidden_size":16,"ttt_mini_batch_size":3,"ttt_base_lr":0.15,"vocab_size":24}"#,
            "ttt_linear_titans",
            [6i64, 16],
        ),
    ];

    for (json, expected_family, shape) in cases {
        let cfg = HfConfig::from_json_str(json).expect("parse hf config");
        let built = reg.build_from_config(&ctx, &cfg, 1234).expect("build recipe");
        assert_eq!(built.family_name, expected_family);
        let n = (shape[0] * shape[1]) as usize;
        let x_v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let x_t = DenseTensor::from_f32_slice(&ctx, &shape, &x_v).unwrap();
        let mut inputs = std::collections::BTreeMap::new();
        inputs.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_INPUT, x_t));
        let outputs = built
            .instance
            .forward_dag_ports_with_overlay(&ctx, &inputs, None)
            .expect("execute recipe DAG");
        let logits = outputs
            .get(&NetRole::LM_HEAD)
            .expect("lm_head output")
            .require(TensorPacket::PORT_OUTPUT)
            .expect("output tensor");
        assert_eq!(logits.dims()[0], shape[0] as usize);
        assert_eq!(logits.dims()[1], cfg.vocab_size);
        assert!(logits.to_vec::<f32>(&ctx).unwrap().iter().all(|v| v.is_finite()));
    }
}
