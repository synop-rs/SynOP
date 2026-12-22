use synop_dist::{
    AutoShardingPropagator, AxisInterconnectSpec, CollectiveKind, InterconnectCostModel, IrOpKind,
    Placement, ReduceOp, ShardingGraphNode,
};

#[test]
fn auto_sharding_propagates_megatron_mlp_dp_tp_with_single_allreduce() {
    // 2D Mesh: dp=4 (IB 50 GB/s), tp=2 (NVLink 450 GB/s)
    let cost = InterconnectCostModel::standard_dp_tp(4, 2);
    let prop = AutoShardingPropagator::new(cost);

    // Classic Transformer MLP:
    // 0: X [B=16, D=1024] -> pinned [Shard(0), Replicate]
    // 1: W1 [H=4096, D=1024] -> pinned [Replicate, Shard(0)] (Colwise TP)
    // 2: H1 = MatMul(X, W1^T) -> should auto-infer [Shard(0), Shard(1)] with 0 comm!
    // 3: Act = Elementwise(H1) -> should preserve [Shard(0), Shard(1)] with 0 comm!
    // 4: W2 [D=1024, H=4096] -> pinned [Replicate, Shard(1)] (Rowwise TP)
    // 5: Y_part = MatMul(Act, W2^T) -> should auto-infer [Shard(0), Partial] with 0 comm!
    // 6: Out = Elementwise(Y_part) -> should insert exactly ONE AllReduce on TP axis!
    let nodes = vec![
        ShardingGraphNode {
            id: 0,
            name: "x".into(),
            op: IrOpKind::Input,
            inputs: vec![],
            output_shape: vec![16, 1024],
            pinned_placements: Some(vec![Placement::Shard(0), Placement::Replicate]),
        },
        ShardingGraphNode {
            id: 1,
            name: "w1".into(),
            op: IrOpKind::Parameter,
            inputs: vec![],
            output_shape: vec![4096, 1024],
            pinned_placements: Some(vec![Placement::Replicate, Placement::Shard(0)]),
        },
        ShardingGraphNode {
            id: 2,
            name: "fc1".into(),
            op: IrOpKind::MatMul { transpose_b: true },
            inputs: vec![0, 1],
            output_shape: vec![16, 4096],
            pinned_placements: None,
        },
        ShardingGraphNode {
            id: 3,
            name: "gelu".into(),
            op: IrOpKind::Elementwise,
            inputs: vec![2],
            output_shape: vec![16, 4096],
            pinned_placements: None,
        },
        ShardingGraphNode {
            id: 4,
            name: "w2".into(),
            op: IrOpKind::Parameter,
            inputs: vec![],
            output_shape: vec![1024, 4096],
            pinned_placements: Some(vec![Placement::Replicate, Placement::Shard(1)]),
        },
        ShardingGraphNode {
            id: 5,
            name: "fc2".into(),
            op: IrOpKind::MatMul { transpose_b: true },
            inputs: vec![3, 4],
            output_shape: vec![16, 1024],
            pinned_placements: None,
        },
        ShardingGraphNode {
            id: 6,
            name: "residual_add".into(),
            op: IrOpKind::Elementwise,
            inputs: vec![5],
            output_shape: vec![16, 1024],
            pinned_placements: None,
        },
    ];

    let plan = prop.propagate(&nodes).unwrap();
    assert_eq!(plan.node_placements[2], vec![Placement::Shard(0), Placement::Shard(1)]);
    assert_eq!(plan.node_placements[3], vec![Placement::Shard(0), Placement::Shard(1)]);
    assert_eq!(
        plan.node_placements[5],
        vec![Placement::Shard(0), Placement::Partial(ReduceOp::Sum)]
    );
    assert_eq!(plan.node_placements[6], vec![Placement::Shard(0), Placement::Replicate]);
    assert_eq!(plan.insertions.len(), 1);
    assert_eq!(plan.insertions[0].collective, CollectiveKind::AllReduce);
    assert_eq!(plan.insertions[0].mesh_axis, 1); // NVLink TP axis
    assert!(plan.total_comm_bytes_per_rank > 0);
}

#[test]
fn auto_sharding_inserts_lightweight_halo_exchange_for_spatial_conv() {
    let cost = InterconnectCostModel::custom(
        vec![AxisInterconnectSpec {
            axis_name: "spatial".into(),
            axis_size: 4,
            bandwidth_gbps: 450.0,
            launch_latency_us: 3.0,
        }],
        4,
    );
    let prop = AutoShardingPropagator::new(cost);

    let nodes = vec![
        ShardingGraphNode {
            id: 0,
            name: "video_latent".into(),
            op: IrOpKind::Input,
            inputs: vec![],
            output_shape: vec![1, 16, 64, 32, 32], // [B, C, T, H, W]
            pinned_placements: Some(vec![Placement::Shard(2)]),
        },
        ShardingGraphNode {
            id: 1,
            name: "causal_conv3d".into(),
            op: IrOpKind::ConvSpatial {
                spatial_dim: 2,
                halo_width: 1,
            },
            inputs: vec![0],
            output_shape: vec![1, 16, 64, 32, 32],
            pinned_placements: None,
        },
    ];

    let plan = prop.propagate(&nodes).unwrap();
    assert_eq!(plan.node_placements[1], vec![Placement::Shard(2)]);
    assert_eq!(plan.insertions.len(), 1);
    assert_eq!(plan.insertions[0].collective, CollectiveKind::HaloExchange);
    // Halo bytes = 2 * (1*16*1*32*32) * 4 bytes = 131072 bytes (1/32 of full tensor!)
    assert_eq!(plan.insertions[0].bytes_per_rank, 2 * 16 * 32 * 32 * 4);
}
