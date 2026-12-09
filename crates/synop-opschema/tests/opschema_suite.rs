//! Exhaustive ABI layout, O(1) CoreOpTable lookup, 14-domain `OpMeta::infer_meta` verification,
//! and zero-allocation hot-path microbenchmark for `crates/synop-opschema`.

use std::hint::black_box;
use std::time::Instant;

use synop_dtype::{QuantScheme, ScalarDType, StorageFormat};
use synop_opschema::ops::{
    control, deformable, eltwise, event_driven, linalg, quant, ragged_embed, reduce, scan_sort,
    sparse_graph, spatial_index, spectral, temporal_scan, view,
};
use synop_opschema::{
    AttrValueSpec, ConcreteSymDimResolver, CoreOpTableView, DeviceCapabilitiesSummary,
    DeviceHandle, DeviceId, DeviceKind, ExecutionContext, FiveAxisNumericPolicy, LayoutContract,
    MetaInferenceContext, OpCode, OpDescriptor, OpDomainTag, OpFlags, OpSchemaError,
    PrecisionPolicy, SymDim, SymDimId, TensorMetaSpec, TensorShapeSpec, infer_core_op_meta,
};

fn run_infer<'a>(
    opcode: OpCode,
    inputs: &[TensorMetaSpec],
    attrs: &[(&'static str, AttrValueSpec<'a>)],
) -> Result<Vec<TensorMetaSpec>, OpSchemaError> {
    let mut resolver = ConcreteSymDimResolver::new();
    let mut out_buf = [TensorMetaSpec::scalar(ScalarDType::F32); 8];
    let mut ctx = MetaInferenceContext {
        opcode,
        inputs,
        attrs,
        resolver: &mut resolver,
        exec: ExecutionContext::DEFAULT,
        outputs: &mut out_buf,
        output_count: 0,
    };
    infer_core_op_meta(&mut ctx)?;
    Ok(ctx.inferred_outputs().to_vec())
}

fn dense(dims: &[i64], dt: ScalarDType) -> TensorMetaSpec {
    TensorMetaSpec::dense(
        TensorShapeSpec::from_concrete(dims).unwrap(),
        dt,
        LayoutContract::Contiguous,
    )
}

#[test]
fn test_abi_sizes_symdim_tbi_safety_and_core_table() {
    assert_eq!(core::mem::size_of::<OpDescriptor>(), 64);
    assert_eq!(core::mem::align_of::<OpDescriptor>(), 64);
    assert_eq!(core::mem::size_of::<TensorShapeSpec>(), 72);
    assert_eq!(core::mem::size_of::<TensorMetaSpec>(), 88);
    assert_eq!(core::mem::size_of::<FiveAxisNumericPolicy>(), 12);
    assert_eq!(core::mem::size_of::<ExecutionContext>(), 32);
    assert_eq!(core::mem::size_of::<DeviceCapabilitiesSummary>(), 88);

    // ARM64 TBI/MTE-safe SymDim encoding
    let c = SymDim::concrete(128).unwrap();
    assert!(c.is_concrete() && !c.is_symbolic() && c.as_concrete() == Some(128));
    let s = SymDim::from_sym_id(SymDimId(4));
    assert!(s.is_symbolic() && !s.is_concrete() && s.as_sym_id() == Some(SymDimId(4)));
    assert_eq!(s.raw_bits() as u64, 0x8000_0000_0000_0004);
    assert!(SymDim::concrete(-1).is_err());
    assert!(SymDim::try_from_raw(-1).is_err());
    assert!(SymDim::try_from_raw(0xC000_0000_0000_0001u64 as i64).is_err());

    // DeviceHandle & OOT DeviceKind
    let h = DeviceHandle::new(DeviceKind::TPU, DeviceId(3));
    assert_eq!(h.to_u64_key(), (6u64 << 32) | 3);
    let oot = DeviceKind::oot(0x1234).unwrap();
    assert!(oot.is_oot() && oot.oot_vendor_id() == Some(0x1234));

    // O(1) CoreOpTableView lookup & domain band consistency
    let table = CoreOpTableView::pin_core_op_table();
    assert_eq!(table.len(), 63);
    assert_eq!(table.pruned_ops, 0);
    for op in table.ops {
        let fetched = table.get_by_opcode(op.opcode).unwrap();
        assert_eq!(fetched.opcode, op.opcode);
        assert_eq!(fetched.domain, op.opcode.core_domain().unwrap());
        let by_name = table.find_by_qualified_name(op.qualified_name()).unwrap();
        assert_eq!(by_name.opcode, op.opcode);
    }
    assert!(matches!(
        table.get_by_opcode(OpCode::INVALID),
        Err(OpSchemaError::InvalidOpCode(_))
    ));
    assert!(matches!(
        table.get_by_opcode(OpCode(0x8001)),
        Err(OpSchemaError::OotOpNotInCoreTable(_))
    ));
}

#[test]
fn test_domains_014_to_019_core_meta_inference() {
    // 014 Eltwise: broadcast + F16/BF16 -> F32 promotion + BitPacked1 dropout mask
    let out = run_infer(
        eltwise::opcodes::BINARY,
        &[
            dense(&[4, 1, 8], ScalarDType::F16),
            dense(&[1, 3, 8], ScalarDType::BF16),
        ],
        &[],
    )
    .unwrap();
    assert_eq!(out[0].shape, TensorShapeSpec::from_concrete(&[4, 3, 8]).unwrap());
    assert_eq!(out[0].as_dense_dtype(), Some(ScalarDType::F32));

    let drop_out = run_infer(
        eltwise::opcodes::DROPOUT_KEYED,
        &[dense(&[2, 16], ScalarDType::BF16)],
        &[("emit_bitpacked_mask", AttrValueSpec::Bool(true))],
    )
    .unwrap();
    assert_eq!(drop_out.len(), 2);
    assert_eq!(drop_out[1].format, StorageFormat::BitPacked1);

    // 015 Reduce + RMSNorm
    let red = run_infer(
        reduce::opcodes::REDUCE_SUM,
        &[dense(&[2, 3, 4, 5], ScalarDType::F32)],
        &[
            ("axes", AttrValueSpec::IntList(&[1, -1])),
            ("keepdim", AttrValueSpec::Bool(false)),
        ],
    )
    .unwrap();
    assert_eq!(red[0].shape, TensorShapeSpec::from_concrete(&[2, 4]).unwrap());

    let rms = run_infer(
        reduce::opcodes::RMS_NORM,
        &[
            dense(&[4, 128, 4096], ScalarDType::BF16),
            dense(&[4096], ScalarDType::BF16),
        ],
        &[("emit_rstd", AttrValueSpec::Bool(true))],
    )
    .unwrap();
    assert_eq!(rms.len(), 2);
    assert_eq!(rms[1].shape, TensorShapeSpec::from_concrete(&[4, 128]).unwrap());
    assert_eq!(rms[1].as_dense_dtype(), Some(ScalarDType::F32));

    // 016 Linalg: Batched MatMul, Conv2D, Zero-copy GQA SDPA
    let mm = run_infer(
        linalg::opcodes::MATMUL,
        &[
            dense(&[2, 1, 16, 32], ScalarDType::BF16),
            dense(&[1, 4, 64, 32], ScalarDType::BF16),
        ],
        &[("transpose_b", AttrValueSpec::Bool(true))],
    )
    .unwrap();
    assert_eq!(
        mm[0].shape,
        TensorShapeSpec::from_concrete(&[2, 4, 16, 64]).unwrap()
    );

    let conv = run_infer(
        linalg::opcodes::CONV_ND,
        &[
            dense(&[8, 64, 32, 32], ScalarDType::BF16),
            dense(&[128, 64, 3, 3], ScalarDType::BF16),
        ],
        &[
            ("stride", AttrValueSpec::IntList(&[2, 2])),
            ("padding", AttrValueSpec::IntList(&[1, 1])),
            ("dilation", AttrValueSpec::IntList(&[1, 1])),
        ],
    )
    .unwrap();
    assert_eq!(
        conv[0].shape,
        TensorShapeSpec::from_concrete(&[8, 128, 16, 16]).unwrap()
    );

    let sdpa = run_infer(
        linalg::opcodes::SDPA,
        &[
            dense(&[2, 32, 512, 128], ScalarDType::BF16),
            dense(&[2, 8, 1024, 128], ScalarDType::BF16),
            dense(&[2, 8, 1024, 128], ScalarDType::BF16),
        ],
        &[("emit_lse", AttrValueSpec::Bool(true))],
    )
    .unwrap();
    assert_eq!(sdpa[0].shape, TensorShapeSpec::from_concrete(&[2, 32, 512, 128]).unwrap());
    assert_eq!(sdpa[1].shape, TensorShapeSpec::from_concrete(&[2, 32, 512]).unwrap());
    assert_eq!(sdpa[1].as_dense_dtype(), Some(ScalarDType::F32));

    // Non-divisible GQA heads (32 % 5 != 0) must be rejected!
    assert!(run_infer(
        linalg::opcodes::SDPA,
        &[
            dense(&[2, 32, 512, 128], ScalarDType::BF16),
            dense(&[2, 5, 512, 128], ScalarDType::BF16),
            dense(&[2, 5, 512, 128], ScalarDType::BF16),
        ],
        &[],
    )
    .is_err());

    // 017 Quant: block quantization + MoE GroupedMm
    let qb = run_infer(
        quant::opcodes::QUANTIZE_BLOCK,
        &[dense(&[128, 4096], ScalarDType::BF16)],
        &[
            (
                "dst_format",
                AttrValueSpec::StorageFormat(StorageFormat::BlockQuantized(
                    QuantScheme::Mxfp4E2M1,
                )),
            ),
            ("block_k", AttrValueSpec::I64(32)),
        ],
    )
    .unwrap();
    assert_eq!(qb[0].layout, LayoutContract::BlockAligned(32));

    let gmm = run_infer(
        quant::opcodes::GROUPED_MM,
        &[
            dense(&[1024, 4096], ScalarDType::BF16),
            dense(&[8, 14336, 4096], ScalarDType::F8E4M3FN),
            dense(&[8], ScalarDType::I32),
        ],
        &[("transpose_b", AttrValueSpec::Bool(true))],
    )
    .unwrap();
    assert_eq!(
        gmm[0].shape,
        TensorShapeSpec::from_concrete(&[1024, 14336]).unwrap()
    );

    // 018 Collectives: AllGather & ReduceScatter
    let ag = run_infer(
        control::opcodes::ALL_GATHER_START,
        &[dense(&[4, 512], ScalarDType::BF16)],
        &[("axis", AttrValueSpec::I64(0)), ("world_size", AttrValueSpec::I64(8))],
    )
    .unwrap();
    assert_eq!(ag[0].shape, TensorShapeSpec::from_concrete(&[32, 512]).unwrap());

    let rs = run_infer(
        control::opcodes::REDUCE_SCATTER_START,
        &[dense(&[32, 512], ScalarDType::BF16)],
        &[("axis", AttrValueSpec::I64(0)), ("world_size", AttrValueSpec::I64(8))],
    )
    .unwrap();
    assert_eq!(rs[0].shape, TensorShapeSpec::from_concrete(&[4, 512]).unwrap());

    // 019 View: Reshape (-1), Permute, Slice, NonZero (unbacked SymDim)
    let rsh = run_infer(
        view::opcodes::RESHAPE,
        &[dense(&[2, 3, 4], ScalarDType::F32)],
        &[("shape", AttrValueSpec::IntList(&[6, -1]))],
    )
    .unwrap();
    assert_eq!(rsh[0].shape, TensorShapeSpec::from_concrete(&[6, 4]).unwrap());

    let sl = run_infer(
        view::opcodes::SLICE,
        &[dense(&[10, 20], ScalarDType::F32)],
        &[
            ("axis", AttrValueSpec::I64(1)),
            ("start", AttrValueSpec::I64(2)),
            ("end", AttrValueSpec::I64(18)),
            ("step", AttrValueSpec::I64(3)),
        ],
    )
    .unwrap();
    assert_eq!(sl[0].shape, TensorShapeSpec::from_concrete(&[10, 6]).unwrap());

    let nz = run_infer(
        view::opcodes::NONZERO,
        &[dense(&[4, 8, 16], ScalarDType::Bool)],
        &[],
    )
    .unwrap();
    assert_eq!(nz[0].shape.rank(), 2);
    assert!(nz[0].shape.dims[0].is_symbolic());
    assert_eq!(nz[0].shape.dims[1].as_concrete(), Some(3));
}

#[test]
fn test_domains_020_to_027_specialized_meta_and_fp32_coord_guard() {
    // 020 SparseGraph: SpMM & SDDMM
    let spmm = run_infer(
        sparse_graph::opcodes::SPMM,
        &[
            dense(&[101], ScalarDType::I32),
            dense(&[640], ScalarDType::I32),
            dense(&[100, 64], ScalarDType::F32),
        ],
        &[],
    )
    .unwrap();
    assert_eq!(spmm[0].shape, TensorShapeSpec::from_concrete(&[100, 64]).unwrap());

    // 021 SpatialIndex + 022 Deformable: FP32_COORD_REQUIRED guard!
    let knn_err = run_infer(
        spatial_index::opcodes::KNN,
        &[
            dense(&[2, 256, 3], ScalarDType::F16), // forbidden!
            dense(&[2, 1024, 3], ScalarDType::F32),
        ],
        &[("k", AttrValueSpec::I64(16))],
    );
    assert!(matches!(
        knn_err,
        Err(OpSchemaError::Fp32CoordViolation { arg_index: 0, .. })
    ));

    let def_err = run_infer(
        deformable::opcodes::DEFORM_SAMPLE_AGGREGATE,
        &[
            dense(&[2, 64, 64, 256], ScalarDType::BF16), // features BF16 allowed
            dense(&[2, 32, 32, 2], ScalarDType::BF16),   // coords BF16 forbidden!
        ],
        &[],
    );
    assert!(matches!(
        def_err,
        Err(OpSchemaError::Fp32CoordViolation { arg_index: 1, .. })
    ));

    let def_ok = run_infer(
        deformable::opcodes::DEFORM_SAMPLE_AGGREGATE,
        &[
            dense(&[2, 64, 64, 256], ScalarDType::BF16),
            dense(&[2, 32, 32, 2], ScalarDType::F32),
        ],
        &[],
    )
    .unwrap();
    assert_eq!(
        def_ok[0].shape,
        TensorShapeSpec::from_concrete(&[2, 32, 32, 256]).unwrap()
    );
    assert_eq!(def_ok[0].layout, LayoutContract::ChannelLast);
    let exec_bf16 = ExecutionContext::DEFAULT.with_precision(PrecisionPolicy::MixedBf16);
    assert_eq!(
        FiveAxisNumericPolicy::DEFORMABLE_FP32_COORD.resolve_compute_dtype(
            ScalarDType::F16,
            &exec_bf16,
            1
        ),
        ScalarDType::F32
    );

    // 023 EventDriven: Heaviside + LIF
    let lif = run_infer(
        event_driven::opcodes::LIF_STEP,
        &[
            dense(&[8, 512], ScalarDType::F32),
            dense(&[8, 512], ScalarDType::F32),
        ],
        &[],
    )
    .unwrap();
    assert_eq!(lif[0].format, StorageFormat::BitPacked1);
    assert_eq!(lif[1].as_dense_dtype(), Some(ScalarDType::F32));

    // 024 Spectral: RFFT & IRFFT
    let rfft = run_infer(
        spectral::opcodes::RFFT_ND,
        &[dense(&[4, 1024], ScalarDType::F32)],
        &[("axis", AttrValueSpec::I64(-1))],
    )
    .unwrap();
    assert_eq!(rfft[0].shape, TensorShapeSpec::from_concrete(&[4, 513]).unwrap());
    assert_eq!(rfft[0].as_dense_dtype(), Some(ScalarDType::C64));

    // 025 TemporalScan: Mamba-2 SSD Chunk Scan
    let ssd = run_infer(
        temporal_scan::opcodes::SSD_CHUNK_SCAN,
        &[
            dense(&[2, 2048, 32, 64], ScalarDType::BF16),
            dense(&[2, 2048, 32], ScalarDType::F32),
            dense(&[32], ScalarDType::F32),
            dense(&[2, 2048, 4, 128], ScalarDType::BF16),
            dense(&[2, 2048, 4, 128], ScalarDType::BF16),
        ],
        &[("emit_final_state", AttrValueSpec::Bool(true))],
    )
    .unwrap();
    assert_eq!(ssd[0].shape, TensorShapeSpec::from_concrete(&[2, 2048, 32, 64]).unwrap());
    assert_eq!(ssd[1].shape, TensorShapeSpec::from_concrete(&[2, 32, 64, 128]).unwrap());
    assert_eq!(ssd[1].as_dense_dtype(), Some(ScalarDType::F32));

    // 026 ScanSort: TopK & BoxNMS
    let tk = run_infer(
        scan_sort::opcodes::TOPK,
        &[dense(&[4, 128], ScalarDType::F32)],
        &[("k", AttrValueSpec::I64(5)), ("axis", AttrValueSpec::I64(-1))],
    )
    .unwrap();
    assert_eq!(tk[0].shape, TensorShapeSpec::from_concrete(&[4, 5]).unwrap());
    assert_eq!(tk[1].as_dense_dtype(), Some(ScalarDType::I64));

    let nms = run_infer(
        scan_sort::opcodes::BOX_NMS,
        &[
            dense(&[300, 4], ScalarDType::F32),
            dense(&[300], ScalarDType::F32),
        ],
        &[],
    )
    .unwrap();
    assert!(nms[0].shape.dims[0].is_symbolic());

    // 027 RaggedEmbed: RaggedEmbeddingBag
    let rag = run_infer(
        ragged_embed::opcodes::RAGGED_EMBEDDING_BAG,
        &[
            dense(&[50000, 256], ScalarDType::BF16),
            dense(&[1024], ScalarDType::I64),
            dense(&[33], ScalarDType::I64),
        ],
        &[],
    )
    .unwrap();
    assert_eq!(rag[0].shape, TensorShapeSpec::from_concrete(&[32, 256]).unwrap());

    // Verify exact ADR-018 hex flag parity
    let table = CoreOpTableView::pin_core_op_table();
    assert_eq!(
        table
            .get_by_opcode(deformable::opcodes::DEFORM_SAMPLE_AGGREGATE)
            .unwrap()
            .flags,
        OpFlags(0x0001_C001)
    );
    assert_eq!(
        table
            .get_by_opcode(event_driven::opcodes::HEAVISIDE_SURROGATE)
            .unwrap()
            .flags,
        OpFlags(0x0000_1003)
    );
    assert_eq!(
        table.get_by_opcode(quant::opcodes::SCALED_MATMUL).unwrap().domain,
        OpDomainTag::QUANT
    );
}

#[test]
fn bench_hot_path_lut_and_zero_alloc_meta_inference() {
    let table = CoreOpTableView::pin_core_op_table();
    let codes = [
        eltwise::opcodes::BINARY,
        linalg::opcodes::MATMUL,
        linalg::opcodes::SDPA,
        deformable::opcodes::DEFORM_SAMPLE_AGGREGATE,
    ];
    let n_lut = 2_000_000usize;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for i in 0..n_lut {
        let desc = table.get_by_opcode(black_box(codes[i & 3])).unwrap();
        acc = acc.wrapping_add(desc.flags.raw());
    }
    black_box(acc);
    let ns_lut = t0.elapsed().as_secs_f64() * 1e9 / (n_lut as f64);

    // Zero-alloc stack OpMeta::infer_meta benchmark on SDPA (4D GQA + LSE)
    let sdpa_desc = table.get_by_opcode(linalg::opcodes::SDPA).unwrap();
    let q = dense(&[2, 32, 512, 128], ScalarDType::BF16);
    let k = dense(&[2, 8, 1024, 128], ScalarDType::BF16);
    let v = dense(&[2, 8, 1024, 128], ScalarDType::BF16);
    let inputs = [q, k, v];
    let attrs = [("emit_lse", AttrValueSpec::Bool(true))];
    let mut out_buf = [TensorMetaSpec::scalar(ScalarDType::F32); 4];
    let n_infer = 500_000usize;
    let t1 = Instant::now();
    for _ in 0..n_infer {
        let mut resolver = ConcreteSymDimResolver::new();
        let mut ctx = MetaInferenceContext {
            opcode: linalg::opcodes::SDPA,
            inputs: black_box(&inputs),
            attrs: black_box(&attrs),
            resolver: &mut resolver,
            exec: ExecutionContext::DEFAULT,
            outputs: &mut out_buf,
            output_count: 0,
        };
        sdpa_desc.infer_meta(&mut ctx).unwrap();
        black_box(ctx.output_count);
    }
    let ns_infer = t1.elapsed().as_secs_f64() * 1e9 / (n_infer as f64);
    println!(
        "[synop-opschema hot-path] O(1) CoreOpTable lookup: {:.2} ns/op | zero-alloc SDPA infer_meta: {:.2} ns/op ({:.1} M infer/s)",
        ns_lut,
        ns_infer,
        1000.0 / ns_infer
    );
}
