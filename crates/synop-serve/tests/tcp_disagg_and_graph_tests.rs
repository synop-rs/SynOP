//! Integration verification for:
//! - Part A: Real zero-dependency cross-process/cross-node `TcpKvTransferBackend` & `TcpKvTransferServer`
//!   (`SKV1` binary wire framing, IEEE CRC-32, optional HMAC-SHA256, timeouts, peer-isolated abort)
//! - Part B: Real `CapturedGraphExec` capture, replay, invalidation, and CPU eager fallback in
//!   `DecodeGraphBucketRunner`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{PhiloxKey, ScalarDType, StorageFormat};
use synop_hal::{CapturedGraphExec, ExecutionStream, GraphCaptureService, HalResult};
use synop_serve::exec::disagg::{
    ieee_crc32, ieee_crc32_update, TcpKvFrameHeader, TCP_KV_HEADER_BYTES, TCP_KV_MAGIC,
    TCP_KV_MSG_ERR, TCP_KV_MSG_PUT_PAGE,
};
use synop_serve::*;

fn det_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * 3.5
        })
        .collect()
}

#[test]
fn test_ieee_crc32_standard_vector_and_header_roundtrip() {
    // Official IEEE 802.3 CRC-32 check value for ASCII "123456789".
    assert_eq!(ieee_crc32(b"123456789"), 0xCBF4_3926);

    // Streaming update must match single-pass CRC-32.
    let c = ieee_crc32_update(0, b"1234");
    let c = ieee_crc32_update(c, b"56789");
    assert_eq!(c, 0xCBF4_3926);

    let mut hdr = TcpKvFrameHeader {
        magic: TCP_KV_MAGIC,
        flags: 0,
        msg_type: TCP_KV_MSG_PUT_PAGE,
        wr_id: 0x0102_0304_0506_0708,
        dst_page_id: 42,
        k_dtype: ScalarDType::F32 as u8,
        v_dtype: ScalarDType::I8 as u8,
        k_rank: 3,
        v_rank: 3,
        k_dims: [4, 2, 8, 0],
        v_dims: [4, 2, 8, 0],
        k_byte_len: 256,
        v_byte_len: 64,
        crc32_checksum: 0,
    };
    hdr.crc32_checksum = hdr.compute_crc32(&[0x11; 256], &[0x22; 64]);
    let raw = hdr.encode();
    assert_eq!(raw.len(), TCP_KV_HEADER_BYTES);
    let decoded = TcpKvFrameHeader::decode(&raw).unwrap();
    assert_eq!(decoded, hdr);

    let mut bad = raw;
    bad[0] = b'X';
    assert!(TcpKvFrameHeader::decode(&bad).is_err());
}

#[test]
fn test_tcp_disagg_prefill_to_decode_multi_dtype_bit_exact_through_port() {
    let prefill_ctx = ComputeContext::cpu(2).unwrap();
    let decode_ctx = ComputeContext::cpu(2).unwrap();

    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 8, 2).unwrap();
    let prefill_pool = PagedKvPool::new(prefill_ctx.device_handle(), qdesc, 16).unwrap();
    let decode_pool = PagedKvPool::new(decode_ctx.device_handle(), qdesc, 16).unwrap();
    let prefill_kv =
        KvCacheManager::new(prefill_ctx.device_handle(), qdesc, Arc::clone(&prefill_pool)).unwrap();
    let decode_kv =
        KvCacheManager::new(decode_ctx.device_handle(), qdesc, Arc::clone(&decode_pool)).unwrap();

    // Start real Decode-side TCP KV receiver on ephemeral loopback port.
    let server = TcpKvTransferServer::bind(
        "127.0.0.1:0",
        Arc::clone(&decode_pool),
        Arc::clone(&decode_ctx),
        Duration::from_secs(2),
    )
    .unwrap();
    assert!(server.is_running());

    // Configure Prefill-side TcpKvTransferBackend + full DisaggregatedKvTransferPort.
    let backend = TcpKvTransferBackend::new(
        Arc::clone(&prefill_pool),
        Arc::clone(&prefill_ctx),
        Duration::from_secs(2),
    );
    backend.register_peer_addr(10, server.local_addr());

    let wake = Arc::new(AsyncWakeHandle::new());
    let queue = EngineCoreQueue::new(32, 8, Arc::clone(&wake)).unwrap();
    let sched = ContinuousBatchScheduler::new(TokenBudgetPlanner::default(), Arc::clone(&queue)).unwrap();
    let mut tcfg = TelemetryConfig::default_with_key(PhiloxKey::from_u64(42, 7));
    tcfg.sampling_rate_ppm = 1_000_000;
    let tel = LiveTelemetrySidecar::new(tcfg).unwrap();

    let dcfg = DisaggConfig::new(DisaggRole::Prefill, 1, [0x5A; 32]).unwrap();
    let port = DisaggregatedKvTransferPort::new(
        dcfg,
        Arc::clone(&prefill_kv),
        Arc::clone(&sched),
        Arc::clone(&backend) as Arc<dyn KvTransferBackend>,
        Some(Arc::clone(&tel)),
    )
    .unwrap();
    port.cache_peer_grant(VerifiedRemoteSlabGrant {
        peer_id: 10,
        peer_role: DisaggRole::Decode,
        transport: KvTransportKind::HostStagingFallback,
        remote_page_bytes: qdesc.block_bytes,
        remote_total_pages: 16,
        peer_device_handle: decode_ctx.device_handle(),
        cached_at_ns: monotonic_now_ns(),
        comm_epoch: 1,
    })
    .unwrap();

    // Allocate 5 pages on both Prefill and Decode nodes covering F32, I8, U8, F8E4M3FN, and BF16!
    let (r1, s1) = queue.alloc_request_and_seq_id();
    prefill_kv.allocate_sequence(r1, s1, 5).unwrap();
    decode_kv.allocate_sequence(r1, s1, 5).unwrap();

    // Page 0: F32
    let k0_f32 = det_f32(64, 1001);
    let v0_f32 = det_f32(64, 1002);
    let k0 = DenseTensor::from_f32_slice(&prefill_ctx, &[4, 2, 8], &k0_f32).unwrap();
    let v0 = DenseTensor::from_f32_slice(&prefill_ctx, &[4, 2, 8], &v0_f32).unwrap();
    let k0_raw = k0.to_raw_bytes(&prefill_ctx).unwrap();
    let v0_raw = v0.to_raw_bytes(&prefill_ctx).unwrap();
    prefill_kv.write_page_tensors(s1, 0, k0, v0).unwrap();

    // Page 1: INT8 quantized KV
    let k1_raw: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(3).wrapping_sub(90)).collect();
    let v1_raw: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(5).wrapping_add(17)).collect();
    let k1 = DenseTensor::from_raw_bytes(&prefill_ctx, &[4, 2, 8], StorageFormat::Dense(ScalarDType::I8), &k1_raw).unwrap();
    let v1 = DenseTensor::from_raw_bytes(&prefill_ctx, &[4, 2, 8], StorageFormat::Dense(ScalarDType::I8), &v1_raw).unwrap();
    prefill_kv.write_page_tensors(s1, 1, k1, v1).unwrap();

    // Page 2: UINT8 quantized KV
    let k2_raw: Vec<u8> = (0u8..64).map(|i| i ^ 0xA5).collect();
    let v2_raw: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(11) ^ 0x3C).collect();
    let k2 = DenseTensor::from_raw_bytes(&prefill_ctx, &[4, 2, 8], StorageFormat::Dense(ScalarDType::U8), &k2_raw).unwrap();
    let v2 = DenseTensor::from_raw_bytes(&prefill_ctx, &[4, 2, 8], StorageFormat::Dense(ScalarDType::U8), &v2_raw).unwrap();
    prefill_kv.write_page_tensors(s1, 2, k2, v2).unwrap();

    // Page 3: FP8 E4M3FN quantized KV
    let k3_raw: Vec<u8> = (0u8..64).map(|i| (i & 0x7E) | 0x20).collect();
    let v3_raw: Vec<u8> = (0u8..64).map(|i| ((i.wrapping_mul(7)) & 0x7E) | 0x10).collect();
    let k3 = DenseTensor::from_raw_bytes(&prefill_ctx, &[4, 2, 8], StorageFormat::Dense(ScalarDType::F8E4M3FN), &k3_raw).unwrap();
    let v3 = DenseTensor::from_raw_bytes(&prefill_ctx, &[4, 2, 8], StorageFormat::Dense(ScalarDType::F8E4M3FN), &v3_raw).unwrap();
    prefill_kv.write_page_tensors(s1, 3, k3, v3).unwrap();

    // Page 4: BF16
    let k4_bits: Vec<u16> = (0u16..64).map(|i| 0x3F80u16.wrapping_add(i)).collect();
    let v4_bits: Vec<u16> = (0u16..64).map(|i| 0x4000u16.wrapping_add(i * 2)).collect();
    let k4 = DenseTensor::from_bf16_slice(&prefill_ctx, &[4, 2, 8], &k4_bits).unwrap();
    let v4 = DenseTensor::from_bf16_slice(&prefill_ctx, &[4, 2, 8], &v4_bits).unwrap();
    let k4_raw = k4.to_raw_bytes(&prefill_ctx).unwrap();
    let v4_raw = v4.to_raw_bytes(&prefill_ctx).unwrap();
    prefill_kv.write_page_tensors(s1, 4, k4, v4).unwrap();

    let src_ids = prefill_kv.sequence_page_ids(s1).unwrap();
    let dst_ids = decode_kv.sequence_page_ids(s1).unwrap();
    let runs = DisaggregatedKvTransferPort::coalesce_page_runs(&src_ids, &dst_ids, qdesc.block_bytes).unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].page_count, 5);

    let (_wr_id, _fence) = port
        .transfer_kv_layer_async(&KvLayerTransferRequest {
            req_id: r1,
            seq_id: s1,
            peer_id: 10,
            layer_start: 0,
            layer_end: 2,
            total_layers: 2,
            src_pages: src_ids.clone(),
            dst_pages: dst_ids.clone(),
            page_bytes: qdesc.block_bytes,
            deadline_ns: monotonic_now_ns() + 5_000_000_000,
        })
        .unwrap();
    assert_eq!(prefill_kv.pinned_pages(), 5);

    let mut ready_out = Vec::new();
    let outcome = port
        .poll_cq_and_notify_ready(Duration::from_millis(50), 1, &mut ready_out)
        .unwrap();
    assert_eq!(outcome, WaitOutcome::Signaled);
    assert_eq!(ready_out.len(), 2);
    assert_eq!(prefill_kv.pinned_pages(), 0);

    // Verify bit-exact arrival on Decode pool for all 5 pages & exact dtypes!
    let expected: &[(usize, ScalarDType, &[u8], &[u8])] = &[
        (0, ScalarDType::F32, &k0_raw, &v0_raw),
        (1, ScalarDType::I8, &k1_raw, &v1_raw),
        (2, ScalarDType::U8, &k2_raw, &v2_raw),
        (3, ScalarDType::F8E4M3FN, &k3_raw, &v3_raw),
        (4, ScalarDType::BF16, &k4_raw, &v4_raw),
    ];
    let mut expected_total_bytes = 0u64;
    for &(page_idx, expected_dt, exp_k, exp_v) in expected {
        let (dk, dv) = decode_kv.read_page_tensors(s1, page_idx).unwrap().unwrap();
        assert_eq!(dk.dtype(), expected_dt);
        assert_eq!(dv.dtype(), expected_dt);
        assert_eq!(&dk.dims()[..dk.rank()], &[4, 2, 8]);
        assert_eq!(&dv.dims()[..dv.rank()], &[4, 2, 8]);
        assert_eq!(dk.to_raw_bytes(&decode_ctx).unwrap(), exp_k);
        assert_eq!(dv.to_raw_bytes(&decode_ctx).unwrap(), exp_v);
        expected_total_bytes += (exp_k.len() + exp_v.len()) as u64;
    }

    assert_eq!(backend.telemetry().pages_sent(), 5);
    assert_eq!(server.telemetry().pages_received(), 5);
    assert_eq!(backend.telemetry().bytes_sent(), expected_total_bytes);
    assert_eq!(server.telemetry().bytes_received(), expected_total_bytes);
    assert_eq!(server.telemetry().checksum_errors(), 0);
    assert_eq!(backend.telemetry().io_errors(), 0);

    // Second transfer over the pooled persistent TCP connection verifies socket reuse!
    let (_wr2, _fence2) = port
        .transfer_kv_layer_async(&KvLayerTransferRequest {
            req_id: r1,
            seq_id: s1,
            peer_id: 10,
            layer_start: 0,
            layer_end: 1,
            total_layers: 2,
            src_pages: vec![src_ids[0]],
            dst_pages: vec![dst_ids[0]],
            page_bytes: qdesc.block_bytes,
            deadline_ns: monotonic_now_ns() + 5_000_000_000,
        })
        .unwrap();
    ready_out.clear();
    assert_eq!(
        port.poll_cq_and_notify_ready(Duration::from_millis(50), 2, &mut ready_out)
            .unwrap(),
        WaitOutcome::Signaled
    );
    assert_eq!(backend.telemetry().pages_sent(), 6);
    assert_eq!(server.telemetry().pages_received(), 6);

    server.shutdown();
    assert!(!server.is_running());
}

#[test]
fn test_tcp_disagg_hmac_sha256_auth_and_mismatch_rejection() {
    let prefill_ctx = ComputeContext::cpu(2).unwrap();
    let decode_ctx = ComputeContext::cpu(2).unwrap();
    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 4, 1).unwrap();
    let src_pool = PagedKvPool::new(prefill_ctx.device_handle(), qdesc, 8).unwrap();
    let dst_pool = PagedKvPool::new(decode_ctx.device_handle(), qdesc, 8).unwrap();

    let key_good = [0x3Cu8; 32];
    let key_bad = [0xC3u8; 32];

    let server = TcpKvTransferServer::bind_with_auth(
        "127.0.0.1:0",
        Arc::clone(&dst_pool),
        Arc::clone(&decode_ctx),
        Duration::from_secs(2),
        Some(key_good),
    )
    .unwrap();

    let k_data = det_f32(32, 3001);
    let v_data = det_f32(32, 3002);
    src_pool
        .write_page_kv(
            PagedBlockId(0),
            DenseTensor::from_f32_slice(&prefill_ctx, &[4, 2, 4], &k_data).unwrap(),
            DenseTensor::from_f32_slice(&prefill_ctx, &[4, 2, 4], &v_data).unwrap(),
        )
        .unwrap();

    let run = CoalescedPageRun {
        local_byte_offset: 0,
        remote_byte_offset: 0,
        byte_len: qdesc.block_bytes as u32,
        page_count: 1,
        start_src_page: 0,
        start_dst_page: 0,
    };

    // Wrong key MUST be rejected before touching Decode pool.
    let bad_backend = TcpKvTransferBackend::new_with_auth(
        Arc::clone(&src_pool),
        Arc::clone(&prefill_ctx),
        Duration::from_secs(2),
        Some(key_bad),
    );
    bad_backend.register_peer_addr(1, server.local_addr());
    let err = bad_backend.submit_runs(1, 10, &[run]).unwrap_err();
    assert!(
        matches!(err, DisaggError::Backend(_)),
        "expected auth rejection Backend error, got {err:?}"
    );
    assert!(dst_pool.read_page_kv(PagedBlockId(0)).unwrap().is_none());
    assert!(server.telemetry().auth_errors() >= 1);

    // Matching key succeeds bit-exactly!
    let good_backend = TcpKvTransferBackend::new_with_auth(
        Arc::clone(&src_pool),
        Arc::clone(&prefill_ctx),
        Duration::from_secs(2),
        Some(key_good),
    );
    good_backend.register_peer_addr(1, server.local_addr());
    good_backend.submit_runs(1, 11, &[run]).unwrap();
    let mut done = Vec::new();
    assert_eq!(good_backend.poll_completions(&mut done).unwrap(), 1);
    assert_eq!(done, vec![11]);

    let (dk, dv) = dst_pool.read_page_kv(PagedBlockId(0)).unwrap().unwrap();
    assert_eq!(dk.to_f32_vec(&decode_ctx).unwrap(), k_data);
    assert_eq!(dv.to_f32_vec(&decode_ctx).unwrap(), v_data);
    assert_eq!(server.telemetry().pages_received(), 1);

    server.shutdown();
}

#[test]
fn test_tcp_disagg_crc32_corruption_rejected_over_real_socket() {
    let decode_ctx = ComputeContext::cpu(2).unwrap();
    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 4, 1).unwrap();
    let dst_pool = PagedKvPool::new(decode_ctx.device_handle(), qdesc, 8).unwrap();

    let server = TcpKvTransferServer::bind(
        "127.0.0.1:0",
        Arc::clone(&dst_pool),
        Arc::clone(&decode_ctx),
        Duration::from_secs(2),
    )
    .unwrap();

    // Build a valid SKV1 PUT_PAGE frame, then flip 1 bit in K payload before sending over TCP!
    let k_orig: Vec<u8> = (0u8..128).collect();
    let v_orig: Vec<u8> = (0u8..128).rev().collect();
    let mut hdr = TcpKvFrameHeader {
        magic: TCP_KV_MAGIC,
        flags: 0,
        msg_type: TCP_KV_MSG_PUT_PAGE,
        wr_id: 777,
        dst_page_id: 0,
        k_dtype: ScalarDType::F32 as u8,
        v_dtype: ScalarDType::F32 as u8,
        k_rank: 3,
        v_rank: 3,
        k_dims: [4, 2, 4, 0],
        v_dims: [4, 2, 4, 0],
        k_byte_len: k_orig.len() as u32,
        v_byte_len: v_orig.len() as u32,
        crc32_checksum: 0,
    };
    hdr.crc32_checksum = hdr.compute_crc32(&k_orig, &v_orig);
    let raw_hdr = hdr.encode();

    let mut k_corrupt = k_orig.clone();
    k_corrupt[17] ^= 0x01; // Single-bit corruption on the wire!

    let mut stream = TcpStream::connect_timeout(&server.local_addr(), Duration::from_secs(1)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    stream.write_all(&raw_hdr).unwrap();
    stream.write_all(&k_corrupt).unwrap();
    stream.write_all(&v_orig).unwrap();
    stream.flush().unwrap();

    // Server must reply with a valid SKV1 ERR frame and reject the corrupted page!
    let mut reply_raw = [0u8; TCP_KV_HEADER_BYTES];
    stream.read_exact(&mut reply_raw).unwrap();
    let reply = TcpKvFrameHeader::decode(&reply_raw).unwrap();
    assert_eq!(reply.msg_type, TCP_KV_MSG_ERR);
    assert_eq!(reply.wr_id, 777);
    assert_eq!(reply.dst_page_id, 0);
    let mut err_body = vec![0u8; reply.k_byte_len as usize];
    stream.read_exact(&mut err_body).unwrap();
    assert_eq!(reply.compute_crc32(&err_body, &[]), reply.crc32_checksum);
    let reason = String::from_utf8_lossy(&err_body);
    assert!(reason.contains("CRC-32"), "unexpected ERR reason: {reason}");

    assert_eq!(server.telemetry().checksum_errors(), 1);
    assert_eq!(server.telemetry().pages_received(), 0);
    assert!(
        dst_pool.read_page_kv(PagedBlockId(0)).unwrap().is_none(),
        "corrupted page MUST NOT be written into Decode PagedKvPool"
    );

    drop(stream);
    server.shutdown();
}

#[test]
fn test_tcp_disagg_peer_isolated_abort_and_stalled_peer_timeout() {
    let prefill_ctx = ComputeContext::cpu(2).unwrap();
    let decode_ctx = ComputeContext::cpu(2).unwrap();
    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 4, 1).unwrap();

    let src_pool = PagedKvPool::new(prefill_ctx.device_handle(), qdesc, 16).unwrap();
    let victim_pool = PagedKvPool::new(decode_ctx.device_handle(), qdesc, 16).unwrap();
    let survivor_pool = PagedKvPool::new(decode_ctx.device_handle(), qdesc, 16).unwrap();

    let src_kv = KvCacheManager::new(prefill_ctx.device_handle(), qdesc, Arc::clone(&src_pool)).unwrap();

    let server_victim = TcpKvTransferServer::bind(
        "127.0.0.1:0",
        Arc::clone(&victim_pool),
        Arc::clone(&decode_ctx),
        Duration::from_secs(2),
    )
    .unwrap();
    let server_survivor = TcpKvTransferServer::bind(
        "127.0.0.1:0",
        Arc::clone(&survivor_pool),
        Arc::clone(&decode_ctx),
        Duration::from_secs(2),
    )
    .unwrap();

    let backend = TcpKvTransferBackend::new(
        Arc::clone(&src_pool),
        Arc::clone(&prefill_ctx),
        Duration::from_millis(150),
    );
    backend.register_peer_addr(10, server_victim.local_addr());
    backend.register_peer_addr(20, server_survivor.local_addr());

    let wake = Arc::new(AsyncWakeHandle::new());
    let queue = EngineCoreQueue::new(32, 8, Arc::clone(&wake)).unwrap();
    let sched = ContinuousBatchScheduler::new(TokenBudgetPlanner::default(), Arc::clone(&queue)).unwrap();
    let dcfg = DisaggConfig::new(DisaggRole::Prefill, 1, [0x77; 32]).unwrap();
    let port = DisaggregatedKvTransferPort::new(
        dcfg,
        Arc::clone(&src_kv),
        Arc::clone(&sched),
        Arc::clone(&backend) as Arc<dyn KvTransferBackend>,
        None,
    )
    .unwrap();

    for peer_id in [10u32, 20u32] {
        port.cache_peer_grant(VerifiedRemoteSlabGrant {
            peer_id,
            peer_role: DisaggRole::Decode,
            transport: KvTransportKind::HostStagingFallback,
            remote_page_bytes: qdesc.block_bytes,
            remote_total_pages: 16,
            peer_device_handle: decode_ctx.device_handle(),
            cached_at_ns: monotonic_now_ns(),
            comm_epoch: 1,
        })
        .unwrap();
    }

    let (r1, s1) = queue.alloc_request_and_seq_id();
    src_kv.allocate_sequence(r1, s1, 2).unwrap();
    let k0 = det_f32(32, 5001);
    let v0 = det_f32(32, 5002);
    let k1 = det_f32(32, 5003);
    let v1 = det_f32(32, 5004);
    src_kv
        .write_page_tensors(
            s1,
            0,
            DenseTensor::from_f32_slice(&prefill_ctx, &[4, 2, 4], &k0).unwrap(),
            DenseTensor::from_f32_slice(&prefill_ctx, &[4, 2, 4], &v0).unwrap(),
        )
        .unwrap();
    src_kv
        .write_page_tensors(
            s1,
            1,
            DenseTensor::from_f32_slice(&prefill_ctx, &[4, 2, 4], &k1).unwrap(),
            DenseTensor::from_f32_slice(&prefill_ctx, &[4, 2, 4], &v1).unwrap(),
        )
        .unwrap();
    let src_ids = src_kv.sequence_page_ids(s1).unwrap();

    // Transfer page 0 to both victim (10) and survivor (20) first to establish pooled sockets.
    port.transfer_kv_layer_async(&KvLayerTransferRequest {
        req_id: r1,
        seq_id: s1,
        peer_id: 10,
        layer_start: 0,
        layer_end: 1,
        total_layers: 1,
        src_pages: vec![src_ids[0]],
        dst_pages: vec![PagedBlockId(0)],
        page_bytes: qdesc.block_bytes,
        deadline_ns: monotonic_now_ns() + 5_000_000_000,
    })
    .unwrap();
    port.transfer_kv_layer_async(&KvLayerTransferRequest {
        req_id: r1,
        seq_id: s1,
        peer_id: 20,
        layer_start: 0,
        layer_end: 1,
        total_layers: 1,
        src_pages: vec![src_ids[0]],
        dst_pages: vec![PagedBlockId(0)],
        page_bytes: qdesc.block_bytes,
        deadline_ns: monotonic_now_ns() + 5_000_000_000,
    })
    .unwrap();

    // Abort ONLY victim peer 10!
    let report = port.handle_peer_abort(10).unwrap();
    assert_eq!(report.peer_id, 10);
    assert_eq!(report.qp_flushed_wrs, 1);
    assert_eq!(report.released_leases, 1);
    assert!(backend.is_peer_aborted(10));
    assert!(!backend.is_peer_aborted(20));

    // Victim peer 10 MUST reject new transfers with TransportAborted.
    let victim_err = backend
        .submit_runs(
            10,
            99,
            &[CoalescedPageRun {
                local_byte_offset: 0,
                remote_byte_offset: 0,
                byte_len: qdesc.block_bytes as u32,
                page_count: 1,
                start_src_page: src_ids[1].0,
                start_dst_page: 1,
            }],
        )
        .unwrap_err();
    assert!(matches!(victim_err, DisaggError::TransportAborted { peer_id: 10, .. }));

    // Poll completion for surviving peer 20's first WR, then transfer page 1 to survivor peer 20!
    let mut ready = Vec::new();
    assert_eq!(
        port.poll_cq_and_notify_ready(Duration::from_millis(50), 1, &mut ready)
            .unwrap(),
        WaitOutcome::Signaled
    );
    assert_eq!(ready.len(), 1);
    assert_eq!(src_kv.pinned_pages(), 0);

    port.transfer_kv_layer_async(&KvLayerTransferRequest {
        req_id: r1,
        seq_id: s1,
        peer_id: 20,
        layer_start: 0,
        layer_end: 1,
        total_layers: 1,
        src_pages: vec![src_ids[1]],
        dst_pages: vec![PagedBlockId(1)],
        page_bytes: qdesc.block_bytes,
        deadline_ns: monotonic_now_ns() + 5_000_000_000,
    })
    .unwrap();
    ready.clear();
    assert_eq!(
        port.poll_cq_and_notify_ready(Duration::from_millis(50), 2, &mut ready)
            .unwrap(),
        WaitOutcome::Signaled
    );
    assert_eq!(ready.len(), 1);
    assert_eq!(src_kv.pinned_pages(), 0);

    let (sk1, sv1) = survivor_pool.read_page_kv(PagedBlockId(1)).unwrap().unwrap();
    assert_eq!(sk1.to_f32_vec(&decode_ctx).unwrap(), k1);
    assert_eq!(sv1.to_f32_vec(&decode_ctx).unwrap(), v1);

    // Stalled peer timeout check: accept TCP connection and never reply -> MUST time out cleanly!
    let stall_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stall_addr = stall_listener.local_addr().unwrap();
    let stall_thread = thread::spawn(move || {
        if let Ok((_sock, _)) = stall_listener.accept() {
            thread::sleep(Duration::from_millis(400));
        }
    });
    backend.register_peer_addr(30, stall_addr);
    let t0 = Instant::now();
    let stall_res = backend.submit_runs(
        30,
        123,
        &[CoalescedPageRun {
            local_byte_offset: 0,
            remote_byte_offset: 0,
            byte_len: qdesc.block_bytes as u32,
            page_count: 1,
            start_src_page: src_ids[0].0,
            start_dst_page: 0,
        }],
    );
    let elapsed = t0.elapsed();
    assert!(stall_res.is_err(), "stalled peer must time out with error");
    assert!(
        elapsed < Duration::from_secs(2),
        "stalled peer hung longer than bounded timeout: {elapsed:?}"
    );

    let _ = stall_thread.join();
    server_victim.shutdown();
    server_survivor.shutdown();
}

// ============================================================================
// Part B — DecodeGraphBucketRunner: CPU Eager Fallback + Real GraphCaptureService
// ============================================================================

struct RecordingGraphExec {
    replays: AtomicU64,
    total_launches: Arc<AtomicU64>,
    live_handles: Arc<AtomicUsize>,
}

impl CapturedGraphExec for RecordingGraphExec {
    fn replay_count(&self) -> u64 {
        self.replays.load(Ordering::Relaxed)
    }

    fn launch_on(&self, _stream: &dyn ExecutionStream) -> HalResult<()> {
        self.replays.fetch_add(1, Ordering::Relaxed);
        self.total_launches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for RecordingGraphExec {
    fn drop(&mut self) {
        self.live_handles.fetch_sub(1, Ordering::AcqRel);
    }
}

struct RecordingGraphCaptureService {
    captures: AtomicU64,
    total_launches: Arc<AtomicU64>,
    live_handles: Arc<AtomicUsize>,
}

impl GraphCaptureService for RecordingGraphCaptureService {
    fn capture_stream(
        &self,
        _stream: &dyn ExecutionStream,
        record_fn: &mut dyn FnMut() -> HalResult<()>,
    ) -> HalResult<Box<dyn CapturedGraphExec>> {
        record_fn()?;
        self.captures.fetch_add(1, Ordering::Relaxed);
        self.live_handles.fetch_add(1, Ordering::AcqRel);
        Ok(Box::new(RecordingGraphExec {
            replays: AtomicU64::new(0),
            total_launches: Arc::clone(&self.total_launches),
            live_handles: Arc::clone(&self.live_handles),
        }))
    }
}

#[test]
fn test_decode_graph_bucket_runner_cpu_fallback_and_real_capture_replay_invalidate() {
    // 1. CPU clean fallback: no GraphCaptureService registered -> capture_bucket runs eagerly
    //    and returns Ok(false) without falsely marking captured!
    let cpu_ctx = ComputeContext::cpu(2).unwrap();
    let runner = DecodeGraphBucketRunner::default();

    let mut eager_runs = 0usize;
    let captured = runner
        .capture_bucket(&cpu_ctx, 4, || {
            eager_runs += 1;
            Ok(())
        })
        .unwrap();
    assert!(!captured, "CPU context must not claim a hardware graph was captured");
    assert_eq!(eager_runs, 1);
    assert!(!runner.has_live_graph(4));
    assert!(!runner.replay_bucket(&cpu_ctx, 4).unwrap());
    assert_eq!(runner.total_graph_replays(), 0);

    let st4 = runner
        .snapshot_stats()
        .into_iter()
        .find(|s| s.bucket_size == 4)
        .unwrap();
    assert!(!st4.captured);
    assert_eq!(st4.eager_fallback_count, 1);
    assert_eq!(st4.replay_count, 0);

    // Unknown bucket must be rejected without executing record_fn.
    assert!(runner.capture_bucket(&cpu_ctx, 3, || Ok(())).is_err());

    // Backwards-compatible mark_captured + run_bucketed behavior remains intact.
    runner.mark_captured(2).unwrap();
    let (eff, used) = runner.run_bucketed(2, |b| Ok(b * 10)).unwrap();
    assert_eq!((eff, used), (20, Some(2)));
    assert_eq!(runner.total_graph_replays(), 1);
    runner.invalidate_all_graphs();
    assert!(!runner.snapshot_stats().into_iter().any(|s| s.captured));

    // 2. Real GraphCaptureService + CapturedGraphExec lifecycle: capture -> replay -> error handling -> invalidate!
    let total_launches = Arc::new(AtomicU64::new(0));
    let live_handles = Arc::new(AtomicUsize::new(0));
    let svc = Arc::new(RecordingGraphCaptureService {
        captures: AtomicU64::new(0),
        total_launches: Arc::clone(&total_launches),
        live_handles: Arc::clone(&live_handles),
    });
    let dyn_svc: Arc<dyn GraphCaptureService> = svc.clone();
    let graph_ctx = ComputeContext::cpu(2).unwrap();
    graph_ctx.register_service(Arc::new(dyn_svc));

    let runner2 = DecodeGraphBucketRunner::new(vec![1, 4, 8]).unwrap();
    let mut record_invocations = 0usize;
    assert!(runner2
        .capture_bucket(&graph_ctx, 4, || {
            record_invocations += 1;
            Ok(())
        })
        .unwrap());
    assert_eq!(record_invocations, 1);
    assert_eq!(svc.captures.load(Ordering::Relaxed), 1);
    assert!(runner2.has_live_graph(4));
    assert_eq!(live_handles.load(Ordering::Acquire), 1);

    // Replay captured bucket 4 three times -> invokes CapturedGraphExec::launch_on 3 times!
    for _ in 0..3 {
        assert!(runner2.replay_bucket(&graph_ctx, 4).unwrap());
    }
    assert_eq!(total_launches.load(Ordering::Relaxed), 3);
    assert_eq!(runner2.total_graph_replays(), 3);

    // Uncaptured bucket 8 returns Ok(false) on replay_bucket.
    assert!(!runner2.replay_bucket(&graph_ctx, 8).unwrap());

    // Capture failure inside record_fn must propagate exact ServeError without storing a graph.
    let err = runner2
        .capture_bucket(&graph_ctx, 8, || {
            Err(ServeError::InvalidConfig {
                reason: "simulated capture failure",
            })
        })
        .unwrap_err();
    assert!(matches!(
        err,
        ServeError::InvalidConfig {
            reason: "simulated capture failure"
        }
    ));
    assert!(!runner2.has_live_graph(8));
    assert_eq!(live_handles.load(Ordering::Acquire), 1);

    // Capture bucket 8 cleanly and replay twice.
    assert!(runner2.capture_bucket(&graph_ctx, 8, || Ok(())).unwrap());
    assert!(runner2.has_live_graph(8));
    assert_eq!(live_handles.load(Ordering::Acquire), 2);
    assert!(runner2.replay_bucket(&graph_ctx, 8).unwrap());
    assert!(runner2.replay_bucket(&graph_ctx, 8).unwrap());
    assert_eq!(total_launches.load(Ordering::Relaxed), 5);
    assert_eq!(runner2.total_graph_replays(), 5);

    // Invalidate all graphs -> drops both live CapturedGraphExec handles and resets captured flags!
    runner2.invalidate_all_graphs();
    assert_eq!(live_handles.load(Ordering::Acquire), 0);
    assert!(!runner2.has_live_graph(4));
    assert!(!runner2.has_live_graph(8));
    assert!(!runner2.snapshot_stats().into_iter().any(|s| s.captured));
    assert!(!runner2.replay_bucket(&graph_ctx, 4).unwrap());
}
