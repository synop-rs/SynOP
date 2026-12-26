//! Hardware L2 Cache Persistence Pinning unit & integration tests (CPU-safe, runs with `CUDA_VISIBLE_DEVICES=`).
//!
//! Verifies:
//! 1. `L2AccessProperty` ABI representation and `L2CacheCapabilities::unsupported_with_l2`.
//! 2. `L2AccessPolicyWindow::persisting` & `disabled` validation edge cases (NaN, Inf, <0, >1, null ptr, miss_prop).
//! 3. `CpuDevice` default `HardwareDevice` L2 methods cleanly report unsupported (`HalError::UnsupportedCapability`).
//! 4. `StreamL2PinGuard` RAII lifecycle on an in-memory `HardwareDevice`:
//!    - `pin()` calls `set_stream_l2_access_window`
//!    - `Drop` automatically invokes `clear_stream_l2_access_window` (`num_bytes == 0`, `Normal` / `Normal`)
//!    - `release()` explicitly clears once without double-clearing on `Drop`
//!    - Errors on `pin()` or `release()` propagate cleanly without spurious clears.

use core::any::Any;
use std::sync::{Arc, Mutex};

use synop_hal::{
    AllocHint, CompiledKernel, CopyEndpoint, CpuDevice, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, EventFlags, ExecutionContext, ExecutionStream, HalError,
    HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec, L2AccessPolicyWindow,
    L2AccessProperty, L2CacheCapabilities, PartitionId, StreamGenId, StreamId, StreamKey,
    StreamL2PinGuard, StreamLeaseKind, StreamPriority,
};

// ============================================================================
// 1. Core Type & Validation Tests
// ============================================================================

#[test]
fn l2_access_property_abi_and_capabilities_helper() {
    assert_eq!(core::mem::size_of::<L2AccessProperty>(), 4);
    assert_eq!(L2AccessProperty::Normal as i32, 0);
    assert_eq!(L2AccessProperty::Streaming as i32, 1);
    assert_eq!(L2AccessProperty::Persisting as i32, 2);

    let caps = L2CacheCapabilities::unsupported_with_l2(48 * 1024 * 1024);
    assert_eq!(caps.l2_cache_bytes, 48 * 1024 * 1024);
    assert_eq!(caps.max_persisting_l2_bytes, 0);
    assert_eq!(caps.max_access_policy_window_bytes, 0);
    assert!(!caps.supports_l2_pinning);
}

#[test]
fn l2_access_policy_window_persisting_validation_and_disabled() {
    // Rejects NaN, +/-Inf, <0, >1
    for bad_ratio in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0001_f32,
        -1.0_f32,
        1.0001_f32,
        2.0_f32,
    ] {
        let err = L2AccessPolicyWindow::persisting(0x1000, 4096, bad_ratio)
            .expect_err("out-of-range or non-finite hit_ratio must be rejected");
        assert!(
            matches!(err, HalError::InvalidArgument { .. }),
            "expected InvalidArgument for hit_ratio={bad_ratio}, got {err:?}"
        );
    }

    // Rejects null base_ptr when num_bytes > 0
    let null_err = L2AccessPolicyWindow::persisting(0, 4096, 1.0)
        .expect_err("null base_ptr with num_bytes > 0 must be rejected");
    assert!(matches!(null_err, HalError::NullPointer { .. }));

    // Accepts valid persisting windows including boundary hit ratios 0.0 and 1.0
    let win = L2AccessPolicyWindow::persisting(0x7f00_0000_1000, 16 * 1024 * 1024, 0.75)
        .expect("valid persisting window");
    assert_eq!(win.base_ptr, 0x7f00_0000_1000);
    assert_eq!(win.num_bytes, 16 * 1024 * 1024);
    assert_eq!(win.hit_ratio, 0.75);
    assert_eq!(win.hit_prop, L2AccessProperty::Persisting);
    assert_eq!(win.miss_prop, L2AccessProperty::Streaming);
    assert!(!win.is_disabled());
    assert!(win.validate().is_ok());

    let w_zero_ratio = L2AccessPolicyWindow::persisting(0x2000, 64, 0.0).expect("hit_ratio=0.0");
    assert_eq!(w_zero_ratio.hit_ratio, 0.0);
    let w_one_ratio = L2AccessPolicyWindow::persisting(0x2000, 64, 1.0).expect("hit_ratio=1.0");
    assert_eq!(w_one_ratio.hit_ratio, 1.0);

    // Zero-byte window with null ptr is allowed (CUDA reset semantics)
    let w_empty = L2AccessPolicyWindow::persisting(0, 0, 0.0).expect("zero-byte window");
    assert!(w_empty.is_disabled());

    // Official disabled reset window
    let dis = L2AccessPolicyWindow::disabled();
    assert_eq!(dis.base_ptr, 0);
    assert_eq!(dis.num_bytes, 0);
    assert_eq!(dis.hit_ratio, 0.0);
    assert_eq!(dis.hit_prop, L2AccessProperty::Normal);
    assert_eq!(dis.miss_prop, L2AccessProperty::Normal);
    assert!(dis.is_disabled());
    assert!(dis.validate().is_ok());

    // CUDA spec forbids miss_prop == Persisting
    let invalid_miss = L2AccessPolicyWindow {
        base_ptr: 0x4000,
        num_bytes: 1024,
        hit_ratio: 0.5,
        hit_prop: L2AccessProperty::Persisting,
        miss_prop: L2AccessProperty::Persisting,
    };
    assert!(matches!(
        invalid_miss.validate(),
        Err(HalError::InvalidArgument { .. })
    ));
}

// ============================================================================
// 2. CpuDevice Unsupported Hardware Behavior
// ============================================================================

#[test]
fn cpu_device_reports_l2_pinning_unsupported() {
    let cpu = CpuDevice::with_threads(0, 1);
    let l2_caps = cpu.l2_cache_capabilities();
    assert!(!l2_caps.supports_l2_pinning);
    assert_eq!(l2_caps.max_persisting_l2_bytes, 0);
    assert_eq!(l2_caps.max_access_policy_window_bytes, 0);
    assert_eq!(
        l2_caps.l2_cache_bytes,
        cpu.capabilities().summary.l2_cache_bytes as usize
    );
    assert!(l2_caps.l2_cache_bytes > 0);

    let stream = cpu
        .create_stream(StreamPriority::Normal, StreamLeaseKind::Pooled, None)
        .expect("CpuDevice::create_stream");
    let win = L2AccessPolicyWindow::persisting(0x1000, 4096, 1.0).expect("valid window");

    assert!(matches!(
        cpu.set_persisting_l2_cache_size(4096),
        Err(HalError::UnsupportedCapability { device, .. }) if device == cpu.handle()
    ));
    assert!(matches!(
        cpu.reset_persisting_l2_cache(),
        Err(HalError::UnsupportedCapability { device, .. }) if device == cpu.handle()
    ));
    assert!(matches!(
        cpu.set_stream_l2_access_window(stream.as_ref(), &win),
        Err(HalError::UnsupportedCapability { device, .. }) if device == cpu.handle()
    ));
    assert!(matches!(
        cpu.clear_stream_l2_access_window(stream.as_ref()),
        Err(HalError::UnsupportedCapability { device, .. }) if device == cpu.handle()
    ));
    assert!(matches!(
        StreamL2PinGuard::pin(cpu.as_ref(), stream.as_ref(), win),
        Err(HalError::UnsupportedCapability { device, .. }) if device == cpu.handle()
    ));
}

// ============================================================================
// 3. In-Memory HardwareDevice + StreamL2PinGuard RAII Lifecycle Tests
// ============================================================================

struct MockStream {
    key: StreamKey,
}

impl ExecutionStream for MockStream {
    fn key(&self) -> StreamKey {
        self.key
    }
    fn device(&self) -> DeviceHandle {
        self.key.device
    }
    fn priority(&self) -> StreamPriority {
        StreamPriority::High
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Default)]
struct L2Recorder {
    persisting_sizes: Vec<usize>,
    reset_calls: usize,
    window_calls: Vec<(StreamKey, L2AccessPolicyWindow)>,
    fail_pin: bool,
    fail_clear: bool,
}

struct MockL2Device {
    handle: DeviceHandle,
    caps: DeviceCapabilitiesTable,
    l2_caps: L2CacheCapabilities,
    recorder: Mutex<L2Recorder>,
}

impl MockL2Device {
    fn new(max_persisting: usize, max_window: usize) -> Self {
        let handle = DeviceHandle::cuda(0);
        let summary = DeviceCapabilitiesSummary {
            owner: handle,
            compute_major: 8,
            compute_minor: 9,
            multiprocessor_count: 142,
            warp_size: 32,
            max_threads_per_block: 1024,
            max_shared_mem_per_block: 49152,
            total_memory_bytes: 48 * 1024 * 1024 * 1024,
            l2_cache_bytes: 96 * 1024 * 1024,
            memory_bus_width_bits: 384,
            clock_rate_khz: 2_505_000,
            memory_clock_khz: 10_000_000,
            supports_fp16: true,
            supports_bf16: true,
            supports_tf32: true,
            supports_fp8: true,
            supports_fp4: false,
            _pad: [0; 3],
        };
        let caps = DeviceCapabilitiesTable::from_summary(summary, "MockAda", "NVIDIA", "sm_89");
        let l2_caps = L2CacheCapabilities {
            l2_cache_bytes: 96 * 1024 * 1024,
            max_persisting_l2_bytes: max_persisting,
            max_access_policy_window_bytes: max_window,
            supports_l2_pinning: true,
        };
        Self {
            handle,
            caps,
            l2_caps,
            recorder: Mutex::new(L2Recorder::default()),
        }
    }

    fn mock_stream(&self, sid: u32) -> MockStream {
        MockStream {
            key: StreamKey::new(self.handle, StreamId::new(sid), StreamGenId::FIRST),
        }
    }
}

impl HardwareDevice for MockL2Device {
    fn handle(&self) -> DeviceHandle {
        self.handle
    }
    fn capabilities(&self) -> &DeviceCapabilitiesTable {
        &self.caps
    }
    fn allocate(
        &self,
        _bytes: usize,
        _align: usize,
        _hint: AllocHint,
    ) -> HalResult<Box<dyn DeviceBuffer>> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "mock_allocate",
        })
    }
    fn create_stream(
        &self,
        _prio: StreamPriority,
        _lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        Ok(Arc::new(self.mock_stream(1)))
    }
    fn record_event(
        &self,
        _stream: &dyn ExecutionStream,
        _flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "mock_event",
        })
    }
    fn query_event(&self, _token: &HalEventToken) -> HalResult<bool> {
        Ok(true)
    }
    fn wait_event(&self, _stream: &dyn ExecutionStream, _token: &HalEventToken) -> HalResult<()> {
        Ok(())
    }
    fn elapsed_ms(&self, _start: &HalEventToken, _end: &HalEventToken) -> HalResult<f32> {
        Ok(0.0)
    }
    fn compile_kernel(&self, _spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "mock_compile",
        })
    }
    fn launch(
        &self,
        _stream: &dyn ExecutionStream,
        _kernel: &dyn CompiledKernel,
        _args: &KernelArgs<'_>,
        _ctx: &ExecutionContext,
    ) -> HalResult<()> {
        Ok(())
    }
    fn copy_async(
        &self,
        _stream: &dyn ExecutionStream,
        _src: CopyEndpoint<'_>,
        _dst: CopyEndpoint<'_>,
        _bytes: usize,
    ) -> HalResult<()> {
        Ok(())
    }
    fn synchronize(&self, _stream: &dyn ExecutionStream) -> HalResult<()> {
        Ok(())
    }
    fn shutdown(&self) -> HalResult<()> {
        Ok(())
    }

    fn l2_cache_capabilities(&self) -> L2CacheCapabilities {
        self.l2_caps
    }

    fn set_persisting_l2_cache_size(&self, bytes: usize) -> HalResult<usize> {
        let clamped = bytes.min(self.l2_caps.max_persisting_l2_bytes);
        self.recorder
            .lock()
            .expect("recorder lock")
            .persisting_sizes
            .push(clamped);
        Ok(clamped)
    }

    fn reset_persisting_l2_cache(&self) -> HalResult<()> {
        self.recorder
            .lock()
            .expect("recorder lock")
            .reset_calls += 1;
        Ok(())
    }

    fn set_stream_l2_access_window(
        &self,
        stream: &dyn ExecutionStream,
        window: &L2AccessPolicyWindow,
    ) -> HalResult<()> {
        window.validate()?;
        if window.num_bytes > self.l2_caps.max_access_policy_window_bytes {
            return Err(HalError::InvalidArgument {
                op: "MockL2Device::set_stream_l2_access_window",
                reason: "window exceeds max_access_policy_window_bytes",
            });
        }
        let mut rec = self.recorder.lock().expect("recorder lock");
        if window.is_disabled() && rec.fail_clear {
            return Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "mock",
                raw_code: 1,
                message: Box::from("simulated clear failure"),
            });
        }
        if !window.is_disabled() && rec.fail_pin {
            return Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "mock",
                raw_code: 2,
                message: Box::from("simulated pin failure"),
            });
        }
        rec.window_calls.push((stream.key(), *window));
        Ok(())
    }
}

#[test]
fn stream_l2_pin_guard_pins_and_auto_clears_on_drop() {
    let dev = MockL2Device::new(48 * 1024 * 1024, 128 * 1024 * 1024);
    let stream = dev.mock_stream(7);
    let win = L2AccessPolicyWindow::persisting(0x7f00_1234_0000, 32 * 1024 * 1024, 0.85)
        .expect("valid window");

    // Verify persisting size clamping and reset plumbing on device trait
    assert_eq!(
        dev.set_persisting_l2_cache_size(64 * 1024 * 1024)
            .expect("clamped set"),
        48 * 1024 * 1024
    );
    dev.reset_persisting_l2_cache().expect("reset");

    {
        let guard = StreamL2PinGuard::pin(&dev, &stream, win).expect("pin guard");
        assert!(guard.is_active());
        assert_eq!(guard.window(), win);

        let rec = dev.recorder.lock().expect("recorder lock");
        assert_eq!(rec.window_calls.len(), 1);
        assert_eq!(rec.window_calls[0], (stream.key(), win));
    } // Drop must automatically call clear_stream_l2_access_window!

    let rec = dev.recorder.lock().expect("recorder lock");
    assert_eq!(rec.persisting_sizes, vec![48 * 1024 * 1024]);
    assert_eq!(rec.reset_calls, 1);
    assert_eq!(rec.window_calls.len(), 2);
    assert_eq!(rec.window_calls[0], (stream.key(), win));
    let (cleared_stream, cleared_win) = rec.window_calls[1];
    assert_eq!(cleared_stream, stream.key());
    assert_eq!(cleared_win, L2AccessPolicyWindow::disabled());
    assert_eq!(cleared_win.num_bytes, 0);
    assert_eq!(cleared_win.hit_prop, L2AccessProperty::Normal);
    assert_eq!(cleared_win.miss_prop, L2AccessProperty::Normal);
}

#[test]
fn stream_l2_pin_guard_explicit_release_clears_exactly_once() {
    let dev = MockL2Device::new(32 * 1024 * 1024, 64 * 1024 * 1024);
    let stream = dev.mock_stream(3);
    let win = L2AccessPolicyWindow::persisting(0xdead_beef_0000, 8 * 1024 * 1024, 1.0)
        .expect("valid window");

    let guard = StreamL2PinGuard::pin(&dev, &stream, win).expect("pin guard");
    guard.release().expect("explicit release");

    let rec = dev.recorder.lock().expect("recorder lock");
    assert_eq!(
        rec.window_calls.len(),
        2,
        "explicit release must disarm Drop so clear is never invoked twice"
    );
    assert_eq!(rec.window_calls[0], (stream.key(), win));
    assert_eq!(
        rec.window_calls[1],
        (stream.key(), L2AccessPolicyWindow::disabled())
    );
}

#[test]
fn stream_l2_pin_guard_error_paths_do_not_spuriously_clear() {
    let dev = MockL2Device::new(32 * 1024 * 1024, 64 * 1024 * 1024);
    let stream = dev.mock_stream(5);
    let win = L2AccessPolicyWindow::persisting(0x1000_0000, 4096, 0.5).expect("valid window");

    // 1) Failure during pin() must NOT invoke clear_stream_l2_access_window
    dev.recorder.lock().expect("recorder lock").fail_pin = true;
    let err = StreamL2PinGuard::pin(&dev, &stream, win).expect_err("pin must fail");
    assert!(matches!(err, HalError::DriverBackendError { raw_code: 2, .. }));
    assert!(dev.recorder.lock().expect("recorder lock").window_calls.is_empty());

    // 2) Failure during release() propagates error and still disarms Drop
    {
        let mut rec = dev.recorder.lock().expect("recorder lock");
        rec.fail_pin = false;
        rec.fail_clear = true;
    }
    let guard = StreamL2PinGuard::pin(&dev, &stream, win).expect("pin succeeds");
    let rel_err = guard.release().expect_err("release propagates clear error");
    assert!(matches!(
        rel_err,
        HalError::DriverBackendError { raw_code: 1, .. }
    ));
    // Only the initial pin succeeded; Drop did not retry clearing
    assert_eq!(
        dev.recorder.lock().expect("recorder lock").window_calls.len(),
        1
    );
}
