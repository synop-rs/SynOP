"""Layer 0 (`synop.hal`) Python tests: GPU arch profiles, NVRTC clamping, CPU ISA, PAL, and device probing."""

from __future__ import annotations

import os

import pytest

from synop import dtype, hal


def test_gpu_arch_profiles_separate_hopper_sm100_and_sm120() -> None:
    ada = hal.GpuArchProfile.from_cuda_sm(8, 9)
    assert ada.sm_arch == 89
    assert ada.preferred_fa == "fa2_warp_mma"
    assert ada.supports_fp8_tensorcore
    assert not ada.supports_wgmma

    hopper = hal.GpuArchProfile.from_cuda_sm(9, 0)
    assert hopper.sm_arch == 90
    assert hopper.preferred_fa == "fa3_hopper_wgmma_tma"
    assert hopper.supports_wgmma
    assert not hopper.supports_tcgen05_tmem
    assert hopper.supports_flash_attention_version("fa3")

    b200 = hal.GpuArchProfile.from_cuda_sm(10, 0)
    assert b200.sm_arch == 100
    assert b200.preferred_fa == "fa4_blackwell_tcgen05_tmem"
    assert b200.supports_tcgen05_tmem and b200.tmem_bytes_per_sm > 0
    assert not b200.supports_wgmma
    assert b200.supports_flash_attention_version("fa4")

    # SM120 Blackwell Workstation MUST NOT claim TMEM or Hopper wgmma
    rtx5090 = hal.GpuArchProfile.from_cuda_sm(12, 0)
    assert rtx5090.sm_arch == 120
    assert rtx5090.preferred_fa == "fa2_sm120_block_scaled"
    assert rtx5090.supports_sm120_block_scaled_mma
    assert rtx5090.supports_nvfp4_hw and rtx5090.supports_mxfp_hw
    assert not rtx5090.supports_tcgen05_tmem
    assert not rtx5090.supports_wgmma
    assert rtx5090.tmem_bytes_per_sm == 0


def test_nvrtc_target_resolver_clamps_older_toolkits() -> None:
    res_128 = hal.resolve_nvrtc_target(120, 12, 8)
    assert res_128.resolved_sm == 120
    assert res_128.arch_flag == "--gpu-architecture=compute_120a"
    assert not res_128.clamped_by_toolkit

    res_124 = hal.resolve_nvrtc_target(120, 12, 4)
    assert res_124.resolved_sm == 90
    assert res_124.clamped_by_toolkit


def test_cpu_isa_and_os_pal_primitives() -> None:
    isa = hal.probe_cpu_isa()
    assert isa.active_isa in {
        "scalar",
        "neon",
        "sve_vla",
        "rvv_vla",
        "avx2_fma",
        "avx512f",
        "avx512_bf16_vnni",
    }
    assert isa.runtime_vlen_bytes >= 4

    page = hal.os_page_size()
    assert page >= 4096 and (page & (page - 1)) == 0

    b = hal.csprng_bytes(32)
    assert len(b) == 32
    assert hal.csprng_u64() != hal.csprng_u64()

    stamp = hal.ForkEpochStamp.current()
    assert stamp.pid == os.getpid()
    stamp.verify_current()

    # ZIP-slip firewall
    safe = hal.join_confined_path("/tmp/model", "shards/weights-0001.safetensors")
    assert safe == "/tmp/model/shards/weights-0001.safetensors"
    with pytest.raises(ValueError):
        hal.join_confined_path("/tmp/model", "../etc/passwd")
    with pytest.raises(ValueError):
        hal.join_confined_path("/tmp/model", "CON/weights.bin")


def test_device_enumeration_and_launch_grid() -> None:
    cpu = hal.cpu_device_info(0)
    assert cpu.kind == "cpu"
    assert len(cpu.name) > 0
    assert cpu.compute_unit_count >= 1
    assert cpu.cache_line_bytes >= 64
    assert cpu.supports_native_dtype(dtype.f32)
    assert cpu.arch_profile.preferred_fa == "sdpa_fallback"

    devs = hal.enumerate_devices()
    assert any(d.kind == "cpu" for d in devs)

    g1 = hal.LaunchGrid(16, 256)
    assert g1.total_threads() == 4096
    assert not g1.has_cluster

    g3 = hal.LaunchGrid.new_3d((4, 2, 1), (32, 4, 1), shared_mem_bytes=16384).with_cluster((2, 1, 1))
    assert g3.total_threads() == 1024
    assert g3.has_cluster
    assert g3.shared_mem_bytes == 16384
