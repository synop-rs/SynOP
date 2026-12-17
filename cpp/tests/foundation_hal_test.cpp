#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "synop/synop.hpp"

int main() {
    // 1. Foundation #1: synop-dtype
    assert(synop::dtype::count() == 33);
    auto f32_info = synop::dtype::info("f32");
    assert(f32_info && f32_info.value().bit_width == 32 && f32_info.value().is_floating == 1);

    auto cast_kind = synop::dtype::classify_cast("f16", "f32");
    assert(cast_kind && !cast_kind.value().empty());

    auto lim = synop::dtype::float_spec_limits("f8_e4m3fn");
    assert(lim && lim.value().max_finite_f32 > 400.0f);

    assert(synop::dtype::quant_scheme_count() >= 26);
    auto qspec = synop::dtype::quant_block_spec("gguf_q4_0");
    assert(qspec && qspec.value().block_elements == 32);

    std::vector<float> blk(32, 0.5f);
    auto qres = synop::dtype::quantize_block_f32("gguf_q4_0", blk);
    assert(qres && !qres.value().data.empty());
    auto dq = synop::dtype::dequantize_block_f32("gguf_q4_0", qres.value().data, qres.value().scales, 32);
    assert(dq && dq.value().size() == 32 && std::fabs(dq.value()[0] - 0.5f) < 0.1f);

    auto cmul = synop::dtype::complex_mul_f64(1.0, 2.0, 3.0, 4.0);
    assert(cmul && std::fabs(cmul.value().re - (-5.0)) < 1e-12 && std::fabs(cmul.value().im - 10.0) < 1e-12);

    auto rng = synop::dtype::PhiloxRng::create(42, 0);
    assert(rng);
    auto forked = rng.value().fork(7);
    assert(forked);
    auto u = forked.value().next_unit_f32();
    assert(u && u.value() >= 0.0f && u.value() <= 1.0f);

    auto dcat = synop::dtype::codec_catalog();
    assert(dcat && dcat.value().complex128_bytes == 16 && dcat.value().gguf_q4_0_block_bytes > 0);

    // 2. Foundation #2: synop-opschema
    assert(synop::opschema::list_count() == SYNOP_CORE_OP_COUNT);
    auto first_op = synop::opschema::get_at(0);
    assert(first_op);
    auto by_code = synop::opschema::get_op(first_op.value().opcode);
    assert(by_code && by_code.value().opcode == first_op.value().opcode);
    auto details = synop::opschema::get_op_details(first_op.value().opcode);
    assert(details);
    auto ocat = synop::opschema::slot_catalog();
    assert(ocat && ocat.value().core_op_table_len >= 63);

    // 3. Layer 0: synop-hal
    auto sm90 = synop::hal::gpu_profile_from_sm(9, 0);
    auto sm100 = synop::hal::gpu_profile_from_sm(10, 0);
    auto sm120 = synop::hal::gpu_profile_from_sm(12, 0);
    assert(sm90 && sm100 && sm120);
    assert(sm90.value().supports_tma == 1);
    assert(sm100.value().supports_tcgen05_tmem == 1);
    assert(sm120.value().supports_tcgen05_tmem == 0);

    auto nvrtc = synop::hal::resolve_nvrtc_target(12, 0, 12, 8);
    assert(nvrtc && nvrtc.value().resolved_sm > 0);

    auto isa = synop::hal::probe_cpu_isa();
    assert(isa && !synop::hal::detected_isa_view(isa.value()).empty());
    assert(synop::hal::os_page_size() >= 4096);

    auto zip_bad = synop::hal::join_confined_path("/tmp", "../../etc/passwd");
    assert(!zip_bad);

    auto lg = synop::hal::validate_launch_grid(4, 1, 1, 128, 1, 1, 0);
    assert(lg && lg.value().total_threads == 512);

    // BLIS GEMM: 2x2 * 2x2
    const float ga[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float gb[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float gc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    assert(synop::hal::blis_gemm_f32(2, 2, 2, 1.0f, ga, gb, 0.0f, gc).has_value());
    assert(std::fabs(gc[0] - 19.0f) < 1e-4f && std::fabs(gc[3] - 50.0f) < 1e-4f);

    auto denorm = synop::hal::verify_denormal_guard();
    assert(denorm && denorm.value());

    // 8B RAII WorkStealingDeque & NumaSlabAllocator
    auto dq_h = synop::hal::WorkStealingDeque::create(16);
    assert(dq_h);
    assert(dq_h.value().push_local(100).has_value());
    assert(dq_h.value().push_local(200).has_value());
    auto popped = dq_h.value().pop_local();
    assert(popped && popped.value().has_value() && popped.value().value() == 200);
    auto stolen = dq_h.value().steal();
    assert(stolen && stolen.value().has_value() && stolen.value().value() == 100);

    auto slab = synop::hal::NumaSlabAllocator::create(0);
    assert(slab);
    auto probe = slab.value().probe_allocate(4096);
    assert(probe && probe.value().byte_len == 4096);

    auto pjrt = synop::hal::pjrt_buffer_types();
    assert(pjrt && pjrt.value().f32 > 0);
    auto hcat = synop::hal::abi_catalog();
    assert(hcat && hcat.value().pub_use_symbol_count >= 149);

    std::printf("[C++20 Stage 1 Foundation + HAL test] PASS (dtypes=%zu, ops=%zu, hal_syms=%u)\n",
                synop::dtype::count(), synop::opschema::list_count(), hcat.value().pub_use_symbol_count);
    return 0;
}
