#include <cassert>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

#include "synop/synop.hpp"

int main() {
    // 1. Layer 1: synop-compute
    auto gen = synop::compute::Generator::create(42);
    assert(gen);
    const int64_t dims2x2[2] = {2, 2};
    auto r = gen.value().randn_f32(dims2x2);
    assert(r && r.value().assert_finite().has_value());

    const float a_d[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b_d[2] = {10.0f, 20.0f};
    const int64_t dims1x2[2] = {1, 2};
    auto a = synop::Tensor::from_f32_finite(a_d, dims2x2);
    auto b = synop::Tensor::from_f32_finite(b_d, dims1x2);
    assert(a && b);
    auto bcast = synop::compute::binary_broadcast(a.value(), b.value(), synop::compute::BinaryOp::Add);
    assert(bcast);
    auto bv = bcast.value().to_vec_f32();
    assert(bv && std::fabs(bv.value()[0] - 11.0f) < 1e-5f && std::fabs(bv.value()[3] - 24.0f) < 1e-5f);

    const float tgt_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto tgt = synop::Tensor::from_f32_finite(tgt_d, dims2x2);
    assert(tgt);
    auto mse = synop::compute::mse_loss_fwd_bwd(a.value(), tgt.value());
    assert(mse && std::isfinite(mse.value().loss) && mse.value().loss > 0.0f);

    auto ccat = synop::compute::kernel_catalog();
    assert(ccat && ccat.value().pub_use_symbol_count >= 331);

    // 1b. Newly promoted live compute ops (BF16 cast, gather, Lion fused step, randn, softmax_bwd)
    auto bf16_t = synop::compute::cast_f32_to_bf16(a.value());
    assert(bf16_t);
    auto back_f32 = synop::compute::cast_bf16_to_f32(bf16_t.value());
    assert(back_f32 && back_f32.value().to_vec_f32().value().size() == 4);

    const int64_t idx_dims[2] = {2, 1};
    const uint32_t idx_vals[2] = {1u, 0u};
    auto idx_t = synop::compute::tensor_from_u32(idx_vals, idx_dims);
    assert(idx_t);
    auto gath = synop::compute::gather_dim(a.value(), 1, idx_t.value());
    assert(gath && gath.value().numel().value() == 2);

    auto p_lion = a.value().clone();
    auto g_lion = synop::Tensor::ones(dims2x2);
    auto m_lion = synop::Tensor::zeros(dims2x2);
    assert(p_lion && g_lion && m_lion);
    assert(synop::compute::lion_fused_step(p_lion.value(), g_lion.value(), m_lion.value(), 0.01f).has_value());

    auto rnd = synop::compute::randn_tensor(dims2x2, nullptr, 123);
    assert(rnd && rnd.value().assert_finite().has_value());

    auto sm_y = a.value().softmax();
    assert(sm_y);
    auto sm_dx = synop::compute::softmax_bwd(g_lion.value(), sm_y.value());
    assert(sm_dx && sm_dx.value().assert_finite().has_value());

    // 2. Layer 1.5: synop-dist
    const uint32_t mshape[1] = {2};
    const std::string_view mnames[1] = {"tp"};
    auto mesh = synop::dist::DeviceMesh::create(mshape, mnames);
    assert(mesh && mesh.value().world_size().value() == 2);
    auto p_shard = synop::dist::Placement::shard(0);
    assert(p_shard);
    const float f8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const int64_t dims4x2[2] = {4, 2};
    auto full = synop::Tensor::from_f32_finite(f8, dims4x2);
    assert(full);
    const synop::dist::Placement* pl_ptrs[1] = {&p_shard.value()};
    auto dt = synop::dist::DTensor::distribute(mesh.value(), full.value(), pl_ptrs);
    assert(dt && dt.value().shard_count().value() == 2);

    auto dcat = synop::dist::runtime_catalog();
    assert(dcat && dcat.value().pub_use_symbol_count == 53);

    // 3. Layer 1/2: synop-graph
    auto tracer = synop::graph::GraphTracer::create();
    assert(tracer);
    const int64_t dims2x4[2] = {2, 4};
    auto gx = tracer.value().input(dims2x4);
    assert(gx);
    auto gy = tracer.value().add(gx.value(), gx.value());
    assert(gy);
    auto gz = tracer.value().relu(gy.value());
    assert(gz);
    const uint32_t outs[1] = {gz.value()};
    auto ir = tracer.value().finish(outs);
    assert(ir && ir.value().num_nodes().value() >= 2);
    auto opt = ir.value().optimize();
    assert(opt);
    auto jit = synop::graph::TieredJitEngine::create(ir.value());
    assert(jit);
    const float j_in[8] = {1, -2, 3, -4, 0.5f, 0.5f, -1, 2};
    const std::span<const float> j_inputs[1] = {j_in};
    auto j_out = jit.value().run_f32(j_inputs, 8);
    assert(j_out && j_out.value().size() == 8 && std::fabs(j_out.value()[0] - 2.0f) < 1e-5f);
    assert(std::fabs(j_out.value()[1]) < 1e-5f);

    auto gcat = synop::graph::compiler_catalog();
    assert(gcat && gcat.value().pub_use_symbol_count == 59);

    // 4. Layer 2: synop-tensor (linalg / sparse / spatial)
    const float spd_d[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    auto spd = synop::Tensor::from_f32_finite(spd_d, dims2x2);
    assert(spd);
    auto chol = synop::linalg::cholesky(spd.value());
    assert(chol);
    auto det = synop::linalg::det(spd.value());
    assert(det && std::fabs(det.value() - 11.0f) < 1e-3f);

    auto csr = synop::sparse::CsrMatrix::from_dense(spd.value());
    assert(csr && csr.value().nnz().value() == 4);
    auto spmm = csr.value().spmm(a.value());
    assert(spmm && spmm.value().assert_finite().has_value());

    auto tcat = synop::linalg::backend_catalog();
    assert(tcat && tcat.value().pub_use_symbol_count == 45);

    // 5. Layer 2: synop-io (Safetensors + GGUF + DataLoader samplers)
    const std::string_view st_names[1] = {"w"};
    const synop::Tensor* st_ptrs[1] = {&spd.value()};
    auto st_bytes = synop::io::serialize_safetensors(st_names, st_ptrs);
    assert(st_bytes && !st_bytes.value().empty());
    auto bundle = synop::io::deserialize_safetensors(st_bytes.value());
    assert(bundle && bundle.value().len().value() == 1);
    auto loaded_w = bundle.value().get_tensor("w");
    assert(loaded_w && loaded_w.value().numel().value() == 4);

    auto gw = synop::io::GgufWriter::create();
    assert(gw);
    assert(gw.value().add_meta_str("general.architecture", "llama").has_value());
    assert(gw.value().add_dense_tensor("blk.0.w", spd.value()).has_value());
    auto gbytes = gw.value().finish_bytes();
    assert(gbytes && !gbytes.value().empty());
    auto gfile = synop::io::GgufFile::parse(gbytes.value());
    assert(gfile && gfile.value().version().value() == 3 && gfile.value().tensor_count().value() == 1);

    auto icat = synop::io::format_catalog();
    assert(icat && icat.value().pub_use_symbol_count == 29);

    std::printf(
        "[C++20 Stage 2 Layer 1 & 2 test] PASS (compute=%u, dist=%u, graph=%u, tensor=%u, io=%u)\n",
        ccat.value().pub_use_symbol_count,
        dcat.value().pub_use_symbol_count,
        gcat.value().pub_use_symbol_count,
        tcat.value().pub_use_symbol_count,
        icat.value().pub_use_symbol_count
    );
    return 0;
}
