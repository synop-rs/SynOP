#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_three_d.h"
#include "synop/tensor.hpp"

namespace synop::three_d {

// ============================================================================
// 1. CameraIntrinsics & HashGridConfig POD Helpers
// ============================================================================

[[nodiscard]] inline Expected<SynopCameraIntrinsics> camera_intrinsics_identity(
    uint32_t width,
    uint32_t height,
    float focal
) noexcept {
    SynopCameraIntrinsics cam{};
    const SynopStatus st = synop_3d_camera_intrinsics_identity(width, height, focal, &cam);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cam;
}

[[nodiscard]] inline Expected<SynopHashGridConfig> hash_grid_config_default() noexcept {
    SynopHashGridConfig cfg{};
    const SynopStatus st = synop_3d_hash_grid_config_default(&cfg);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cfg;
}

[[nodiscard]] inline SynopHashGridConfig make_hash_grid_config(
    uint32_t num_levels = 8,
    uint32_t table_size = 4096,
    uint32_t feat_dim = 2,
    uint32_t base_resolution = 8,
    float per_level_scale = 1.5f
) noexcept {
    SynopHashGridConfig cfg{};
    cfg.num_levels = num_levels;
    cfg.table_size = table_size;
    cfg.feat_dim = feat_dim;
    cfg.base_resolution = base_resolution;
    cfg.per_level_scale = per_level_scale;
    return cfg;
}

[[nodiscard]] inline Expected<uint32_t> hash_grid_config_out_dim(
    const SynopHashGridConfig& cfg
) noexcept {
    uint32_t d = 0;
    const SynopStatus st = synop_3d_hash_grid_config_out_dim(&cfg, &d);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return d;
}

[[nodiscard]] inline Expected<std::vector<uint32_t>> hash_grid_config_level_resolutions(
    const SynopHashGridConfig& cfg
) {
    std::vector<uint32_t> out(cfg.num_levels, 0);
    size_t written = 0;
    const SynopStatus st =
        synop_3d_hash_grid_config_level_resolutions(&cfg, out.data(), out.size(), &written);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

// ============================================================================
// 2. 3D Gaussian Splatting (ProjectedSplatSet, Rasterizers, Scene)
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopProjectedSplatSetHandle`.
class ProjectedSplatSet {
public:
    ProjectedSplatSet() noexcept : handle_(nullptr) {}
    explicit ProjectedSplatSet(SynopProjectedSplatSetHandle* raw) noexcept : handle_(raw) {}
    ProjectedSplatSet(ProjectedSplatSet&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ProjectedSplatSet& operator=(ProjectedSplatSet&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ProjectedSplatSet(const ProjectedSplatSet&) = delete;
    ProjectedSplatSet& operator=(const ProjectedSplatSet&) = delete;
    ~ProjectedSplatSet() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_3d_projected_splats_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopProjectedSplatSetHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopProjectedSplatSetHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] Expected<size_t> count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_3d_projected_splats_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<std::vector<uint32_t>> indices() const {
        auto c = count();
        if (!c) {
            return c.error();
        }
        std::vector<uint32_t> out(c.value(), 0);
        size_t written = 0;
        const SynopStatus st =
            synop_3d_projected_splats_copy_indices(handle_, out.data(), out.size(), &written);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> means2d() const {
        auto c = count();
        if (!c) {
            return c.error();
        }
        std::vector<float> out(c.value() * 2, 0.0f);
        size_t written = 0;
        const SynopStatus st =
            synop_3d_projected_splats_copy_means2d(handle_, out.data(), out.size(), &written);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> conics() const {
        auto c = count();
        if (!c) {
            return c.error();
        }
        std::vector<float> out(c.value() * 3, 0.0f);
        size_t written = 0;
        const SynopStatus st =
            synop_3d_projected_splats_copy_conics(handle_, out.data(), out.size(), &written);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> colors() const {
        auto c = count();
        if (!c) {
            return c.error();
        }
        std::vector<float> out(c.value() * 3, 0.0f);
        size_t written = 0;
        const SynopStatus st =
            synop_3d_projected_splats_copy_colors(handle_, out.data(), out.size(), &written);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> opacities() const {
        auto c = count();
        if (!c) {
            return c.error();
        }
        std::vector<float> out(c.value(), 0.0f);
        size_t written = 0;
        const SynopStatus st =
            synop_3d_projected_splats_copy_opacities(handle_, out.data(), out.size(), &written);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> depths() const {
        auto c = count();
        if (!c) {
            return c.error();
        }
        std::vector<float> out(c.value(), 0.0f);
        size_t written = 0;
        const SynopStatus st =
            synop_3d_projected_splats_copy_depths(handle_, out.data(), out.size(), &written);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

private:
    SynopProjectedSplatSetHandle* handle_;
};
static_assert(
    sizeof(ProjectedSplatSet) == sizeof(void*),
    "ProjectedSplatSet must be 8-byte RAII handle"
);

[[nodiscard]] inline Expected<ProjectedSplatSet> gaussian_3d_project_splats(
    std::span<const float> means3d,
    std::span<const float> log_scales,
    std::span<const float> quats_wxyz,
    std::span<const float> sh_dc,
    std::span<const float> opacity_logits,
    const SynopCameraIntrinsics& cam
) noexcept {
    const size_t n = opacity_logits.size();
    if (means3d.size() != n * 3 || log_scales.size() != n * 3 || quats_wxyz.size() != n * 4 ||
        sh_dc.size() != n * 3) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "gaussian_3d_project_splats length mismatch");
    }
    SynopProjectedSplatSetHandle* raw = nullptr;
    const SynopStatus st = synop_3d_gaussian_project_splats(
        means3d.data(),
        log_scales.data(),
        quats_wxyz.data(),
        sh_dc.data(),
        opacity_logits.data(),
        n,
        &cam,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return ProjectedSplatSet(raw);
}

struct GaussianSplatRasterFwdResult {
    Tensor image;
    Tensor transmittance;
};

struct GaussianSplatRasterBwdTensorResult {
    Tensor d_means2d;
    Tensor d_conics;
    Tensor d_colors;
    Tensor d_opacities;
};

struct GaussianSplatRasterBwdFlatResult {
    std::vector<float> d_means2d;
    std::vector<float> d_conics;
    std::vector<float> d_colors;
    std::vector<float> d_opacities;
};

struct GaussianSplatRenderResult {
    Tensor image;
    Tensor transmittance;
    ProjectedSplatSet projected;
};

struct DensifyPruneCounts {
    size_t added{0};
    size_t pruned{0};
};

[[nodiscard]] inline Expected<GaussianSplatRasterFwdResult> gaussian_splat_rasterize_fwd(
    const Tensor& means2d,
    const Tensor& conics,
    const Tensor& colors,
    const Tensor& opacities,
    uint32_t height,
    uint32_t width,
    std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
) noexcept {
    SynopTensorHandle* img = nullptr;
    SynopTensorHandle* tr = nullptr;
    const SynopStatus st = synop_3d_gaussian_splat_rasterize_fwd(
        means2d.raw_handle(),
        conics.raw_handle(),
        colors.raw_handle(),
        opacities.raw_handle(),
        height,
        width,
        bg_rgb.data(),
        &img,
        &tr
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return GaussianSplatRasterFwdResult{Tensor(img), Tensor(tr)};
}

[[nodiscard]] inline Expected<GaussianSplatRasterBwdTensorResult> gaussian_splat_rasterize_bwd(
    const Tensor& d_img,
    const Tensor& means2d,
    const Tensor& conics,
    const Tensor& colors,
    const Tensor& opacities,
    uint32_t height,
    uint32_t width,
    std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
) noexcept {
    SynopTensorHandle* dm = nullptr;
    SynopTensorHandle* dc = nullptr;
    SynopTensorHandle* dcol = nullptr;
    SynopTensorHandle* dop = nullptr;
    const SynopStatus st = synop_3d_gaussian_splat_rasterize_bwd_tensor(
        d_img.raw_handle(),
        means2d.raw_handle(),
        conics.raw_handle(),
        colors.raw_handle(),
        opacities.raw_handle(),
        height,
        width,
        bg_rgb.data(),
        &dm,
        &dc,
        &dcol,
        &dop
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return GaussianSplatRasterBwdTensorResult{Tensor(dm), Tensor(dc), Tensor(dcol), Tensor(dop)};
}

[[nodiscard]] inline Expected<GaussianSplatRasterBwdFlatResult> gaussian_splat_rasterize_bwd_flat(
    std::span<const float> d_img,
    std::span<const float> means2d,
    std::span<const float> conics,
    std::span<const float> colors,
    std::span<const float> opacities,
    uint32_t height,
    uint32_t width,
    std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
) {
    const size_t n = opacities.size();
    const size_t pixels3 = static_cast<size_t>(height) * static_cast<size_t>(width) * 3;
    if (d_img.size() != pixels3 || means2d.size() != n * 2 || conics.size() != n * 3 ||
        colors.size() != n * 3) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG, "gaussian_splat_rasterize_bwd_flat length mismatch"
        );
    }
    GaussianSplatRasterBwdFlatResult out{
        std::vector<float>(n * 2, 0.0f),
        std::vector<float>(n * 3, 0.0f),
        std::vector<float>(n * 3, 0.0f),
        std::vector<float>(n, 0.0f),
    };
    const SynopStatus st = synop_3d_gaussian_splat_rasterize_bwd_flat(
        d_img.data(),
        means2d.data(),
        conics.data(),
        colors.data(),
        opacities.data(),
        n,
        height,
        width,
        bg_rgb.data(),
        out.d_means2d.data(),
        out.d_conics.data(),
        out.d_colors.data(),
        out.d_opacities.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

/// 8-byte move-only RAII wrapper around `SynopGaussianSplat3dSceneHandle`.
class GaussianSplat3dScene {
public:
    GaussianSplat3dScene() noexcept : handle_(nullptr) {}
    explicit GaussianSplat3dScene(SynopGaussianSplat3dSceneHandle* raw) noexcept : handle_(raw) {}
    GaussianSplat3dScene(GaussianSplat3dScene&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GaussianSplat3dScene& operator=(GaussianSplat3dScene&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    GaussianSplat3dScene(const GaussianSplat3dScene&) = delete;
    GaussianSplat3dScene& operator=(const GaussianSplat3dScene&) = delete;
    ~GaussianSplat3dScene() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_3d_gs3d_scene_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGaussianSplat3dSceneHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGaussianSplat3dSceneHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<GaussianSplat3dScene> create(
        uint32_t num_gaussians,
        uint64_t seed = 42
    ) noexcept {
        SynopGaussianSplat3dSceneHandle* raw = nullptr;
        const SynopStatus st = synop_3d_gs3d_scene_new(num_gaussians, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GaussianSplat3dScene(raw);
    }

    [[nodiscard]] Expected<size_t> num_gaussians() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_3d_gs3d_scene_num_gaussians(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<GaussianSplatRenderResult> render_camera(
        const SynopCameraIntrinsics& cam,
        std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
    ) const noexcept {
        SynopTensorHandle* img = nullptr;
        SynopTensorHandle* tr = nullptr;
        SynopProjectedSplatSetHandle* proj = nullptr;
        const SynopStatus st = synop_3d_gs3d_scene_render_camera(
            handle_, &cam, bg_rgb.data(), &img, &tr, &proj
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GaussianSplatRenderResult{Tensor(img), Tensor(tr), ProjectedSplatSet(proj)};
    }

    [[nodiscard]] Expected<DensifyPruneCounts> densify_and_prune(
        std::span<const float> grad_norms,
        float grad_threshold = 0.05f,
        float min_opacity = 0.01f
    ) noexcept {
        DensifyPruneCounts counts{};
        const SynopStatus st = synop_3d_gs3d_scene_densify_and_prune(
            handle_,
            grad_norms.data(),
            grad_norms.size(),
            grad_threshold,
            min_opacity,
            &counts.added,
            &counts.pruned
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return counts;
    }

private:
    SynopGaussianSplat3dSceneHandle* handle_;
};
static_assert(
    sizeof(GaussianSplat3dScene) == sizeof(void*),
    "GaussianSplat3dScene must be 8-byte RAII handle"
);

// ============================================================================
// 3. Instant-NGP HashGrid & NeRF Volume Rendering
// ============================================================================

[[nodiscard]] inline Expected<Tensor> hash_grid_encode_fwd(
    const Tensor& coords,
    const Tensor& table,
    const SynopHashGridConfig& cfg
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_3d_hash_grid_encode_fwd(coords.raw_handle(), table.raw_handle(), &cfg, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> hash_grid_encode_bwd(
    const Tensor& coords,
    const Tensor& d_out,
    const SynopHashGridConfig& cfg
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_3d_hash_grid_encode_bwd(coords.raw_handle(), d_out.raw_handle(), &cfg, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

struct NerfVolumeRenderFwdTensorResult {
    Tensor rgb;
    Tensor depth;
    Tensor acc;
    Tensor weights;
};

struct NerfVolumeRenderFwdFlatResult {
    std::vector<float> rgb;
    std::vector<float> depth;
    std::vector<float> acc;
    std::vector<float> weights;
};

struct NerfVolumeRenderBwdFlatResult {
    std::vector<float> d_sigmas;
    std::vector<float> d_rgbs;
};

struct NerfVolumeRenderBwdTensorResult {
    Tensor d_sigmas;
    Tensor d_rgbs;
};

struct NerfQueryPointsResult {
    std::vector<float> sigmas;
    std::vector<float> rgbs;
};

struct NerfRenderRaysResult {
    Tensor rgb;
    Tensor depth;
    Tensor acc;
};

[[nodiscard]] inline Expected<NerfVolumeRenderFwdTensorResult> nerf_volume_render_fwd(
    const Tensor& sigmas,
    const Tensor& rgbs,
    const Tensor& deltas,
    const Tensor& z_vals,
    uint32_t n_rays,
    uint32_t n_samples,
    std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
) noexcept {
    SynopTensorHandle* rgb = nullptr;
    SynopTensorHandle* depth = nullptr;
    SynopTensorHandle* acc = nullptr;
    SynopTensorHandle* weights = nullptr;
    const SynopStatus st = synop_3d_nerf_volume_render_fwd_tensor(
        sigmas.raw_handle(),
        rgbs.raw_handle(),
        deltas.raw_handle(),
        z_vals.raw_handle(),
        n_rays,
        n_samples,
        bg_rgb.data(),
        &rgb,
        &depth,
        &acc,
        &weights
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return NerfVolumeRenderFwdTensorResult{Tensor(rgb), Tensor(depth), Tensor(acc), Tensor(weights)};
}

[[nodiscard]] inline Expected<NerfVolumeRenderFwdFlatResult> nerf_volume_render_fwd_flat(
    std::span<const float> sigmas,
    std::span<const float> rgbs,
    std::span<const float> deltas,
    std::span<const float> z_vals,
    uint32_t n_rays,
    uint32_t n_samples,
    std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
) {
    const size_t nr = static_cast<size_t>(n_rays);
    const size_t total = nr * static_cast<size_t>(n_samples);
    if (sigmas.size() != total || rgbs.size() != total * 3 || deltas.size() != total ||
        z_vals.size() != total) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "nerf_volume_render_fwd_flat length mismatch");
    }
    NerfVolumeRenderFwdFlatResult out{
        std::vector<float>(nr * 3, 0.0f),
        std::vector<float>(nr, 0.0f),
        std::vector<float>(nr, 0.0f),
        std::vector<float>(total, 0.0f),
    };
    const SynopStatus st = synop_3d_nerf_volume_render_fwd_flat(
        sigmas.data(),
        rgbs.data(),
        deltas.data(),
        z_vals.data(),
        n_rays,
        n_samples,
        bg_rgb.data(),
        out.rgb.data(),
        out.depth.data(),
        out.acc.data(),
        out.weights.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<NerfVolumeRenderBwdFlatResult> nerf_volume_render_bwd_flat(
    std::span<const float> d_rgb,
    std::span<const float> sigmas,
    std::span<const float> rgbs,
    std::span<const float> deltas,
    uint32_t n_rays,
    uint32_t n_samples,
    std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
) {
    const size_t nr = static_cast<size_t>(n_rays);
    const size_t total = nr * static_cast<size_t>(n_samples);
    if (d_rgb.size() != nr * 3 || sigmas.size() != total || rgbs.size() != total * 3 ||
        deltas.size() != total) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "nerf_volume_render_bwd_flat length mismatch");
    }
    NerfVolumeRenderBwdFlatResult out{
        std::vector<float>(total, 0.0f),
        std::vector<float>(total * 3, 0.0f),
    };
    const SynopStatus st = synop_3d_nerf_volume_render_bwd_flat(
        d_rgb.data(),
        sigmas.data(),
        rgbs.data(),
        deltas.data(),
        n_rays,
        n_samples,
        bg_rgb.data(),
        out.d_sigmas.data(),
        out.d_rgbs.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<NerfVolumeRenderBwdTensorResult> nerf_volume_render_bwd(
    const Tensor& d_rgb,
    const Tensor& sigmas,
    const Tensor& rgbs,
    const Tensor& deltas,
    uint32_t n_rays,
    uint32_t n_samples,
    std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
) noexcept {
    SynopTensorHandle* ds = nullptr;
    SynopTensorHandle* dr = nullptr;
    const SynopStatus st = synop_3d_nerf_volume_render_bwd_tensor(
        d_rgb.raw_handle(),
        sigmas.raw_handle(),
        rgbs.raw_handle(),
        deltas.raw_handle(),
        n_rays,
        n_samples,
        bg_rgb.data(),
        &ds,
        &dr
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return NerfVolumeRenderBwdTensorResult{Tensor(ds), Tensor(dr)};
}

/// 8-byte move-only RAII wrapper around `SynopInstantNgpNerfModelHandle`.
class InstantNgpNerfModel {
public:
    InstantNgpNerfModel() noexcept : handle_(nullptr) {}
    explicit InstantNgpNerfModel(SynopInstantNgpNerfModelHandle* raw) noexcept : handle_(raw) {}
    InstantNgpNerfModel(InstantNgpNerfModel&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    InstantNgpNerfModel& operator=(InstantNgpNerfModel&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    InstantNgpNerfModel(const InstantNgpNerfModel&) = delete;
    InstantNgpNerfModel& operator=(const InstantNgpNerfModel&) = delete;
    ~InstantNgpNerfModel() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_3d_nerf_model_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopInstantNgpNerfModelHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopInstantNgpNerfModelHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<InstantNgpNerfModel> create(
        const SynopHashGridConfig& cfg = make_hash_grid_config(),
        uint32_t hidden_dim = 32,
        uint64_t seed = 42
    ) noexcept {
        SynopInstantNgpNerfModelHandle* raw = nullptr;
        const SynopStatus st = synop_3d_nerf_model_new(&cfg, hidden_dim, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return InstantNgpNerfModel(raw);
    }

    [[nodiscard]] Expected<NerfQueryPointsResult> query_points(const Tensor& coords) const {
        auto shape = coords.shape();
        if (!shape) {
            return shape.error();
        }
        const size_t n_pts =
            (!shape.value().empty() && shape.value()[0] > 0) ? static_cast<size_t>(shape.value()[0]) : 0;
        NerfQueryPointsResult out{
            std::vector<float>(n_pts, 0.0f),
            std::vector<float>(n_pts * 3, 0.0f),
        };
        size_t written = 0;
        const SynopStatus st = synop_3d_nerf_model_query_points(
            handle_,
            coords.raw_handle(),
            out.sigmas.data(),
            out.sigmas.size(),
            out.rgbs.data(),
            out.rgbs.size(),
            &written
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.sigmas.resize(written);
        out.rgbs.resize(written * 3);
        return out;
    }

    [[nodiscard]] Expected<NerfRenderRaysResult> render_rays(
        const Tensor& coords,
        std::span<const float> deltas,
        std::span<const float> z_vals,
        uint32_t n_rays,
        uint32_t n_samples,
        std::array<float, 3> bg_rgb = {0.0f, 0.0f, 0.0f}
    ) const noexcept {
        const size_t total = static_cast<size_t>(n_rays) * static_cast<size_t>(n_samples);
        if (deltas.size() != total || z_vals.size() != total) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "render_rays deltas/z_vals length mismatch");
        }
        SynopTensorHandle* rgb = nullptr;
        SynopTensorHandle* depth = nullptr;
        SynopTensorHandle* acc = nullptr;
        const SynopStatus st = synop_3d_nerf_model_render_rays(
            handle_,
            coords.raw_handle(),
            deltas.data(),
            z_vals.data(),
            n_rays,
            n_samples,
            bg_rgb.data(),
            &rgb,
            &depth,
            &acc
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return NerfRenderRaysResult{Tensor(rgb), Tensor(depth), Tensor(acc)};
    }

private:
    SynopInstantNgpNerfModelHandle* handle_;
};
static_assert(
    sizeof(InstantNgpNerfModel) == sizeof(void*),
    "InstantNgpNerfModel must be 8-byte RAII handle"
);

// ============================================================================
// 4. PointNet++ 3D Point-Cloud Set Abstraction
// ============================================================================

struct PointNet2Result {
    Tensor centroid_coords;
    Tensor pooled_features;
    std::vector<uint32_t> centroid_indices;
};

/// 8-byte move-only RAII wrapper around `SynopPointNet2SetAbstractionHandle`.
class PointNet2SetAbstraction {
public:
    PointNet2SetAbstraction() noexcept : handle_(nullptr) {}
    explicit PointNet2SetAbstraction(SynopPointNet2SetAbstractionHandle* raw) noexcept
        : handle_(raw) {}
    PointNet2SetAbstraction(PointNet2SetAbstraction&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PointNet2SetAbstraction& operator=(PointNet2SetAbstraction&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    PointNet2SetAbstraction(const PointNet2SetAbstraction&) = delete;
    PointNet2SetAbstraction& operator=(const PointNet2SetAbstraction&) = delete;
    ~PointNet2SetAbstraction() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_3d_pointnet2_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopPointNet2SetAbstractionHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopPointNet2SetAbstractionHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PointNet2SetAbstraction> create(
        uint32_t num_centroids,
        float radius,
        uint32_t max_samples,
        uint32_t coord_dim,
        uint32_t in_feat_dim,
        uint32_t hidden_dim,
        uint32_t out_dim,
        uint64_t seed = 42
    ) noexcept {
        SynopPointNet2SetAbstractionHandle* raw = nullptr;
        const SynopStatus st = synop_3d_pointnet2_new(
            num_centroids,
            radius,
            max_samples,
            coord_dim,
            in_feat_dim,
            hidden_dim,
            out_dim,
            seed,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PointNet2SetAbstraction(raw);
    }

    [[nodiscard]] Expected<size_t> num_centroids() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_3d_pointnet2_num_centroids(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<PointNet2Result> forward(
        const Tensor& coords,
        const Tensor* features_opt = nullptr
    ) const {
        auto nc = num_centroids();
        if (!nc) {
            return nc.error();
        }
        std::vector<uint32_t> indices(nc.value(), 0);
        SynopTensorHandle* cc = nullptr;
        SynopTensorHandle* pf = nullptr;
        size_t written = 0;
        const SynopStatus st = synop_3d_pointnet2_forward(
            handle_,
            coords.raw_handle(),
            features_opt != nullptr ? features_opt->raw_handle() : nullptr,
            &cc,
            &pf,
            indices.data(),
            indices.size(),
            &written
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        indices.resize(written);
        return PointNet2Result{Tensor(cc), Tensor(pf), std::move(indices)};
    }

private:
    SynopPointNet2SetAbstractionHandle* handle_;
};
static_assert(
    sizeof(PointNet2SetAbstraction) == sizeof(void*),
    "PointNet2SetAbstraction must be 8-byte RAII handle"
);

// ============================================================================
// 5. Full 13-Symbol 3D Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopThreeDCatalog> catalog() noexcept {
    SynopThreeDCatalog cat{};
    const SynopStatus st = synop_3d_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace synop::three_d
