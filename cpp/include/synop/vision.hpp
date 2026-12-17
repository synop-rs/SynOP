#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_vision.h"
#include "synop/tensor.hpp"

namespace synop::vision {

enum class GridPaddingMode : uint32_t {
    Zeros = SYNOP_VISION_GRID_PAD_ZEROS,
    Border = SYNOP_VISION_GRID_PAD_BORDER,
    Reflection = SYNOP_VISION_GRID_PAD_REFLECTION,
};

enum class PadMode : uint32_t {
    Constant = SYNOP_VISION_PAD_CONSTANT,
    Reflect = SYNOP_VISION_PAD_REFLECT,
    Edge = SYNOP_VISION_PAD_EDGE,
};

struct MixupCutmixResult {
    Tensor images;
    Tensor labels;
    float lam{1.0f};
};

// ============================================================================
// 1. Spatial, Detection & Window Ops
// ============================================================================

[[nodiscard]] inline Expected<Tensor> roi_align_2d(
    const Tensor& feat,
    const Tensor& rois,
    uint32_t pooled_h,
    uint32_t pooled_w,
    float spatial_scale = 1.0f,
    int32_t sampling_ratio = -1,
    bool aligned = true
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_roi_align_2d(
        feat.raw_handle(),
        rois.raw_handle(),
        pooled_h,
        pooled_w,
        spatial_scale,
        sampling_ratio,
        aligned,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> grid_sample_2d(
    const Tensor& input,
    const Tensor& grid,
    bool nearest = false,
    GridPaddingMode padding_mode = GridPaddingMode::Zeros,
    bool align_corners = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_grid_sample_2d(
        input.raw_handle(),
        grid.raw_handle(),
        nearest,
        static_cast<uint32_t>(padding_mode),
        align_corners,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<float>> box_iou_matrix(
    std::span<const SynopVisionBox4> boxes1,
    std::span<const SynopVisionBox4> boxes2
) {
    const size_t total = boxes1.size() * boxes2.size();
    std::vector<float> out(total, 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_vision_box_iou_matrix(
        boxes1.data(),
        boxes1.size(),
        boxes2.data(),
        boxes2.size(),
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<Tensor> box_iou_matrix_tensor(
    const Tensor& boxes1,
    const Tensor& boxes2
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_vision_box_iou_matrix_tensor(boxes1.raw_handle(), boxes2.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<uint32_t>> nms_2d(
    std::span<const SynopVisionBox4> boxes,
    std::span<const float> scores,
    float iou_threshold
) {
    if (boxes.size() != scores.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "boxes and scores length mismatch");
    }
    std::vector<uint32_t> keep(boxes.size(), 0);
    size_t kept_len = 0;
    const SynopStatus st = synop_vision_nms_2d(
        boxes.data(),
        scores.data(),
        boxes.size(),
        iou_threshold,
        keep.data(),
        keep.size(),
        &kept_len
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    keep.resize(kept_len);
    return keep;
}

[[nodiscard]] inline Expected<float> giou_loss_boxes(
    std::span<const SynopVisionBox4> pred,
    std::span<const SynopVisionBox4> target
) noexcept {
    if (pred.size() != target.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "pred and target length mismatch");
    }
    float loss = 0.0f;
    const SynopStatus st =
        synop_vision_giou_loss_boxes(pred.data(), target.data(), pred.size(), &loss);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<Tensor> window_partition_2d(
    const Tensor& x,
    uint32_t window_size
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_vision_window_partition_2d_tensor(x.raw_handle(), window_size, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<float>> window_partition_2d_flat(
    std::span<const float> x,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    uint32_t window_size
) {
    std::vector<float> out(x.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_vision_window_partition_2d_flat(
        x.data(),
        x.size(),
        batch,
        height,
        width,
        channels,
        window_size,
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<Tensor> window_reverse_2d(
    const Tensor& windows,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    uint32_t window_size
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_window_reverse_2d_tensor(
        windows.raw_handle(), batch, height, width, channels, window_size, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<float>> window_reverse_2d_flat(
    std::span<const float> windows,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    uint32_t window_size
) {
    std::vector<float> out(windows.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_vision_window_reverse_2d_flat(
        windows.data(),
        windows.size(),
        batch,
        height,
        width,
        channels,
        window_size,
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<Tensor> cyclic_shift_2d(
    const Tensor& x,
    int32_t shift_h,
    int32_t shift_w
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_vision_cyclic_shift_2d_tensor(x.raw_handle(), shift_h, shift_w, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<float>> cyclic_shift_2d_flat(
    std::span<const float> x,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    int32_t shift_h,
    int32_t shift_w
) {
    std::vector<float> out(x.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_vision_cyclic_shift_2d_flat(
        x.data(),
        x.size(),
        batch,
        height,
        width,
        channels,
        shift_h,
        shift_w,
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<Tensor> flip_nchw(
    const Tensor& x,
    bool vertical = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_flip_nchw_tensor(x.raw_handle(), vertical, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> normalize_nchw(
    const Tensor& x,
    std::span<const float> mean,
    std::span<const float> std_vals
) noexcept {
    if (mean.size() != std_vals.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "mean and std_vals length mismatch");
    }
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_normalize_nchw_tensor(
        x.raw_handle(), mean.data(), std_vals.data(), mean.size(), &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

// ============================================================================
// 2. VisionTransforms Static Helpers
// ============================================================================

[[nodiscard]] inline Expected<Tensor> horizontal_flip_nchw(const Tensor& x) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_horizontal_flip_nchw(x.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> vertical_flip_nchw(const Tensor& x) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_vertical_flip_nchw(x.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> random_horizontal_flip_nchw(
    const Tensor& x,
    float p = 0.5f,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_vision_random_horizontal_flip_nchw(x.raw_handle(), p, seed, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> random_vertical_flip_nchw(
    const Tensor& x,
    float p = 0.5f,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_random_vertical_flip_nchw(x.raw_handle(), p, seed, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> pad_nchw(
    const Tensor& x,
    uint32_t pad_top,
    uint32_t pad_bottom,
    uint32_t pad_left,
    uint32_t pad_right,
    PadMode mode = PadMode::Constant,
    float fill = 0.0f
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_pad_nchw(
        x.raw_handle(),
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        static_cast<uint32_t>(mode),
        fill,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> center_crop_nchw(
    const Tensor& x,
    uint32_t out_h,
    uint32_t out_w
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_center_crop_nchw(x.raw_handle(), out_h, out_w, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> random_crop_nchw(
    const Tensor& x,
    uint32_t out_h,
    uint32_t out_w,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_random_crop_nchw(x.raw_handle(), out_h, out_w, seed, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> random_resized_crop_nchw(
    const Tensor& x,
    uint32_t out_h,
    uint32_t out_w,
    float scale_min = 0.08f,
    float scale_max = 1.0f,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_random_resized_crop_nchw(
        x.raw_handle(), out_h, out_w, scale_min, scale_max, seed, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> color_jitter_nchw(
    const Tensor& x,
    float brightness = 0.2f,
    float contrast = 0.2f,
    float saturation = 0.2f,
    float hue = 0.1f,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_color_jitter_nchw(
        x.raw_handle(), brightness, contrast, saturation, hue, seed, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> random_erasing_nchw(
    const Tensor& x,
    float p = 0.5f,
    float scale_min = 0.02f,
    float scale_max = 0.33f,
    float value = 0.0f,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_random_erasing_nchw(
        x.raw_handle(), p, scale_min, scale_max, value, seed, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> normalize_image_nchw(
    const Tensor& x,
    std::span<const float> mean,
    std::span<const float> std_vals
) noexcept {
    if (mean.size() != std_vals.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "mean and std_vals length mismatch");
    }
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_vision_normalize_image_nchw(
        x.raw_handle(), mean.data(), std_vals.data(), mean.size(), &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<MixupCutmixResult> mixup_cutmix_batch(
    const Tensor& images,
    std::span<const uint32_t> labels,
    uint32_t num_classes,
    bool use_cutmix = false,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* out_img = nullptr;
    SynopTensorHandle* out_lbl = nullptr;
    float lam = 1.0f;
    const SynopStatus st = synop_vision_mixup_cutmix_batch(
        images.raw_handle(),
        labels.data(),
        labels.size(),
        num_classes,
        use_cutmix,
        seed,
        &out_img,
        &out_lbl,
        &lam
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return MixupCutmixResult{Tensor(out_img), Tensor(out_lbl), lam};
}

// ============================================================================
// 3. VisionPipeline (8B Move-Only RAII Handle)
// ============================================================================

class VisionPipeline {
public:
    VisionPipeline() noexcept : handle_(nullptr) {}
    explicit VisionPipeline(SynopVisionPipelineHandle* raw) noexcept : handle_(raw) {}

    VisionPipeline(VisionPipeline&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    VisionPipeline& operator=(VisionPipeline&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    VisionPipeline(const VisionPipeline&) = delete;
    VisionPipeline& operator=(const VisionPipeline&) = delete;
    ~VisionPipeline() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_pipeline_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionPipelineHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionPipelineHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<VisionPipeline> create() noexcept {
        SynopVisionPipelineHandle* raw = nullptr;
        const SynopStatus st = synop_vision_pipeline_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return VisionPipeline(raw);
    }

    [[nodiscard]] Expected<size_t> num_ops() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_vision_pipeline_num_ops(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<void> add_horizontal_flip() noexcept {
        const SynopStatus st = synop_vision_pipeline_add_horizontal_flip(handle_);
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_vertical_flip() noexcept {
        const SynopStatus st = synop_vision_pipeline_add_vertical_flip(handle_);
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_random_horizontal_flip(float p = 0.5f) noexcept {
        const SynopStatus st = synop_vision_pipeline_add_random_horizontal_flip(handle_, p);
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_random_vertical_flip(float p = 0.5f) noexcept {
        const SynopStatus st = synop_vision_pipeline_add_random_vertical_flip(handle_, p);
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_center_crop(uint32_t out_h, uint32_t out_w) noexcept {
        const SynopStatus st = synop_vision_pipeline_add_center_crop(handle_, out_h, out_w);
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_random_crop(uint32_t out_h, uint32_t out_w) noexcept {
        const SynopStatus st = synop_vision_pipeline_add_random_crop(handle_, out_h, out_w);
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_random_resized_crop(
        uint32_t out_h,
        uint32_t out_w,
        float scale_min = 0.08f,
        float scale_max = 1.0f
    ) noexcept {
        const SynopStatus st = synop_vision_pipeline_add_random_resized_crop(
            handle_, out_h, out_w, scale_min, scale_max
        );
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_color_jitter(
        float brightness = 0.2f,
        float contrast = 0.2f,
        float saturation = 0.2f,
        float hue = 0.1f
    ) noexcept {
        const SynopStatus st = synop_vision_pipeline_add_color_jitter(
            handle_, brightness, contrast, saturation, hue
        );
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_random_erasing(
        float p = 0.5f,
        float scale_min = 0.02f,
        float scale_max = 0.33f,
        float value = 0.0f
    ) noexcept {
        const SynopStatus st = synop_vision_pipeline_add_random_erasing(
            handle_, p, scale_min, scale_max, value
        );
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_pad(
        uint32_t pad_top,
        uint32_t pad_bottom,
        uint32_t pad_left,
        uint32_t pad_right,
        PadMode mode = PadMode::Constant,
        float fill = 0.0f
    ) noexcept {
        const SynopStatus st = synop_vision_pipeline_add_pad(
            handle_,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            static_cast<uint32_t>(mode),
            fill
        );
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<void> add_normalize(
        std::span<const float> mean,
        std::span<const float> std_vals
    ) noexcept {
        if (mean.size() != std_vals.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "mean and std_vals length mismatch");
        }
        const SynopStatus st = synop_vision_pipeline_add_normalize(
            handle_, mean.data(), std_vals.data(), mean.size()
        );
        return st == SYNOP_OK ? Expected<void>{} : Expected<void>{ErrorInfo::from_last_error(st)};
    }

    [[nodiscard]] Expected<Tensor> apply(const Tensor& x, uint64_t seed = 42) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_vision_pipeline_apply(handle_, x.raw_handle(), seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopVisionPipelineHandle* handle_;
};

static_assert(
    sizeof(VisionPipeline) == sizeof(void*),
    "synop::vision::VisionPipeline must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 4. Vision Backbone Blocks (8 × 8B Move-Only RAII Handles)
// ============================================================================

class LayerScale2d {
public:
    LayerScale2d() noexcept : handle_(nullptr) {}
    explicit LayerScale2d(SynopVisionLayerScale2dHandle* raw) noexcept : handle_(raw) {}
    LayerScale2d(LayerScale2d&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    LayerScale2d& operator=(LayerScale2d&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    LayerScale2d(const LayerScale2d&) = delete;
    LayerScale2d& operator=(const LayerScale2d&) = delete;
    ~LayerScale2d() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_layer_scale2d_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionLayerScale2dHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionLayerScale2dHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<LayerScale2d> create(
        uint32_t channels,
        float init_value = 1e-6f
    ) noexcept {
        SynopVisionLayerScale2dHandle* raw = nullptr;
        const SynopStatus st = synop_vision_layer_scale2d_new(channels, init_value, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return LayerScale2d(raw);
    }

    [[nodiscard]] Expected<Tensor> forward_nchw(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_vision_layer_scale2d_forward_nchw(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> forward_last_dim(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_vision_layer_scale2d_forward_last_dim(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopVisionLayerScale2dHandle* handle_;
};
static_assert(sizeof(LayerScale2d) == sizeof(void*), "LayerScale2d must be 8-byte RAII handle");

class SqueezeExcite2d {
public:
    SqueezeExcite2d() noexcept : handle_(nullptr) {}
    explicit SqueezeExcite2d(SynopVisionSqueezeExcite2dHandle* raw) noexcept : handle_(raw) {}
    SqueezeExcite2d(SqueezeExcite2d&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    SqueezeExcite2d& operator=(SqueezeExcite2d&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    SqueezeExcite2d(const SqueezeExcite2d&) = delete;
    SqueezeExcite2d& operator=(const SqueezeExcite2d&) = delete;
    ~SqueezeExcite2d() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_squeeze_excite2d_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionSqueezeExcite2dHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionSqueezeExcite2dHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<SqueezeExcite2d> create(
        uint32_t channels,
        float rd_ratio = 0.25f,
        uint64_t seed = 42
    ) noexcept {
        SynopVisionSqueezeExcite2dHandle* raw = nullptr;
        const SynopStatus st = synop_vision_squeeze_excite2d_new(channels, rd_ratio, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SqueezeExcite2d(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_vision_squeeze_excite2d_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopVisionSqueezeExcite2dHandle* handle_;
};
static_assert(
    sizeof(SqueezeExcite2d) == sizeof(void*),
    "SqueezeExcite2d must be 8-byte RAII handle"
);

class MbConvBlock {
public:
    MbConvBlock() noexcept : handle_(nullptr) {}
    explicit MbConvBlock(SynopVisionMbConvBlockHandle* raw) noexcept : handle_(raw) {}
    MbConvBlock(MbConvBlock&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    MbConvBlock& operator=(MbConvBlock&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    MbConvBlock(const MbConvBlock&) = delete;
    MbConvBlock& operator=(const MbConvBlock&) = delete;
    ~MbConvBlock() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_mbconv_block_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionMbConvBlockHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionMbConvBlockHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<MbConvBlock> create(
        uint32_t in_channels,
        uint32_t out_channels,
        uint32_t expand_ratio = 4,
        uint32_t kernel_size = 3,
        uint32_t stride = 1,
        float se_ratio = 0.25f,
        uint64_t seed = 42
    ) noexcept {
        SynopVisionMbConvBlockHandle* raw = nullptr;
        const SynopStatus st = synop_vision_mbconv_block_new(
            in_channels, out_channels, expand_ratio, kernel_size, stride, se_ratio, seed, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return MbConvBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_vision_mbconv_block_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopVisionMbConvBlockHandle* handle_;
};
static_assert(sizeof(MbConvBlock) == sizeof(void*), "MbConvBlock must be 8-byte RAII handle");

class ConvNeXtBlock {
public:
    ConvNeXtBlock() noexcept : handle_(nullptr) {}
    explicit ConvNeXtBlock(SynopVisionConvNeXtBlockHandle* raw) noexcept : handle_(raw) {}
    ConvNeXtBlock(ConvNeXtBlock&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ConvNeXtBlock& operator=(ConvNeXtBlock&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ConvNeXtBlock(const ConvNeXtBlock&) = delete;
    ConvNeXtBlock& operator=(const ConvNeXtBlock&) = delete;
    ~ConvNeXtBlock() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_convnext_block_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionConvNeXtBlockHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionConvNeXtBlockHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ConvNeXtBlock> create(
        uint32_t channels,
        uint32_t grid_h,
        uint32_t grid_w,
        uint32_t kernel_size = 7,
        uint32_t mlp_ratio = 4,
        float layer_scale_init = 1e-6f,
        uint64_t seed = 42
    ) noexcept {
        SynopVisionConvNeXtBlockHandle* raw = nullptr;
        const SynopStatus st = synop_vision_convnext_block_new(
            channels, grid_h, grid_w, kernel_size, mlp_ratio, layer_scale_init, seed, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ConvNeXtBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_vision_convnext_block_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopVisionConvNeXtBlockHandle* handle_;
};
static_assert(sizeof(ConvNeXtBlock) == sizeof(void*), "ConvNeXtBlock must be 8-byte RAII handle");

class SwinTransformerBlock {
public:
    SwinTransformerBlock() noexcept : handle_(nullptr) {}
    explicit SwinTransformerBlock(SynopVisionSwinBlockHandle* raw) noexcept : handle_(raw) {}
    SwinTransformerBlock(SwinTransformerBlock&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    SwinTransformerBlock& operator=(SwinTransformerBlock&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    SwinTransformerBlock(const SwinTransformerBlock&) = delete;
    SwinTransformerBlock& operator=(const SwinTransformerBlock&) = delete;
    ~SwinTransformerBlock() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_swin_block_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionSwinBlockHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionSwinBlockHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<SwinTransformerBlock> create(
        uint32_t dim,
        uint32_t num_heads,
        uint32_t window_size,
        uint32_t shift_size = 0,
        uint32_t mlp_ratio = 4,
        uint64_t seed = 42
    ) noexcept {
        SynopVisionSwinBlockHandle* raw = nullptr;
        const SynopStatus st = synop_vision_swin_block_new(
            dim, num_heads, window_size, shift_size, mlp_ratio, seed, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SwinTransformerBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward_nhwc(
        const Tensor& x,
        uint32_t batch,
        uint32_t height,
        uint32_t width
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_vision_swin_block_forward_nhwc(
            handle_, x.raw_handle(), batch, height, width, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopVisionSwinBlockHandle* handle_;
};
static_assert(
    sizeof(SwinTransformerBlock) == sizeof(void*),
    "SwinTransformerBlock must be 8-byte RAII handle"
);

class PatchEmbed2d {
public:
    PatchEmbed2d() noexcept : handle_(nullptr) {}
    explicit PatchEmbed2d(SynopVisionPatchEmbed2dHandle* raw) noexcept : handle_(raw) {}
    PatchEmbed2d(PatchEmbed2d&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    PatchEmbed2d& operator=(PatchEmbed2d&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    PatchEmbed2d(const PatchEmbed2d&) = delete;
    PatchEmbed2d& operator=(const PatchEmbed2d&) = delete;
    ~PatchEmbed2d() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_patch_embed2d_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionPatchEmbed2dHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionPatchEmbed2dHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PatchEmbed2d> create(
        uint32_t in_chans,
        uint32_t embed_dim,
        uint32_t patch_size,
        uint64_t seed = 42
    ) noexcept {
        SynopVisionPatchEmbed2dHandle* raw = nullptr;
        const SynopStatus st =
            synop_vision_patch_embed2d_new(in_chans, embed_dim, patch_size, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PatchEmbed2d(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_vision_patch_embed2d_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopVisionPatchEmbed2dHandle* handle_;
};
static_assert(sizeof(PatchEmbed2d) == sizeof(void*), "PatchEmbed2d must be 8-byte RAII handle");

class VitVisionBlock {
public:
    VitVisionBlock() noexcept : handle_(nullptr) {}
    explicit VitVisionBlock(SynopVisionVitBlockHandle* raw) noexcept : handle_(raw) {}
    VitVisionBlock(VitVisionBlock&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    VitVisionBlock& operator=(VitVisionBlock&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    VitVisionBlock(const VitVisionBlock&) = delete;
    VitVisionBlock& operator=(const VitVisionBlock&) = delete;
    ~VitVisionBlock() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_vit_block_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionVitBlockHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionVitBlockHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<VitVisionBlock> create(
        uint32_t dim,
        uint32_t num_heads,
        uint32_t mlp_ratio = 4,
        float layer_scale_init = 1e-5f,
        uint64_t seed = 42
    ) noexcept {
        SynopVisionVitBlockHandle* raw = nullptr;
        const SynopStatus st = synop_vision_vit_block_new(
            dim, num_heads, mlp_ratio, layer_scale_init, seed, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return VitVisionBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_vision_vit_block_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopVisionVitBlockHandle* handle_;
};
static_assert(sizeof(VitVisionBlock) == sizeof(void*), "VitVisionBlock must be 8-byte RAII handle");

class FeaturePyramidNetwork {
public:
    FeaturePyramidNetwork() noexcept : handle_(nullptr) {}
    explicit FeaturePyramidNetwork(SynopVisionFpnHandle* raw) noexcept : handle_(raw) {}
    FeaturePyramidNetwork(FeaturePyramidNetwork&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    FeaturePyramidNetwork& operator=(FeaturePyramidNetwork&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    FeaturePyramidNetwork(const FeaturePyramidNetwork&) = delete;
    FeaturePyramidNetwork& operator=(const FeaturePyramidNetwork&) = delete;
    ~FeaturePyramidNetwork() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_vision_fpn_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVisionFpnHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVisionFpnHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<FeaturePyramidNetwork> create(
        std::span<const uint32_t> in_channels_list,
        uint32_t out_channels,
        uint64_t seed = 42
    ) noexcept {
        SynopVisionFpnHandle* raw = nullptr;
        const SynopStatus st = synop_vision_fpn_new(
            in_channels_list.data(), in_channels_list.size(), out_channels, seed, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return FeaturePyramidNetwork(raw);
    }

    [[nodiscard]] Expected<std::vector<Tensor>> forward_pyramid(
        std::span<const Tensor* const> features
    ) const {
        std::vector<const SynopTensorHandle*> raw_in;
        raw_in.reserve(features.size());
        for (const Tensor* f : features) {
            raw_in.push_back(f != nullptr ? f->raw_handle() : nullptr);
        }
        std::vector<SynopTensorHandle*> raw_out(features.size(), nullptr);
        size_t out_count = 0;
        const SynopStatus st = synop_vision_fpn_forward_pyramid(
            handle_, raw_in.data(), raw_in.size(), raw_out.data(), raw_out.size(), &out_count
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<Tensor> result;
        result.reserve(out_count);
        for (size_t i = 0; i < out_count; ++i) {
            result.emplace_back(raw_out[i]);
        }
        return result;
    }

private:
    SynopVisionFpnHandle* handle_;
};
static_assert(
    sizeof(FeaturePyramidNetwork) == sizeof(void*),
    "FeaturePyramidNetwork must be 8-byte RAII handle"
);

// ============================================================================
// 5. Full 43-Symbol Layer Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopVisionLayerCatalog> layer_catalog() noexcept {
    SynopVisionLayerCatalog cat{};
    const SynopStatus st = synop_vision_layer_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace synop::vision
