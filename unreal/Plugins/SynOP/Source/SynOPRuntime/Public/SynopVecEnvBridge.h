#pragma once

#include "SynopUnrealTypes.h"

namespace synop::unreal {

/**
 * Pure C++20 environment callback contract driven synchronously on the game/simulation thread
 * by `FSynopVecEnvBridge` (zero hidden threads, `-fno-exceptions -fno-rtti` safe).
 */
class ISynopVecEnvHandler
{
public:
    virtual ~ISynopVecEnvHandler() noexcept = default;

    [[nodiscard]] virtual synop::Expected<void> OnResetEnv(
        size_t EnvIndex,
        std::optional<uint64_t> Seed,
        std::span<float> OutObs
    ) noexcept = 0;

    [[nodiscard]] virtual synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(
        size_t EnvIndex,
        std::span<const float> Action,
        std::span<float> OutObs
    ) noexcept = 0;
};

/**
 * Zero-allocation member-callback bridge connecting any UE5 actor/component (`ISynopVecEnvHandler`)
 * directly to a live Rust `synop::rl::SyncVecEnv`.
 *
 * Lifetime contract:
 * - No background threads are spawned; callbacks fire synchronously inside `ResetAll` / `StepAll`.
 * - `Shutdown()` and `~FSynopVecEnvBridge()` deterministically release the native Rust handle before
 *   the owning component or actor tears down.
 */
class FSynopVecEnvBridge
{
public:
    FSynopVecEnvBridge() noexcept = default;

    FSynopVecEnvBridge(FSynopVecEnvBridge&& Other) noexcept
        : VecEnv_(std::move(Other.VecEnv_))
        , Handler_(std::exchange(Other.Handler_, nullptr))
        , NumEnvs_(std::exchange(Other.NumEnvs_, 0u))
        , ObsDim_(std::exchange(Other.ObsDim_, 0u))
        , ActionDim_(std::exchange(Other.ActionDim_, 0u))
    {
    }

    FSynopVecEnvBridge& operator=(FSynopVecEnvBridge&& Other) noexcept
    {
        if (this != &Other)
        {
            Shutdown();
            VecEnv_ = std::move(Other.VecEnv_);
            Handler_ = std::exchange(Other.Handler_, nullptr);
            NumEnvs_ = std::exchange(Other.NumEnvs_, 0u);
            ObsDim_ = std::exchange(Other.ObsDim_, 0u);
            ActionDim_ = std::exchange(Other.ActionDim_, 0u);
        }
        return *this;
    }

    FSynopVecEnvBridge(const FSynopVecEnvBridge&) = delete;
    FSynopVecEnvBridge& operator=(const FSynopVecEnvBridge&) = delete;

    ~FSynopVecEnvBridge() noexcept
    {
        Shutdown();
    }

    [[nodiscard]] synop::Expected<void> Initialize(
        size_t NumEnvs,
        size_t ObsDim,
        size_t ActionDim,
        ISynopVecEnvHandler* Handler
    ) noexcept
    {
        Shutdown();

        if (Handler == nullptr)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "ISynopVecEnvHandler is null");
        }
        if (NumEnvs == 0u || ObsDim == 0u || ActionDim == 0u)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "NumEnvs, ObsDim, and ActionDim must all be > 0"
            );
        }

        // Uses `create_raw` with direct handler pointer (zero heap allocation, move-stable).
        auto Created = synop::rl::SyncVecEnv::create_raw(
            NumEnvs,
            ObsDim,
            ActionDim,
            &FSynopVecEnvBridge::ThunkReset,
            &FSynopVecEnvBridge::ThunkStep,
            static_cast<void*>(Handler),
            nullptr
        );
        if (!Created)
        {
            return Created.error();
        }

        VecEnv_ = std::move(Created.value());
        Handler_ = Handler;
        NumEnvs_ = NumEnvs;
        ObsDim_ = ObsDim;
        ActionDim_ = ActionDim;
        return {};
    }

    void Shutdown() noexcept
    {
        VecEnv_.reset();
        Handler_ = nullptr;
        NumEnvs_ = 0u;
        ObsDim_ = 0u;
        ActionDim_ = 0u;
    }

    [[nodiscard]] bool IsInitialized() const noexcept { return VecEnv_.valid(); }
    [[nodiscard]] size_t NumEnvs() const noexcept { return NumEnvs_; }
    [[nodiscard]] size_t ObsDim() const noexcept { return ObsDim_; }
    [[nodiscard]] size_t ActionDim() const noexcept { return ActionDim_; }

    [[nodiscard]] synop::rl::SyncVecEnv& RawVecEnv() noexcept { return VecEnv_; }
    [[nodiscard]] const synop::rl::SyncVecEnv& RawVecEnv() const noexcept { return VecEnv_; }

    [[nodiscard]] synop::Expected<std::vector<float>> ResetAll(
        std::optional<uint64_t> Seed = std::nullopt
    )
    {
        if (!VecEnv_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopVecEnvBridge is not initialized");
        }
        return VecEnv_.reset_all(Seed);
    }

    [[nodiscard]] synop::Expected<void> ResetAllToTArray(
        TArray<float>& OutObsFlat,
        std::optional<uint64_t> Seed = std::nullopt
    ) noexcept
    {
        if (!VecEnv_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopVecEnvBridge is not initialized");
        }

        const size_t TotalObs = NumEnvs_ * ObsDim_;
        const size_t MaxInt32 = static_cast<size_t>((std::numeric_limits<int32_t>::max)());
        if (TotalObs > MaxInt32)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "observation buffer exceeds TArray int32 capacity");
        }

        OutObsFlat.SetNumUninitialized(static_cast<int32_t>(TotalObs));
        const SynopStatus Status = synop_rl_sync_vec_env_reset_all(
            VecEnv_.raw_handle(),
            Seed.has_value(),
            Seed.value_or(0u),
            OutObsFlat.GetData(),
            TotalObs
        );
        if (Status != SYNOP_OK)
        {
            return synop::ErrorInfo::from_last_error(Status);
        }
        return {};
    }

    [[nodiscard]] synop::Expected<synop::rl::VecEnvStepResult> StepAll(
        std::span<const float> ActionsFlat
    )
    {
        if (!VecEnv_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopVecEnvBridge is not initialized");
        }
        return VecEnv_.step_all(ActionsFlat);
    }

    [[nodiscard]] synop::Expected<synop::rl::VecEnvStepResult> StepAll(
        const TArrayView<const float>& ActionsFlat
    )
    {
        if (ActionsFlat.Num() < 0)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ActionsFlat length must be non-negative");
        }
        const size_t Count = static_cast<size_t>(ActionsFlat.Num());
        const float* Ptr = (Count > 0u) ? ActionsFlat.GetData() : nullptr;
        return StepAll(std::span<const float>(Ptr, Count));
    }

private:
    static SynopStatus ThunkReset(
        size_t EnvIdx,
        bool HasSeed,
        uint64_t Seed,
        void* UserData,
        float* OutObs,
        size_t ObsLen
    ) noexcept
    {
        if (UserData == nullptr)
        {
            return SYNOP_ERR_NULL_POINTER;
        }
        auto* Handler = static_cast<ISynopVecEnvHandler*>(UserData);
        const synop::Expected<void> Res = Handler->OnResetEnv(
            EnvIdx,
            HasSeed ? std::optional<uint64_t>(Seed) : std::nullopt,
            std::span<float>(OutObs, ObsLen)
        );
        return Res ? SYNOP_OK : Res.error().code;
    }

    static SynopStatus ThunkStep(
        size_t EnvIdx,
        const float* Action,
        size_t ActionLen,
        void* UserData,
        float* OutObs,
        size_t ObsLen,
        float* OutReward,
        bool* OutTerminated,
        bool* OutTruncated
    ) noexcept
    {
        if (UserData == nullptr || OutReward == nullptr || OutTerminated == nullptr ||
            OutTruncated == nullptr)
        {
            return SYNOP_ERR_NULL_POINTER;
        }
        auto* Handler = static_cast<ISynopVecEnvHandler*>(UserData);
        const synop::Expected<synop::rl::EnvStepOutput> Res = Handler->OnStepEnv(
            EnvIdx,
            std::span<const float>(Action, ActionLen),
            std::span<float>(OutObs, ObsLen)
        );
        if (!Res)
        {
            return Res.error().code;
        }
        *OutReward = Res.value().reward;
        *OutTerminated = Res.value().terminated;
        *OutTruncated = Res.value().truncated;
        return SYNOP_OK;
    }

    synop::rl::SyncVecEnv VecEnv_{};
    ISynopVecEnvHandler* Handler_{nullptr};
    size_t NumEnvs_{0u};
    size_t ObsDim_{0u};
    size_t ActionDim_{0u};
};

} // namespace synop::unreal
