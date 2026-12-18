#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "SynopVecEnvBridge.h"
#include "SynopVecEnvComponent.generated.h"

/**
 * Unreal Engine 5 UHT-compliant `UActorComponent` hosting `synop::unreal::FSynopVecEnvBridge`.
 * Subclass in C++ and override `OnResetEnv` / `OnStepEnv` to drive synchronous RL rollouts
 * directly from UE5 gameplay ticks without background threads.
 *
 * Note: Pure C++20 bridge types live in `SynopVecEnvBridge.h` so `UCLASS()` and
 * `SynopVecEnvComponent.generated.h` remain unconditionally top-level for UnrealHeaderTool.
 */
UCLASS(ClassGroup = (SynOP), meta = (BlueprintSpawnableComponent))
class SYNOPRUNTIME_API USynopVecEnvComponent : public UActorComponent, public synop::unreal::ISynopVecEnvHandler
{
    GENERATED_BODY()

public:
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|RL")
    int32 NumEnvs = 1;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|RL")
    int32 ObsDim = 4;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|RL")
    int32 ActionDim = 2;

    USynopVecEnvComponent()
    {
        PrimaryComponentTick.bCanEverTick = false;
    }

    virtual void BeginPlay() override
    {
        Super::BeginPlay();
        if (NumEnvs > 0 && ObsDim > 0 && ActionDim > 0)
        {
            (void)Bridge.Initialize(
                static_cast<size_t>(NumEnvs),
                static_cast<size_t>(ObsDim),
                static_cast<size_t>(ActionDim),
                this
            );
        }
    }

    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override
    {
        Bridge.Shutdown();
        Super::EndPlay(EndPlayReason);
    }

    [[nodiscard]] synop::unreal::FSynopVecEnvBridge& GetBridge() noexcept { return Bridge; }
    [[nodiscard]] const synop::unreal::FSynopVecEnvBridge& GetBridge() const noexcept { return Bridge; }

    [[nodiscard]] virtual synop::Expected<void> OnResetEnv(
        size_t /*EnvIndex*/,
        std::optional<uint64_t> /*Seed*/,
        std::span<float> OutObs
    ) noexcept override
    {
        for (float& Value : OutObs)
        {
            Value = 0.0f;
        }
        return {};
    }

    [[nodiscard]] virtual synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(
        size_t /*EnvIndex*/,
        std::span<const float> /*Action*/,
        std::span<float> OutObs
    ) noexcept override
    {
        for (float& Value : OutObs)
        {
            Value = 0.0f;
        }
        return synop::rl::EnvStepOutput{0.0f, false, false};
    }

protected:
    synop::unreal::FSynopVecEnvBridge Bridge;
};
