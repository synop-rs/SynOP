//! Orthogonal Serving Combination Specifications:
//! `AttentionExecutionMode` × `KvCompressionCodec` -> validated `ServingComboSpec`.

use synop_compute::{TurboQuantBits, TurboQuantConfig};

use crate::core::sched::{ServeError, ServeResult};

/// Orthogonal KV-cache compression codec (independent of attention layout!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvCompressionCodec {
    F32,
    Int8PerToken,
    Fp8E4M3PerToken,
    TurboQuant2BitQjl,
    TurboQuant3BitFast,
    TurboQuant3BitQjl,
    TurboQuant4BitFast,
    TurboQuant4BitQjl,
}

impl KvCompressionCodec {
    pub fn from_str_name(name: &str) -> ServeResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "f32_paged" => Ok(Self::F32),
            "int8" | "int8_paged" => Ok(Self::Int8PerToken),
            "fp8" | "fp8_paged" | "fp8_e4m3" => Ok(Self::Fp8E4M3PerToken),
            "tq2" | "tq2_qjl" | "turboquant_2bit_qjl" | "2bit_qjl" => Ok(Self::TurboQuant2BitQjl),
            "tq3_fast" | "turboquant_3bit_fast" | "3bit_fast" => Ok(Self::TurboQuant3BitFast),
            "tq3" | "tq3_qjl" | "turboquant_3bit_qjl" | "3bit_qjl" | "balanced" => {
                Ok(Self::TurboQuant3BitQjl)
            }
            "tq4_fast" | "turboquant_4bit_fast" | "4bit_fast" => Ok(Self::TurboQuant4BitFast),
            "tq4" | "tq4_qjl" | "turboquant_4bit_qjl" | "4bit_qjl" => Ok(Self::TurboQuant4BitQjl),
            _ => Err(ServeError::InvalidConfig {
                reason: "unknown KvCompressionCodec (f32|int8|fp8|tq2_qjl|tq3_fast|tq3_qjl|tq4_fast|tq4_qjl)",
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Int8PerToken => "int8",
            Self::Fp8E4M3PerToken => "fp8_e4m3",
            Self::TurboQuant2BitQjl => "tq2_qjl",
            Self::TurboQuant3BitFast => "tq3_fast",
            Self::TurboQuant3BitQjl => "tq3_qjl",
            Self::TurboQuant4BitFast => "tq4_fast",
            Self::TurboQuant4BitQjl => "tq4_qjl",
        }
    }

    pub const fn is_turboquant(self) -> bool {
        matches!(
            self,
            Self::TurboQuant2BitQjl
                | Self::TurboQuant3BitFast
                | Self::TurboQuant3BitQjl
                | Self::TurboQuant4BitFast
                | Self::TurboQuant4BitQjl
        )
    }

    pub fn turboquant_config(self, layer_idx: usize) -> Option<TurboQuantConfig> {
        match self {
            Self::TurboQuant2BitQjl => Some(TurboQuantConfig::ultra_2bit_qjl(layer_idx)),
            Self::TurboQuant3BitFast => Some(TurboQuantConfig::fast_3bit(layer_idx)),
            Self::TurboQuant3BitQjl => Some(TurboQuantConfig::balanced_3bit_qjl(layer_idx)),
            Self::TurboQuant4BitFast => Some(TurboQuantConfig::for_layer(
                TurboQuantBits::Bits4,
                TurboQuantBits::Bits4,
                false,
                layer_idx,
            )),
            Self::TurboQuant4BitQjl => Some(TurboQuantConfig::high_4bit(layer_idx, true)),
            Self::F32 | Self::Int8PerToken | Self::Fp8E4M3PerToken => None,
        }
    }

    /// Bytes stored per `(token, kv_head)` across BOTH K and V.
    pub fn bytes_per_token_kv_head(self, head_dim: usize) -> usize {
        if let Some(cfg) = self.turboquant_config(0) {
            let mut b = cfg.bits_k.packed_bytes(head_dim) + cfg.bits_v.packed_bytes(head_dim) + 8;
            if cfg.enable_qjl_k {
                b += head_dim / 8 + 4;
            }
            b
        } else {
            match self {
                Self::F32 => 2 * head_dim * 4,
                Self::Int8PerToken | Self::Fp8E4M3PerToken => 2 * (head_dim + 4),
                _ => unreachable!(),
            }
        }
    }

    /// Theoretical compression ratio relative to uncompressed BF16 (16 bits/elem K+V).
    pub fn compression_ratio_vs_bf16(self, head_dim: usize) -> f64 {
        let bf16_bytes = (2 * head_dim * 2) as f64;
        bf16_bytes / (self.bytes_per_token_kv_head(head_dim) as f64)
    }
}

/// Orthogonal attention execution & cache layout mode (independent of compression codec!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionExecutionMode {
    /// Contiguous sequence KV buffer executed with FlashAttention (or TurboQuant FlashAttention).
    FlashAttention,
    /// Non-contiguous physical page pool executed with PagedAttention Split-K FlashDecoding.
    PagedAttention {
        block_size: usize,
        num_blocks: usize,
        num_splits: usize,
    },
    /// Bounded O(1) StreamingLLM ring buffer: pinned initial sink tokens + trailing sliding window.
    AttentionSink {
        num_sink_tokens: usize,
        window_size: usize,
        fp32_sinks: bool,
    },
    /// Non-contiguous physical page pool combining Split-K PagedAttention with Attention Sink visibility.
    PagedAttentionSink {
        block_size: usize,
        num_blocks: usize,
        num_splits: usize,
        num_sink_tokens: usize,
        window_size: usize,
    },
    /// PagedAttention Split-K with shared-prefix Cascade LSE merge support.
    CascadePrefixPaged {
        block_size: usize,
        num_blocks: usize,
        num_splits: usize,
    },
}

impl AttentionExecutionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FlashAttention => "flash",
            Self::PagedAttention { .. } => "paged",
            Self::AttentionSink { .. } => "sink",
            Self::PagedAttentionSink { .. } => "paged_sink",
            Self::CascadePrefixPaged { .. } => "cascade_paged",
        }
    }

    pub const fn is_paged(self) -> bool {
        matches!(
            self,
            Self::PagedAttention { .. }
                | Self::PagedAttentionSink { .. }
                | Self::CascadePrefixPaged { .. }
        )
    }
}

/// KV-cache allocation & update policy for looped / recurrent-depth architectures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RecurrentKvCacheMode {
    /// Each recurrent loop iteration owns an independent KV layer slot (`O(K)` KV VRAM).
    #[default]
    PerLoop,
    /// All recurrent loop iterations share ONE KV layer slot per recurrent attention layer;
    /// each subsequent loop pass rewinds and overwrites the active token(s)' K/V entries,
    /// keeping attention KV VRAM pinned strictly to the 1-loop baseline.
    LastLoop,
}

impl RecurrentKvCacheMode {
    pub fn from_str_name(name: &str) -> ServeResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "per_loop" | "per-loop" | "perloop" => Ok(Self::PerLoop),
            "last_loop" | "last-loop" | "lastloop" => Ok(Self::LastLoop),
            _ => Err(ServeError::InvalidConfig {
                reason: "unknown RecurrentKvCacheMode (per_loop|last_loop)",
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerLoop => "per_loop",
            Self::LastLoop => "last_loop",
        }
    }

    pub const fn effective_loop_slots(self, max_loops: usize) -> usize {
        match self {
            Self::PerLoop => {
                if max_loops == 0 {
                    1
                } else {
                    max_loops
                }
            }
            Self::LastLoop => 1,
        }
    }
}

/// Per-layer KV geometry and attention modifier configuration for heterogeneous backbones
/// (e.g., alternating local sliding-window / global layers, attention logit soft-capping,
/// asymmetric `qk_head_dim != v_head_dim`, and non-power-of-two `head_dim` auto-padding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerKvConfig {
    pub num_kv_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub attn_scale: Option<f32>,
    pub sliding_window: Option<usize>,
    pub logit_softcap: Option<f32>,
}

impl LayerKvConfig {
    pub const fn uniform(num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            num_kv_heads,
            qk_head_dim: head_dim,
            v_head_dim: head_dim,
            attn_scale: None,
            sliding_window: None,
            logit_softcap: None,
        }
    }

    pub fn effective_scale(&self) -> f32 {
        self.attn_scale
            .unwrap_or_else(|| 1.0f32 / (self.qk_head_dim.max(1) as f32).sqrt())
    }
}

/// Validated serving combination pairing an [`AttentionExecutionMode`] with a [`KvCompressionCodec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ServingComboSpec {
    pub mode: AttentionExecutionMode,
    pub codec: KvCompressionCodec,
}

impl ServingComboSpec {
    pub fn new(mode: AttentionExecutionMode, codec: KvCompressionCodec) -> ServeResult<Self> {
        let spec = Self { mode, codec };
        spec.validate()?;
        Ok(spec)
    }

    /// Parses a string mode + codec pair into a validated [`ServingComboSpec`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_names(
        mode_name: &str,
        codec_name: &str,
        block_size: usize,
        num_blocks: usize,
        num_splits: usize,
        num_sink_tokens: usize,
        window_size: usize,
        fp32_sinks: bool,
    ) -> ServeResult<Self> {
        let codec = KvCompressionCodec::from_str_name(codec_name)?;
        let mode = match mode_name.trim().to_ascii_lowercase().as_str() {
            "flash" | "flash_attention" => AttentionExecutionMode::FlashAttention,
            "paged" | "paged_attention" => AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks,
                num_splits,
            },
            "sink" | "attention_sink" | "streaming_llm" => AttentionExecutionMode::AttentionSink {
                num_sink_tokens,
                window_size,
                fp32_sinks,
            },
            "paged_sink" | "paged_attention_sink" => AttentionExecutionMode::PagedAttentionSink {
                block_size,
                num_blocks,
                num_splits,
                num_sink_tokens,
                window_size,
            },
            "cascade" | "cascade_paged" => AttentionExecutionMode::CascadePrefixPaged {
                block_size,
                num_blocks,
                num_splits,
            },
            _ => {
                return Err(ServeError::InvalidConfig {
                    reason: "unknown AttentionExecutionMode (flash|paged|sink|paged_sink|cascade_paged)",
                })
            }
        };
        Self::new(mode, codec)
    }

    /// Validates that the chosen `(mode, codec)` combination is supported cleanly.
    pub fn validate(&self) -> ServeResult<()> {
        match self.mode {
            AttentionExecutionMode::FlashAttention | AttentionExecutionMode::AttentionSink { .. } => {
                if matches!(
                    self.codec,
                    KvCompressionCodec::Int8PerToken | KvCompressionCodec::Fp8E4M3PerToken
                ) {
                    return Err(ServeError::InvalidConfig {
                        reason: "INT8/FP8 KV codecs require a paged mode (paged|paged_sink|cascade_paged); use f32 or tq* for flash/sink",
                    });
                }
                if let AttentionExecutionMode::AttentionSink { window_size, .. } = self.mode {
                    if window_size == 0 {
                        return Err(ServeError::InvalidConfig {
                            reason: "AttentionSink requires window_size > 0",
                        });
                    }
                }
            }
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks,
                ..
            }
            | AttentionExecutionMode::CascadePrefixPaged {
                block_size,
                num_blocks,
                ..
            } => {
                if block_size == 0 || num_blocks == 0 {
                    return Err(ServeError::InvalidConfig {
                        reason: "paged modes require block_size > 0 and num_blocks > 0",
                    });
                }
            }
            AttentionExecutionMode::PagedAttentionSink {
                block_size,
                num_blocks,
                window_size,
                ..
            } => {
                if block_size == 0 || num_blocks == 0 || window_size == 0 {
                    return Err(ServeError::InvalidConfig {
                        reason: "PagedAttentionSink requires block_size, num_blocks, window_size > 0",
                    });
                }
            }
        }
        Ok(())
    }

    /// Canonical list of all valid `(attention_mode, kv_codec)` pairs exposed by SynOP.
    pub fn all_supported_presets() -> Vec<(&'static str, &'static str)> {
        let mut out = Vec::new();
        for codec in ["f32", "tq2_qjl", "tq3_fast", "tq3_qjl", "tq4_fast", "tq4_qjl"] {
            out.push(("flash", codec));
        }
        for mode in ["paged", "paged_sink", "cascade_paged"] {
            for codec in [
                "f32", "int8", "fp8_e4m3", "tq2_qjl", "tq3_fast", "tq3_qjl", "tq4_fast", "tq4_qjl",
            ] {
                out.push((mode, codec));
            }
        }
        for codec in ["f32", "tq2_qjl", "tq3_fast", "tq3_qjl", "tq4_fast", "tq4_qjl"] {
            out.push(("sink", codec));
        }
        out
    }

    pub fn label(&self) -> String {
        format!("{}+{}", self.mode.as_str(), self.codec.as_str())
    }
}
