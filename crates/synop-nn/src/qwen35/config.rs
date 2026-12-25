//! Official Qwen3.5-4B (and arbitrary Qwen3.5 family) configuration & HuggingFace `config.json` parser.

use std::fs;
use std::path::Path;

use synop_compute::{ComputeError, ComputeResult};

/// Per-layer token mixer type in Qwen3.5 hybrid backbones (3:1 linear:full ratio).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Qwen35LayerType {
    /// Gated DeltaNet linear attention with O(1) recurrent state + causal Conv1d(k=4).
    LinearAttention,
    /// Full Gated GQA Softmax Attention (`attn_output_gate=true`, Partial Interleaved MRoPE).
    FullAttention,
}

/// Text decoder configuration (`text_config` in official `Qwen/Qwen3.5-4B/config.json`).
#[derive(Clone, Debug)]
pub struct Qwen35TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub full_attention_interval: usize,
    pub layer_types: Vec<Qwen35LayerType>,
    // Full gated attention
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
    // Gated DeltaNet linear attention
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    // RoPE & Norm
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub mrope_section: [usize; 3],
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub mtp_num_hidden_layers: usize,
    pub eos_token_id: u32,
}

impl Qwen35TextConfig {
    /// Official `Qwen/Qwen3.5-4B` text backbone configuration (exact HF `config.json`).
    pub fn qwen35_4b() -> Self {
        let num_hidden_layers = 32;
        let full_attention_interval = 4;
        let layer_types = (0..num_hidden_layers)
            .map(|i| {
                if (i + 1) % full_attention_interval == 0 {
                    Qwen35LayerType::FullAttention
                } else {
                    Qwen35LayerType::LinearAttention
                }
            })
            .collect();
        Self {
            vocab_size: 248_320,
            hidden_size: 2560,
            intermediate_size: 9216,
            num_hidden_layers,
            full_attention_interval,
            layer_types,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 256,
            attn_output_gate: true,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            mrope_section: [11, 11, 10],
            max_position_embeddings: 262_144,
            tie_word_embeddings: true,
            mtp_num_hidden_layers: 1,
            eos_token_id: 248_044,
        }
    }

    /// Compact 4-layer (3 DeltaNet + 1 Full Attention) config preserving exact Qwen3.5 3:1 structure
    /// for fast CPU/CUDA parity tests.
    pub fn tiny_test() -> Self {
        Self {
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 4,
            full_attention_interval: 4,
            layer_types: vec![
                Qwen35LayerType::LinearAttention,
                Qwen35LayerType::LinearAttention,
                Qwen35LayerType::LinearAttention,
                Qwen35LayerType::FullAttention,
            ],
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            attn_output_gate: true,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            mrope_section: [2, 1, 1],
            max_position_embeddings: 4096,
            tie_word_embeddings: true,
            mtp_num_hidden_layers: 1,
            eos_token_id: 2,
        }
    }

    #[inline]
    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor).round() as usize
    }

    #[inline]
    pub fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    #[inline]
    pub fn linear_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn linear_conv_dim(&self) -> usize {
        self.linear_key_dim() * 2 + self.linear_value_dim()
    }

    /// Indices of all Full Attention layers (8 layers for Qwen3.5-4B: `[3, 7, 11, 15, 19, 23, 27, 31]`).
    pub fn full_attention_layer_indices(&self) -> Vec<usize> {
        self.layer_types
            .iter()
            .enumerate()
            .filter_map(|(i, &lt)| (lt == Qwen35LayerType::FullAttention).then_some(i))
            .collect()
    }

    /// Indices of all Gated DeltaNet linear attention layers (24 layers for Qwen3.5-4B).
    pub fn linear_attention_layer_indices(&self) -> Vec<usize> {
        self.layer_types
            .iter()
            .enumerate()
            .filter_map(|(i, &lt)| (lt == Qwen35LayerType::LinearAttention).then_some(i))
            .collect()
    }
}

/// Vision encoder configuration (`vision_config` in official `Qwen/Qwen3.5-4B/config.json`).
#[derive(Clone, Debug)]
pub struct Qwen35VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
}

impl Qwen35VisionConfig {
    /// Official `Qwen/Qwen3.5-4B` 24-layer ViT encoder configuration.
    pub fn qwen35_4b() -> Self {
        Self {
            depth: 24,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_heads: 16,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            num_position_embeddings: 2304,
            out_hidden_size: 2560,
        }
    }

    pub fn tiny_test(out_hidden_size: usize) -> Self {
        Self {
            depth: 2,
            hidden_size: 32,
            intermediate_size: 64,
            num_heads: 4,
            in_channels: 3,
            patch_size: 4,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            num_position_embeddings: 16, // 4x4 grid
            out_hidden_size,
        }
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    #[inline]
    pub fn patch_input_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

/// Unified Qwen3.5 multimodal + text + MTP model configuration.
#[derive(Clone, Debug)]
pub struct Qwen35Config {
    pub text_config: Qwen35TextConfig,
    pub vision_config: Option<Qwen35VisionConfig>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

impl Qwen35Config {
    pub fn qwen35_4b() -> Self {
        Self {
            text_config: Qwen35TextConfig::qwen35_4b(),
            vision_config: Some(Qwen35VisionConfig::qwen35_4b()),
            image_token_id: 248_056,
            video_token_id: 248_057,
            vision_start_token_id: 248_053,
            vision_end_token_id: 248_054,
        }
    }

    pub fn tiny_test() -> Self {
        let tc = Qwen35TextConfig::tiny_test();
        let vc = Qwen35VisionConfig::tiny_test(tc.hidden_size);
        Self {
            text_config: tc,
            vision_config: Some(vc),
            image_token_id: 250,
            video_token_id: 251,
            vision_start_token_id: 248,
            vision_end_token_id: 249,
        }
    }

    /// Parses an official HuggingFace `config.json` file (zero external JSON dependencies).
    pub fn from_hf_json_file(path: impl AsRef<Path>) -> ComputeResult<Self> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|_| ComputeError::InvalidArgument("failed to read Qwen3.5 config.json"))?;
        Self::from_hf_json_str(&raw)
    }

    pub fn from_hf_json_str(json: &str) -> ComputeResult<Self> {
        let mut cfg = Self::qwen35_4b();
        let text_sub = extract_json_object(json, "text_config").unwrap_or(json);
        let tc = &mut cfg.text_config;
        if let Some(v) = find_usize(text_sub, "vocab_size") { tc.vocab_size = v; }
        if let Some(v) = find_usize(text_sub, "hidden_size") { tc.hidden_size = v; }
        if let Some(v) = find_usize(text_sub, "intermediate_size") { tc.intermediate_size = v; }
        if let Some(v) = find_usize(text_sub, "num_hidden_layers") { tc.num_hidden_layers = v; }
        if let Some(v) = find_usize(text_sub, "full_attention_interval") { tc.full_attention_interval = v; }
        if let Some(v) = find_usize(text_sub, "num_attention_heads") { tc.num_attention_heads = v; }
        if let Some(v) = find_usize(text_sub, "num_key_value_heads") { tc.num_key_value_heads = v; }
        if let Some(v) = find_usize(text_sub, "head_dim") { tc.head_dim = v; }
        if let Some(v) = find_bool(text_sub, "attn_output_gate") { tc.attn_output_gate = v; }
        if let Some(v) = find_usize(text_sub, "linear_num_key_heads") { tc.linear_num_key_heads = v; }
        if let Some(v) = find_usize(text_sub, "linear_num_value_heads") { tc.linear_num_value_heads = v; }
        if let Some(v) = find_usize(text_sub, "linear_key_head_dim") { tc.linear_key_head_dim = v; }
        if let Some(v) = find_usize(text_sub, "linear_value_head_dim") { tc.linear_value_head_dim = v; }
        if let Some(v) = find_usize(text_sub, "linear_conv_kernel_dim") { tc.linear_conv_kernel_dim = v; }
        if let Some(v) = find_f32(text_sub, "rms_norm_eps") { tc.rms_norm_eps = v; }
        if let Some(v) = find_usize(text_sub, "max_position_embeddings") { tc.max_position_embeddings = v; }
        if let Some(v) = find_bool(text_sub, "tie_word_embeddings") { tc.tie_word_embeddings = v; }
        if let Some(v) = find_usize(text_sub, "mtp_num_hidden_layers") { tc.mtp_num_hidden_layers = v; }
        if let Some(v) = find_usize(text_sub, "eos_token_id") { tc.eos_token_id = v as u32; }

        let rope_sub = extract_json_object(text_sub, "rope_parameters").unwrap_or(text_sub);
        if let Some(v) = find_f32(rope_sub, "rope_theta") { tc.rope_theta = v; }
        if let Some(v) = find_f32(rope_sub, "partial_rotary_factor") { tc.partial_rotary_factor = v; }
        if let Some(arr) = find_usize_array(rope_sub, "mrope_section") {
            if arr.len() >= 3 {
                tc.mrope_section = [arr[0], arr[1], arr[2]];
            }
        }
        if let Some(lts) = find_string_array(text_sub, "layer_types") {
            if !lts.is_empty() {
                tc.layer_types = lts
                    .into_iter()
                    .map(|s| {
                        if s == "full_attention" {
                            Qwen35LayerType::FullAttention
                        } else {
                            Qwen35LayerType::LinearAttention
                        }
                    })
                    .collect();
            }
        } else {
            let interval = tc.full_attention_interval.max(1);
            tc.layer_types = (0..tc.num_hidden_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        Qwen35LayerType::FullAttention
                    } else {
                        Qwen35LayerType::LinearAttention
                    }
                })
                .collect();
        }

        if let Some(vsub) = extract_json_object(json, "vision_config") {
            let mut vc = Qwen35VisionConfig::qwen35_4b();
            if let Some(v) = find_usize(vsub, "depth") { vc.depth = v; }
            if let Some(v) = find_usize(vsub, "hidden_size") { vc.hidden_size = v; }
            if let Some(v) = find_usize(vsub, "intermediate_size") { vc.intermediate_size = v; }
            if let Some(v) = find_usize(vsub, "num_heads") { vc.num_heads = v; }
            if let Some(v) = find_usize(vsub, "in_channels") { vc.in_channels = v; }
            if let Some(v) = find_usize(vsub, "patch_size") { vc.patch_size = v; }
            if let Some(v) = find_usize(vsub, "temporal_patch_size") { vc.temporal_patch_size = v; }
            if let Some(v) = find_usize(vsub, "spatial_merge_size") { vc.spatial_merge_size = v; }
            if let Some(v) = find_usize(vsub, "num_position_embeddings") { vc.num_position_embeddings = v; }
            if let Some(v) = find_usize(vsub, "out_hidden_size") { vc.out_hidden_size = v; }
            cfg.vision_config = Some(vc);
        } else {
            cfg.vision_config = None;
        }
        if let Some(v) = find_usize(json, "image_token_id") { cfg.image_token_id = v as u32; }
        if let Some(v) = find_usize(json, "video_token_id") { cfg.video_token_id = v as u32; }
        if let Some(v) = find_usize(json, "vision_start_token_id") { cfg.vision_start_token_id = v as u32; }
        if let Some(v) = find_usize(json, "vision_end_token_id") { cfg.vision_end_token_id = v as u32; }
        Ok(cfg)
    }
}

// --- Zero-dependency JSON field extractors ---

fn extract_json_object<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = s.find(&needle)?;
    let rest = &s[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, ch) in after.char_indices() {
        if in_str {
            if esc { esc = false; } else if ch == '\\' { esc = true; } else if ch == '"' { in_str = false; }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&after[..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_value_token<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut search = s;
    while let Some(pos) = search.find(&needle) {
        let rest = &search[pos + needle.len()..];
        let trimmed = rest.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let val = after_colon.trim_start();
            let end = val.find([',', '}', ']', '\n', '\r']).unwrap_or(val.len());
            return Some(val[..end].trim());
        }
        search = rest;
    }
    None
}

fn find_usize(s: &str, key: &str) -> Option<usize> {
    let tok = find_value_token(s, key)?;
    tok.parse::<usize>().ok().or_else(|| tok.parse::<f64>().ok().map(|v| v as usize))
}

fn find_f32(s: &str, key: &str) -> Option<f32> {
    find_value_token(s, key)?.parse::<f32>().ok()
}

fn find_bool(s: &str, key: &str) -> Option<bool> {
    match find_value_token(s, key)? {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn find_usize_array(s: &str, key: &str) -> Option<Vec<usize>> {
    let needle = format!("\"{key}\"");
    let pos = s.find(&needle)?;
    let rest = &s[pos + needle.len()..];
    let lb = rest.find('[')?;
    let rb = rest[lb..].find(']')?;
    let inner = &rest[lb + 1..lb + rb];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if let Ok(v) = p.parse::<usize>() {
            out.push(v);
        }
    }
    Some(out)
}

fn find_string_array(s: &str, key: &str) -> Option<Vec<String>> {
    let needle = format!("\"{key}\"");
    let pos = s.find(&needle)?;
    let rest = &s[pos + needle.len()..];
    let lb = rest.find('[')?;
    let rb = rest[lb..].find(']')?;
    let inner = &rest[lb + 1..lb + rb];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let p = part.trim().trim_matches('"');
        if !p.is_empty() {
            out.push(p.to_string());
        }
    }
    Some(out)
}
