//! Open-source model capabilities registry.
//!
//! This module provides a const registry of open-source models (primarily vLLM-compatible)
//! with their detected capabilities. Use this for OpenAI-compatible endpoints serving
//! open-source models like Qwen, MiniMax, DeepSeek, Llama, etc.
//!
//! ## Usage
//!
//! ```ignore
//! use crate::llm::oss_capabilities::get_oss_capabilities;
//!
//! let caps = get_oss_capabilities("qwen/qwen3.5-27b-instruct");
//! assert!(caps.tool_calling);
//! ```

use std::collections::HashMap;
use std::sync::LazyLock;

use flashmind_types::ModelCapabilities;

const TEXT_ONLY: ModelCapabilities = ModelCapabilities {
    tool_calling: false,
    images: false,
    documents: false,
    video: false,
    audio: false,
    reasoning: false,
    audio_output: false,
    image_generation: false,
    video_generation: false,
};

const TOOLS: ModelCapabilities = ModelCapabilities {
    tool_calling: true,
    ..TEXT_ONLY
};

const TOOLS_REASONING: ModelCapabilities = ModelCapabilities {
    reasoning: true,
    ..TOOLS
};

const IMAGE_INPUT: ModelCapabilities = ModelCapabilities {
    images: true,
    ..TEXT_ONLY
};

const IMAGE_DOCUMENT_INPUT: ModelCapabilities = ModelCapabilities {
    documents: true,
    ..IMAGE_INPUT
};

const TOOLS_IMAGE_DOCUMENT: ModelCapabilities = ModelCapabilities {
    tool_calling: true,
    ..IMAGE_DOCUMENT_INPUT
};

const TOOLS_IMAGE_DOCUMENT_REASONING: ModelCapabilities = ModelCapabilities {
    reasoning: true,
    ..TOOLS_IMAGE_DOCUMENT
};

const TOOLS_IMAGE_VIDEO: ModelCapabilities = ModelCapabilities {
    images: true,
    video: true,
    ..TOOLS
};

const TOOLS_IMAGE_DOCUMENT_VIDEO: ModelCapabilities = ModelCapabilities {
    documents: true,
    ..TOOLS_IMAGE_VIDEO
};

const TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING: ModelCapabilities = ModelCapabilities {
    reasoning: true,
    ..TOOLS_IMAGE_DOCUMENT_VIDEO
};

const TOOLS_MULTIMODAL_REASONING: ModelCapabilities = ModelCapabilities {
    audio: true,
    ..TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING
};

const TOOLS_MULTIMODAL_REASONING_AUDIO_OUTPUT: ModelCapabilities = ModelCapabilities {
    audio_output: true,
    ..TOOLS_MULTIMODAL_REASONING
};

/// Registry of open-source model capabilities.
/// Keys are lowercase model identifiers (with or without organization prefix).
///
/// Capabilities are based on model architecture and known support:
/// - Tool calling: Based on whether the model supports function calling via chat templates
/// - Vision: For VL (vision-language) models
/// - Reasoning: For reasoning-focused models (e.g., DeepSeek-R1, Qwen3-32B)
pub static OSS_MODEL_CAPABILITIES: &[(&str, ModelCapabilities)] = &[
    // ============ Gemma 4 Series ============
    // Gemma 4 - Multimodal frontier models with native reasoning and tool calling
    // Official sizes: E2B (2B), E4B (4B), 26B MoE (activates 4B), 31B Dense
    ("google/gemma-4-e2b-it", TOOLS_MULTIMODAL_REASONING),
    ("google/gemma-4-e4b-it", TOOLS_MULTIMODAL_REASONING),
    (
        "google/gemma-4-26b-a4b-it",
        TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING,
    ),
    (
        "google/gemma-4-31b-it",
        TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING,
    ),
    // ============ Qwen3.6 Series ============
    // Qwen3.6-35B-A3B - First open-weight variant of Qwen3.6, MoE (35B total, 3B activated)
    // Vision-language model with native 262K context (extensible to 1M via YaRN)
    // Strong agentic coding, tool calling, thinking mode by default
    // Supports: images, documents (scanned PDFs), video
    ("qwen/qwen3.6-35b-a3b", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    (
        "qwen/qwen3.6-35b-a3b-fp8",
        TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING,
    ),
    ("qwen/qwen3.6-27b", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    // ============ Qwen3.5 Series ============
    // Qwen3.5 base models - excellent tool calling support, up to 262K context
    // All Qwen3.5 models are VLMs with early fusion training
    // Support: images, documents (scanned PDFs), video
    ("qwen/qwen3.5-0.5b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-1.8b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-4b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-7b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-9b", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    ("qwen/qwen3.5-14b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-27b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-32b", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    // ============ Llama 4 Series ============
    // Llama 4 - Next-gen open models with native multimodal (text, image, video) support
    ("meta/llama-4-8b", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    ("meta/llama-4-70b", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    ("meta/llama-4-400b", TOOLS_MULTIMODAL_REASONING),
    // ============ DeepSeek V3.2 Series ============
    // DeepSeek V3.2 - High-efficiency reasoning models (NOT multimodal)
    ("deepseek/deepseek-v3.2-exp", TOOLS_REASONING),
    ("deepseek/deepseek-v3.2", TOOLS_REASONING),
    ("qwen/qwen3.5-72b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-122b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-397b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    // Qwen3.5 Instruct variants - all support vision, docs, video
    ("qwen/qwen3.5-0.5b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-1.8b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-4b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-7b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-14b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-27b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    (
        "qwen/qwen3.5-32b-instruct",
        TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING,
    ),
    ("qwen/qwen3.5-72b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-122b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    // Qwen3.5 Flash variants (fast versions) - also support vision, docs, video
    ("qwen/qwen3.5-flash-02-24", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen3.5-flash-08-24", TOOLS_IMAGE_DOCUMENT_VIDEO),
    // ============ Qwen3 Series (newer generation) ============
    ("qwen/qwen3-8b", TOOLS),
    ("qwen/qwen3-14b", TOOLS),
    ("qwen/qwen3-32b", TOOLS_REASONING),
    ("qwen/qwen3-72b", TOOLS),
    // ============ Qwen3 Coder Series ============
    // Code-focused Qwen3 models — text-only, no vision
    ("qwen/qwen3-coder", TOOLS),
    // Qwen3-Coder-Next - 80B MoE model (3B active) with 256K context for agentic coding
    // Text-only: no vision, audio, or video support
    ("qwen/qwen3-coder-next", TOOLS),
    // ============ Qwen2.5 VL Series (Vision) ============
    ("qwen/qwen2.5-vl-3b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen2.5-vl-7b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen2.5-vl-72b", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen2.5-vl-3b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen2.5-vl-7b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    ("qwen/qwen2.5-vl-72b-instruct", TOOLS_IMAGE_DOCUMENT_VIDEO),
    // ============ Qwen2 VL Series ============
    ("qwen/qwen2-vl-2b", TOOLS_IMAGE_VIDEO),
    ("qwen/qwen2-vl-7b", TOOLS_IMAGE_VIDEO),
    ("qwen/qwen2-vl-72b", TOOLS_IMAGE_VIDEO),
    // ============ MiniMax Series ============
    ("minimaxai/minimax-m4", TOOLS_IMAGE_DOCUMENT_REASONING),
    (
        "minimaxai/minimax-m4-highspeed",
        TOOLS_IMAGE_DOCUMENT_REASONING,
    ),
    (
        "minimaxai/minimax-m3.1-flash",
        TOOLS_IMAGE_DOCUMENT_REASONING,
    ),
    ("minimaxai/minimax-m3", TOOLS_IMAGE_DOCUMENT_REASONING),
    ("minimaxai/minimax-m2.7", TOOLS_REASONING),
    ("minimaxai/minimax-m2.7-highspeed", TOOLS_REASONING),
    ("minimaxai/minimax-m2.5", TOOLS_REASONING),
    ("minimaxai/minimax-m2.5-highspeed", TOOLS_REASONING),
    ("minimaxai/minimax-m2.5-fp8", TOOLS_REASONING),
    ("minimaxai/minimax-m2.1", TOOLS_REASONING),
    ("minimaxai/minimax-m2.1-highspeed", TOOLS_REASONING),
    ("minimaxai/minimax-m2", TOOLS_REASONING),
    ("minimaxai/minimax-m1", TOOLS),
    ("minimaxai/minimax-text-01", TOOLS_IMAGE_DOCUMENT_REASONING),
    // ============ DeepSeek Series ============
    // DeepSeek V3 - 128K context, strong reasoning
    ("deepseek-ai/deepseek-v3", TOOLS_REASONING),
    ("deepseek-ai/deepseek-v3.1", TOOLS_REASONING),
    ("deepseek-ai/deepseek-v3.2", TOOLS_REASONING),
    // DeepSeek Coder V2
    ("deepseek-ai/deepseek-coder-v2", TOOLS_REASONING),
    ("deepseek-ai/deepseek-coder-v2-lite", TOOLS),
    // DeepSeek V2 series
    ("deepseek-ai/deepseek-v2", TOOLS_REASONING),
    ("deepseek-ai/deepseek-v2-chat", TOOLS_REASONING),
    ("deepseek-ai/deepseek-v2.5", TOOLS_REASONING),
    // DeepSeek LLM series
    ("deepseek-ai/deepseek-llm-67b", TOOLS),
    ("deepseek-ai/deepseek-llm-67b-chat", TOOLS),
    // ============ Meta Llama Series ============
    // Llama 4 - Vision support
    ("meta-llama/llama-4-scout", TOOLS_IMAGE_DOCUMENT_REASONING),
    (
        "meta-llama/llama-4-maverick",
        TOOLS_IMAGE_DOCUMENT_REASONING,
    ),
    // Llama 3.2 Vision
    ("meta-llama/llama-3.2-1b", TOOLS),
    ("meta-llama/llama-3.2-3b", TOOLS),
    (
        "meta-llama/llama-3.2-11b-vision-instruct",
        TOOLS_IMAGE_DOCUMENT,
    ),
    (
        "meta-llama/llama-3.2-90b-vision-instruct",
        TOOLS_IMAGE_DOCUMENT,
    ),
    // Llama 3.1
    ("meta-llama/llama-3.1-8b", TOOLS),
    ("meta-llama/llama-3.1-70b", TOOLS),
    ("meta-llama/llama-3.1-405b", TOOLS),
    // Llama 3
    ("meta-llama/llama-3-8b", TOOLS),
    ("meta-llama/llama-3-70b", TOOLS),
    // ============ Mistral Series ============
    // Mistral Large
    ("mistralai/mistral-large", TOOLS_REASONING),
    ("mistralai/mistral-large-2411", TOOLS_REASONING),
    // Mistral Nemo
    ("mistralai/mistral-nemo", TOOLS),
    // Mixtral (mixture of experts)
    ("mistralai/mixtral-8x7b", TOOLS),
    ("mistralai/mixtral-8x22b", TOOLS),
    // Mistral Small
    ("mistralai/mistral-small", TOOLS),
    ("mistralai/mistral-small-24b", TOOLS_REASONING),
    // Mistral Medium 3.5
    (
        "mistralai/mistral-medium-3.5-128b",
        TOOLS_IMAGE_DOCUMENT_REASONING,
    ),
    // Mistral Small 4
    (
        "mistralai/mistral-small-4-119b",
        TOOLS_IMAGE_DOCUMENT_REASONING,
    ),
    // Devstral
    ("mistralai/devstral-small-2-24b-instruct", TOOLS),
    ("mistralai/devstral-2-123b-instruct", TOOLS),
    // ============ Cohere Series ============
    ("cohere/command-a", TOOLS_REASONING),
    ("cohere/command-r", TOOLS_REASONING),
    ("cohere/command-r-plus", TOOLS_REASONING),
    ("cohere/command-r7b-12-2024", TOOLS_REASONING),
    // ============ Google Gemma Series ============
    ("google/gemma-2-2b", TOOLS),
    ("google/gemma-2-9b", TOOLS),
    ("google/gemma-2-27b", TOOLS),
    ("google/gemma-3-1b", TOOLS_IMAGE_DOCUMENT),
    ("google/gemma-3-4b", TOOLS_IMAGE_DOCUMENT),
    ("google/gemma-3-12b", TOOLS_IMAGE_DOCUMENT),
    // ============ AI21 Labs Jurassic Series ============
    ("ai21/jamba-1.5-large", TOOLS_REASONING),
    ("ai21/jamba-1.5-mini", TOOLS),
    // ============ Snowflake Arctic ============
    ("snowflake/snowflake-arctic-instruct", TOOLS),
    // ============ ByteDance Series ============
    ("bytedance/豆包", TOOLS),
    // ============ Alibaba Qwen2.5 Code ============
    ("qwen/qwen2.5-coder-1.5b", TOOLS),
    ("qwen/qwen2.5-coder-7b", TOOLS),
    ("qwen/qwen2.5-coder-14b", TOOLS),
    ("qwen/qwen2.5-coder-32b", TOOLS_REASONING),
    // ============ Nous-Hermes Series ============
    ("nousresearch/hermes-3", TOOLS_REASONING),
    ("nousresearch/hermes-2-pro", TOOLS),
    // ============ Fireworks AI Models ============
    ("fireworks/firefunction-v2", TOOLS_REASONING),
    // ============ Abacus AI ============
    ("abacusai/smaug-72b", TOOLS),
    // ============ 01.AI Yi Series ============
    ("01-ai/yi-1.5-6b", TOOLS),
    ("01-ai/yi-1.5-9b", TOOLS),
    ("01-ai/yi-1.5-34b", TOOLS),
    // ============ Phi Series (Microsoft) ============
    ("microsoft/phi-4", TOOLS_REASONING),
    ("microsoft/phi-4-mini", TOOLS_REASONING),
    ("microsoft/phi-3.5-mini", TOOLS),
    ("microsoft/phi-3-medium", TOOLS),
    // ============ Falcon Series ============
    ("tiiuae/falcon3-10b", TOOLS),
    ("tiiuae/falcon3-72b", TOOLS),
    ("tiiuae/falcon-m2-10b", TOOLS),
    // ============ OLMo Series (Allen AI) ============
    ("allenai/olmo-2-13b", TOOLS),
    ("allenai/olmo-2-32b", TOOLS),
    // ============ SmolVLM (IBM) ============
    ("ibm/smolvlm-256m", IMAGE_INPUT),
    ("ibm/smolvlm-1.7b", IMAGE_INPUT),
    // ============ NVLM (NVIDIA) ============
    ("nvidia/nvlm-1.0-72b", TOOLS_IMAGE_DOCUMENT_REASONING),
    // ============ Aya Series (Cohere) ============
    ("cohere/aya-23-8b", TOOLS),
    ("cohere/aya-23-35b", TOOLS),
    // ============ DeepSeek R1 & V4 Series ============
    ("deepseek-ai/deepseek-r1", TOOLS_REASONING),
    ("deepseek-ai/deepseek-v4-pro", TOOLS_REASONING),
    ("deepseek-ai/deepseek-v4-flash", TOOLS_REASONING),
    ("deepseek-ai/deepseek-v3.2-speciale", TOOLS_REASONING),
    ("deepseek-ai/deepseek-ocr", IMAGE_DOCUMENT_INPUT),
    ("deepseek-ai/deepseek-ocr-2", IMAGE_DOCUMENT_INPUT),
    ("deepseek-ai/deepseek-math-v2", TOOLS_REASONING),
    // ============ GLM Series (Zhipu AI) ============
    ("zai-org/glm-5.1", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    ("zai-org/glm-5", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    ("zai-org/glm-4.7", TOOLS_IMAGE_DOCUMENT_REASONING),
    ("zai-org/glm-4.7-flash", TOOLS_IMAGE_DOCUMENT),
    // ============ Kimi / Moonshot Series ============
    ("moonshotai/kimi-k2.6", TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING),
    ("moonshotai/kimi-k2.5", TOOLS_IMAGE_DOCUMENT_REASONING),
    ("moonshotai/kimi-k2-instruct", TOOLS_REASONING),
    (
        "moonshotai/kimi-vl-a3b-thinking",
        TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING,
    ),
    (
        "moonshotai/kimi-vl-a3b-instruct",
        TOOLS_IMAGE_DOCUMENT_VIDEO,
    ),
    ("moonshotai/moonlight-16b-a3b-instruct", TOOLS),
    // ============ NVIDIA Nemotron Series ============
    ("nvidia/nemotron-3-nano-30b-a3b", TOOLS_REASONING),
    ("nvidia/nemotron-3-super-120b-a12b", TOOLS_REASONING),
    ("nvidia/llama-3.1-nemotron-ultra-253b-v1", TOOLS_REASONING),
    ("nvidia/llama-3.3-nemotron-super-49b-v1", TOOLS_REASONING),
    ("nvidia/llama-3.1-nemotron-nano-8b-v1", TOOLS),
    ("nvidia/nemotron-nano-12b-v2-vl", TOOLS_IMAGE_DOCUMENT),
    (
        "nvidia/llama-3.1-nemotron-nano-vl-8b-v1",
        TOOLS_IMAGE_DOCUMENT,
    ),
    // ============ OpenAI OSS Series ============
    ("openai/gpt-oss-120b", TOOLS_REASONING),
    ("openai/gpt-oss-20b", TOOLS),
    // ============ InternLM Series ============
    (
        "internlm/intern-s2-preview",
        TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING,
    ),
    (
        "internlm/intern-s1-pro",
        TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING,
    ),
    ("internlm/intern-s1", TOOLS_IMAGE_DOCUMENT_VIDEO),
    // ============ Xiaomi MiMo Series ============
    ("xiaomimimo/mimo-v2.5-pro", TOOLS_REASONING),
    ("xiaomimimo/mimo-v2.5", TOOLS_REASONING),
    ("xiaomimimo/mimo-v2-flash", TOOLS_REASONING),
    // ============ OpenBMB MiniCPM Series ============
    ("openbmb/minicpm-v-4.6", TOOLS_IMAGE_DOCUMENT_VIDEO),
    (
        "openbmb/minicpm-v-4.6-thinking",
        TOOLS_IMAGE_DOCUMENT_VIDEO_REASONING,
    ),
    (
        "openbmb/minicpm-o-4.5",
        TOOLS_MULTIMODAL_REASONING_AUDIO_OUTPUT,
    ),
    // ============ Tencent Hunyuan Series ============
    ("tencent/hy3-preview", TOOLS_REASONING),
    // ============ AIDC-AI Ovis Series ============
    ("aidc-ai/ovis2.6-80b-a3b", TOOLS_IMAGE_DOCUMENT),
    // ============ inclusionAI Ling Series ============
    ("inclusionai/ling-2.6-1t", TOOLS_REASONING),
    ("inclusionai/ling-2.6-flash", TOOLS),
    // ============ Poolside Laguna Series ============
    ("poolside/laguna-xs.2", TOOLS),
    // ============ ByteDance Seed Series ============
    ("bytedance-seed/seed1.5-vl", TOOLS_IMAGE_DOCUMENT_VIDEO),
    // ============ Meta Llama 3.2 Text Instruct ============
    ("meta-llama/llama-3.2-1b-instruct", TOOLS),
    ("meta-llama/llama-3.2-3b-instruct", TOOLS),
    // ============ Google Gemma 3 Small ============
    ("google/gemma-3-270m", TEXT_ONLY),
    // ============ Zed Industries ============
    ("zed-industries/zeta-2.1", TOOLS),
    // ============ StepFun Step Series ============
    ("stepfun-ai/step-3.7-flash", TOOLS_IMAGE_DOCUMENT_REASONING),
];

static EXACT_MAP: LazyLock<HashMap<String, ModelCapabilities>> = LazyLock::new(|| {
    OSS_MODEL_CAPABILITIES
        .iter()
        .map(|(key, caps)| (key.to_lowercase(), *caps))
        .collect()
});

static NAME_MAP: LazyLock<HashMap<String, ModelCapabilities>> = LazyLock::new(|| {
    let mut map = HashMap::new();
    for (key, caps) in OSS_MODEL_CAPABILITIES {
        let name = key.rsplit('/').next().unwrap_or(key).to_lowercase();
        map.entry(name).or_insert(*caps);
    }
    map
});

/// Look up capabilities for an open-source model.
///
/// Matching is done case-insensitively and handles both full model IDs
/// (e.g., "Qwen/Qwen3.5-27B-Instruct") and bare model names (e.g., "qwen3.5-27b").
///
/// Returns `None` if the model is not in the registry.
pub fn get_oss_capabilities(model_id: &str) -> Option<ModelCapabilities> {
    let normalized = model_id.to_lowercase();

    // Try exact match first (O(1) via HashMap)
    if let Some(caps) = EXACT_MAP.get(&normalized) {
        return Some(*caps);
    }

    // Try matching just the model name part (after last /) (O(1) via HashMap)
    let model_name = normalized.rsplit('/').next().unwrap_or(&normalized);
    if let Some(caps) = NAME_MAP.get(model_name) {
        return Some(*caps);
    }

    // Try partial match (model name contains the key) — linear scan fallback
    for (key, caps) in OSS_MODEL_CAPABILITIES {
        let key_name = key.rsplit('/').next().unwrap_or(key);
        if model_name.contains(&key_name.to_lowercase())
            || key_name.to_lowercase().contains(model_name)
        {
            return Some(*caps);
        }
    }

    None
}

/// Get capabilities with fallback defaults for unknown models.
///
/// If the model is not in the registry, returns a conservative default
/// assuming basic capabilities (tool calling enabled, no vision/reasoning).
pub fn get_oss_capabilities_or_default(model_id: &str) -> ModelCapabilities {
    get_oss_capabilities(model_id).unwrap_or(ModelCapabilities {
        tool_calling: true,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_match() {
        let caps = get_oss_capabilities("qwen/qwen3.5-27b-instruct");
        assert!(caps.is_some());
        assert!(caps.unwrap().tool_calling);
    }

    #[test]
    fn test_bare_model_name() {
        let caps = get_oss_capabilities("qwen3.5-27b");
        assert!(caps.is_some());
    }

    #[test]
    fn test_case_insensitive() {
        let caps = get_oss_capabilities("QWEN/QWEN3.5-27B-INSTRUCT");
        assert!(caps.is_some());
    }

    #[test]
    fn test_unknown_model() {
        let caps = get_oss_capabilities("unknown/model-xyz");
        assert!(caps.is_none());
    }

    #[test]
    fn test_default_for_unknown() {
        let caps = get_oss_capabilities_or_default("unknown/model-xyz");
        assert!(caps.tool_calling);
        assert!(!caps.images);
    }

    #[test]
    fn test_vision_model() {
        let caps = get_oss_capabilities("qwen/qwen2.5-vl-7b-instruct").unwrap();
        assert!(caps.images);
        assert!(caps.video);
    }

    #[test]
    fn test_reasoning_model() {
        let caps = get_oss_capabilities("deepseek-ai/deepseek-v3").unwrap();
        assert!(caps.reasoning);
    }
}
