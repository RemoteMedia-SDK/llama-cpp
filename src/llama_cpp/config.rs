//! Configuration types for llama.cpp nodes.
//!
//! Plugin-side port: `schemars::JsonSchema` derives dropped because the
//! plugin doesn't surface schemas at the FFI boundary. `crate::nodes::tool_spec`
//! → `crate::tool_spec` (inlined).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tool_spec::ToolSpec;

// ---------------------------------------------------------------------------
// Shared backend config
// ---------------------------------------------------------------------------

/// GPU offload strategy for the llama.cpp backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuOffload {
    /// Run entirely on CPU.
    None,
    /// Offload all possible layers to GPU.
    All,
    /// Offload a specific number of layers (0 = CPU only).
    Layers(u16),
}

impl Default for GpuOffload {
    fn default() -> Self {
        Self::None
    }
}

/// llama.cpp backend initialization settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaBackendConfig {
    /// Whether to enable NUMA-aware memory allocation.
    pub numa: bool,
    /// GPU offload strategy.
    pub gpu_offload: GpuOffload,
    /// Flash Attention 2 (reduces memory, may change outputs slightly).
    pub flash_attention: bool,
    /// Number of threads for computation. `0` = auto (all cores).
    pub threads: Option<u32>,
    /// Number of threads for the background I/O thread. `0` = auto.
    pub threads_batch: Option<u32>,
    /// Keep the model (and the mmproj) on this CUDA device instead of
    /// splitting layers across every visible GPU. `None` = llama.cpp's
    /// default split.
    pub main_gpu: Option<i32>,
}

impl Default for LlamaBackendConfig {
    fn default() -> Self {
        Self {
            numa: false,
            gpu_offload: GpuOffload::default(),
            flash_attention: false,
            threads: None,
            threads_batch: None,
            main_gpu: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Generation config
// ---------------------------------------------------------------------------

/// Configuration for `LlamaCppGenerationNode`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaCppGenerationConfig {
    /// Path to a GGUF model file (local path or HuggingFace-style repo).
    pub model_path: String,
    /// Backend settings.
    pub backend: LlamaBackendConfig,
    /// Context size (max tokens the model can attend to).
    #[serde(alias = "n_ctx")]
    pub context_size: u32,
    /// Batch size for decoding.
    #[serde(alias = "n_batch")]
    pub batch_size: u32,
    /// Maximum tokens to generate.
    #[serde(alias = "max_tokens")]
    pub max_tokens: u32,
    /// Sampling temperature (0.0 = greedy, 1.0 = max randomness).
    pub temperature: f32,
    /// Top-p nucleus sampling cutoff.
    #[serde(alias = "top_p")]
    pub top_p: f32,
    /// Top-k sampling cutoff (0 = disabled).
    #[serde(alias = "top_k")]
    pub top_k: u32,
    /// Min-p sampling cutoff (0.0 = disabled).
    #[serde(alias = "min_p")]
    pub min_p: f32,
    /// Repeat penalty (1.0 = disabled).
    #[serde(alias = "repeat_penalty")]
    pub repeat_penalty: f32,
    /// System prompt prepended to every generation request.
    #[serde(alias = "system_prompt")]
    pub system_prompt: Option<String>,
    /// Random seed for sampling (0 = random seed each time).
    pub seed: u64,
    /// Optional activation-tap configuration.
    #[serde(default)]
    pub activation_tap: Option<LlamaCppActivationTapConfig>,

    /// Additional user-defined tools. The built-in `say` and `show`
    /// tools are always advertised to the model.
    #[serde(default, alias = "tools")]
    pub tools: Vec<ToolSpec>,

    /// If `Some`, only tools with names in this list are advertised to
    /// the model.
    #[serde(default)]
    pub active_tools: Option<Vec<String>>,

    /// Forwarded as the `tool_choice` Jinja kwarg.
    #[serde(default)]
    pub tool_choice: Option<Value>,

    /// Multimodal projector GGUF (audio encoder + speech decoder), e.g.
    /// `mmproj-LFM3-Audio-2B-Q8_0.gguf`. Required for `RuntimeData::Audio`
    /// input and for every `response_mode` other than `text`.
    #[serde(alias = "mmproj")]
    pub mmproj_path: Option<String>,

    /// How replies are produced. See [`ResponseMode`].
    pub response_mode: ResponseMode,

    /// Audio-frame temperature for spoken output; `None` keeps the model
    /// default stored in the GGUF (LFM3-Audio: 1.0).
    pub audio_temperature: Option<f32>,

    /// Cap on generation steps (text tokens + audio frames) for a spoken
    /// reply. `max_tokens` still caps text-only replies.
    pub max_audio_steps: u32,

    /// `tts` mode: language code for the model's "tts" template
    /// (e.g. `en`, `en-gb`, `fr`). Default `en`.
    pub tts_language: Option<String>,

    /// `tts` mode: voice for the model's "tts" template (`female` | `male`).
    pub tts_voice: Option<String>,

    /// `live_asr` mode: audio per encoder call in ms (`None` = the model's
    /// own chunking; LFM3-Audio live ASR uses 0.96 s chunks regardless).
    pub stream_step_ms: Option<u32>,

    /// Sessions whose conversation stays cached (one KV sequence each).
    /// The context holds `context_size` tokens per session; the least
    /// recently used session is evicted (its history is kept and re-decoded
    /// on its next turn).
    pub max_sessions: u32,

    /// How `RuntimeData::Audio` forms a user turn. See [`AudioTurns`].
    pub audio_turns: AudioTurns,

    /// Barge-in: a spoken reply interrupted after less than this much heard
    /// audio is rolled back entirely; longer ones are kept up to what was
    /// heard.
    pub barge_in_keep_min_ms: u64,

    /// Barge-in: spacing of the rollback points taken while a reply is
    /// spoken, i.e. the granularity of "what was heard".
    pub barge_in_checkpoint_ms: u64,

    /// Time from the node emitting speech to the listener hearing it (lip
    /// sync, rendering, encoding, network). When set, a spoken reply's
    /// `<|text_end|>` is held until its audio has played out — so a turn
    /// coordinator stays in its speaking phase (and treats user speech as
    /// barge-in) until then — and barge-in "heard" estimates subtract it.
    pub playout_latency_ms: Option<u64>,

    /// Hold a reply's output this long after its turn ends before emitting
    /// any of it. The reply is generated meanwhile, so it is ready when the
    /// hold ends; a call cancelled during the hold (the user went on
    /// speaking after a pause) emits nothing. With `vad_gate` such a turn
    /// is reopened and continues.
    pub release_hold_ms: Option<u64>,

    /// `audio_turns: "stream"` driven by a VAD's events. See [`VadGate`].
    pub vad_gate: Option<VadGate>,
}

/// Streamed user turns delimited by a voice-activity detector's events
/// (`{"is_speech_start": .., "is_speech_end": ..}`, as `SileroVADNode`
/// emits before each audio chunk), on the same input as the audio: frames
/// between a speech start and end are the user's turn, a speech end
/// produces the reply. Frames outside speech are kept as pre-roll.
///
/// A speech start shortly after a turn whose reply the resulting barge-in
/// rolls back (less heard than `barge_in_keep_min_ms`) reopens that turn:
/// its audio is carried into the new one, so a pause mid-sentence costs no
/// re-read of the sentence, and with `release_hold_ms` (and the playout
/// latency) a short pause no audible false start either.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VadGate {
    /// Audio before a speech start that is put at the start of the turn.
    pub preroll_ms: u64,
    /// A speech start this soon after a turn's end, with the reply to be
    /// rolled back, reopens the turn.
    pub reopen_ms: u64,
    /// A turn with less speech than this is dropped (noise).
    pub min_speech_ms: u64,
}

impl Default for VadGate {
    fn default() -> Self {
        Self { preroll_ms: 300, reopen_ms: 3000, min_speech_ms: 300 }
    }
}

/// How audio input forms user turns (chat / speech response modes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioTurns {
    /// Each `Audio` envelope is one complete utterance (default).
    #[default]
    Clip,
    /// `Audio` envelopes are frames of the user's turn, encoded and decoded
    /// as they arrive; `{"kind": "audio_stream_end"}` ends the turn and
    /// produces the reply.
    Stream,
}

/// How `LlamaCppGenerationNode` produces a reply.
///
/// Every mode except `text` needs an audio-generation mmproj
/// (`mmproj_path`); spoken output is streamed downstream as mono
/// `RuntimeData::Audio` at the decoder's sample rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseMode {
    /// Text only (default). With an audio mmproj loaded, the model is kept
    /// from switching into audio.
    #[default]
    Text,
    /// Voice chat: interleaved text and speech. The text is the transcript
    /// of what is spoken.
    Mixed,
    /// Speech only.
    Audio,
    /// The model decides between text and speech per turn.
    Auto,
    /// Text-to-speech: speak the input text verbatim through the model's
    /// "tts" chat template (`tts_language`, `tts_voice`). No chat history.
    Tts,
    /// Streaming transcription: `RuntimeData::Audio` frames of any size are
    /// fed to the encoder as they arrive and the transcript streams out as
    /// text deltas, plus an `asr_final` JSON event after each
    /// `audio_stream_flush` / `audio_stream_end` control. Needs an mmproj
    /// with audio-stream support (LFM3-Audio). One live stream per node.
    LiveAsr,
}

impl ResponseMode {
    /// Produces speech (needs the mmproj's audio-generation pipeline and a
    /// context with embeddings).
    pub fn speaks(self) -> bool {
        matches!(self, Self::Mixed | Self::Audio | Self::Auto | Self::Tts)
    }

    /// Needs `mmproj_path`.
    pub fn needs_mmproj(self) -> bool {
        !matches!(self, Self::Text)
    }
}

/// Configuration for the activation-tap side-channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaCppActivationTapConfig {
    /// Layer index whose `l_out-{layer}` output tensor is captured.
    pub layer: u32,
    /// Cadence: capture and emit one envelope every N generated
    /// response tokens. `0` = input-only mode.
    pub every_n_tokens: u32,
}

impl Default for LlamaCppActivationTapConfig {
    fn default() -> Self {
        Self {
            layer: 15,
            every_n_tokens: 32,
        }
    }
}

impl Default for LlamaCppGenerationConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            backend: LlamaBackendConfig::default(),
            context_size: 4096,
            batch_size: 512,
            max_tokens: 256,
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.0,
            repeat_penalty: 1.1,
            system_prompt: None,
            seed: 0,
            activation_tap: None,
            tools: Vec::new(),
            active_tools: None,
            tool_choice: None,
            mmproj_path: None,
            response_mode: ResponseMode::Text,
            audio_temperature: None,
            max_audio_steps: 2048,
            tts_language: None,
            tts_voice: None,
            stream_step_ms: None,
            max_sessions: 4,
            audio_turns: AudioTurns::Clip,
            barge_in_keep_min_ms: 2000,
            barge_in_checkpoint_ms: 1000,
            playout_latency_ms: None,
            release_hold_ms: None,
            vad_gate: None,
        }
    }
}

impl LlamaCppGenerationConfig {
    /// Validate configuration.
    pub fn validate(&self) -> Result<(), String> {
        if self.model_path.is_empty() {
            return Err("model_path must not be empty".to_string());
        }
        if self.context_size == 0 {
            return Err("context_size must be > 0".to_string());
        }
        if self.batch_size == 0 {
            return Err("batch_size must be > 0".to_string());
        }
        if self.temperature < 0.0 {
            return Err("temperature must be >= 0".to_string());
        }
        if self.response_mode.needs_mmproj() && self.mmproj_path.as_deref().unwrap_or("").is_empty() {
            return Err(format!(
                "response_mode {:?} needs mmproj_path (an audio projector)",
                self.response_mode
            ));
        }
        if self.response_mode != ResponseMode::Text && self.activation_tap.is_some() {
            return Err("activation_tap is only supported with response_mode \"text\"".to_string());
        }
        if self.audio_temperature.is_some_and(|t| t < 0.0) {
            return Err("audio_temperature must be >= 0".to_string());
        }
        if self.max_audio_steps == 0 {
            return Err("max_audio_steps must be > 0".to_string());
        }
        if self.max_sessions == 0 {
            return Err("max_sessions must be > 0".to_string());
        }
        if self.barge_in_checkpoint_ms == 0 {
            return Err("barge_in_checkpoint_ms must be > 0".to_string());
        }
        if self.audio_turns == AudioTurns::Stream {
            if self.mmproj_path.as_deref().unwrap_or("").is_empty() {
                return Err("audio_turns \"stream\" needs mmproj_path".to_string());
            }
            if matches!(self.response_mode, ResponseMode::LiveAsr | ResponseMode::Tts) {
                return Err(format!(
                    "audio_turns \"stream\" applies to chat turns, not response_mode {:?}",
                    self.response_mode
                ));
            }
        }
        if self.vad_gate.is_some() && self.audio_turns != AudioTurns::Stream {
            return Err("vad_gate needs audio_turns \"stream\"".to_string());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Embedding config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaCppEmbeddingConfig {
    pub model_path: String,
    pub backend: LlamaBackendConfig,
    #[serde(alias = "n_ctx")]
    pub context_size: u32,
    #[serde(alias = "n_batch")]
    pub batch_size: u32,
    pub pooling: EmbeddingPooling,
    #[serde(alias = "normalize")]
    pub l2_normalize: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingPooling {
    Mean,
    LastToken,
    FirstToken,
    Cls,
}

impl Default for EmbeddingPooling {
    fn default() -> Self {
        Self::Mean
    }
}

impl Default for LlamaCppEmbeddingConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            backend: LlamaBackendConfig::default(),
            context_size: 512,
            batch_size: 256,
            pooling: EmbeddingPooling::Mean,
            l2_normalize: true,
        }
    }
}

impl LlamaCppEmbeddingConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.model_path.is_empty() {
            return Err("model_path must not be empty".to_string());
        }
        if self.context_size == 0 {
            return Err("context_size must be > 0".to_string());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Activation config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaCppActivationConfig {
    pub model_path: String,
    pub backend: LlamaBackendConfig,
    #[serde(alias = "n_ctx")]
    pub context_size: u32,
    #[serde(alias = "n_batch")]
    pub batch_size: u32,
    pub layers: Vec<usize>,
    pub pooling: ActivationPooling,
    pub normalize: bool,
    #[serde(alias = "system_prompt")]
    pub system_prompt: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationPooling {
    Mean,
    LastToken,
    FirstToken,
}

impl Default for ActivationPooling {
    fn default() -> Self {
        Self::LastToken
    }
}

impl Default for LlamaCppActivationConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            backend: LlamaBackendConfig::default(),
            context_size: 4096,
            batch_size: 512,
            layers: vec![21],
            pooling: ActivationPooling::LastToken,
            normalize: true,
            system_prompt: None,
        }
    }
}

impl LlamaCppActivationConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.model_path.is_empty() {
            return Err("model_path must not be empty".to_string());
        }
        if self.layers.is_empty() {
            return Err("layers must contain at least one layer index".to_string());
        }
        if self.context_size == 0 {
            return Err("context_size must be > 0".to_string());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Steering config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaCppSteerVector {
    pub label: String,
    #[serde(default = "default_zero")]
    pub coefficient: f32,
}

fn default_zero() -> f32 {
    0.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaCppSteerConfig {
    pub model_path: String,
    pub backend: LlamaBackendConfig,
    #[serde(alias = "n_ctx")]
    pub context_size: u32,
    #[serde(alias = "n_batch")]
    pub batch_size: u32,
    pub layer: usize,
    #[serde(alias = "layer_norm")]
    pub layer_norm_value: f32,
    pub vectors: Vec<LlamaCppSteerVector>,
    #[serde(alias = "max_coefficient")]
    pub max_coefficient: f32,
    pub generation: LlamaCppGenerationConfig,
    #[serde(alias = "system_prompt")]
    pub system_prompt: Option<String>,
}

impl Default for LlamaCppSteerConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            backend: LlamaBackendConfig::default(),
            context_size: 4096,
            batch_size: 512,
            layer: 21,
            layer_norm_value: 14.7,
            vectors: Vec::new(),
            max_coefficient: 1.0,
            generation: LlamaCppGenerationConfig::default(),
            system_prompt: None,
        }
    }
}

impl LlamaCppSteerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.model_path.is_empty() {
            return Err("model_path must not be empty".to_string());
        }
        if self.vectors.is_empty() {
            return Err("at least one steering vector must be configured".to_string());
        }
        if self.layer_norm_value <= 0.0 {
            return Err("layer_norm_value must be > 0".to_string());
        }
        if self.max_coefficient <= 0.0 {
            return Err("max_coefficient must be > 0".to_string());
        }
        Ok(())
    }
}
