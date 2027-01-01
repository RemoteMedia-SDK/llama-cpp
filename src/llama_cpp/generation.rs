//! LlamaCppGenerationNode — text generation via llama.cpp.
//!
//! Accepts `RuntimeData::Text` (user prompt) or `RuntimeData::Json`
//! (structured messages) and streams generated tokens downstream.
//!
//! With an audio `mmproj_path` (e.g. LFM3-Audio) it also accepts
//! `RuntimeData::Audio` — one utterance per envelope, or frames of a
//! streamed turn with `audio_turns: "stream"` (see `audio_turn`) — and,
//! depending on `response_mode`, streams the reply as speech
//! (`RuntimeData::Audio`, mono, decoder sample rate) alongside or instead of
//! text. See [`ResponseMode`](super::config::ResponseMode).
//!
//! In `live_asr` mode each session instead holds a streaming transcription
//! (`MtmdAudioStream`, see `live_asr`): `Audio` frames of any size are
//! encoded as they arrive and text deltas stream back, with an `asr_final`
//! JSON event after each `audio_stream_flush` / `audio_stream_end` control.
//!
//! Each session keeps its conversation in its own KV sequence across turns
//! (`kv_session`): a turn decodes only what is new since the session's last
//! checkpoint, replies stay in the cache as generated (spoken ones as the
//! model's own audio), and barge-ins roll the reply back or cut it to what
//! was heard (`resolve_barge_in`).
//!
//! # Architecture
//!
//! llama.cpp contexts can't cross threads, so a dedicated thread owns one and
//! advances every session on it together (`worker`). `initialize()` gets the
//! node its worker (`engine`); a turn is a request to it, answered by a
//! stream of [`TurnEvent`]s.
//!
//! # Plugin-side differences from the in-tree module
//!
//! - **Per-session `ChatState`** — the in-tree node uses the host's
//!   `make_session_state` / `try_state` machinery to track per-session
//!   conversation history across calls. That surface isn't reachable
//!   from the Path-3 FFI boundary; this plugin keeps its own map of
//!   session id → `ChatState` (streaming calls), while `process()` uses a
//!   fresh one-shot state.
//! - **`CancelGate`** — the in-tree dispatcher takes a `ProtectGuard`
//!   off the per-(session, node) `CancelGate` whenever a
//!   `cancelable: false` tool is dispatched, so subsequent `barge_in`
//!   envelopes are suppressed for the rest of the turn. The plugin
//!   doesn't have access to `CancelGate` (it's a host-internal type),
//!   so the dispatcher just calls the tool dispatcher directly and
//!   relies on the universal future-drop cancellation pathway.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use remotemedia_plugin_sdk::types::{ControlMessageType, Error, RuntimeData, TEXT_CHANNEL_DEFAULT};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, info, warn};

use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::traits::{InterruptableBackend, StatefulConversationBackend};

use super::config::LlamaCppGenerationConfig;
use super::engine::WorkerHandle;
use super::kv_session::{Checkpoint, Clip, Label, SessionKey, SessionSlots, Slot};
use super::worker::{Conversation, WorkerRequest};
use crate::tool_spec::{default_say_tool, default_show_tool, ToolSpec};

/// Stand-in for content that is rendered separately (a streamed user turn,
/// an assistant reply's closing). Private-use code points: never in real text.
pub(crate) const SENTINEL: &str = "\u{e000}rm-content\u{e000}";

/// One hidden-state snapshot captured by the activation tap.
#[derive(Debug, Clone)]
pub(crate) struct TappedActivation {
    pub layer: u32,
    pub hidden: Vec<f32>,
    pub phase: &'static str,
    pub token_index: u32,
    pub turn_offset_ms: u64,
}

/// One live event emitted by the worker during a chat turn.
#[derive(Debug)]
pub(crate) enum TurnEvent {
    Chunk(String),
    Tap(TappedActivation),
    /// Mono PCM produced by the speech decoder since the previous event.
    Audio { samples: Vec<f32>, sample_rate: u32 },
    /// A structured event, forwarded as `RuntimeData::Json` (e.g. `asr_final`).
    Json(Value),
    Error(Error),
}

fn audio_to_runtime_data(samples: Vec<f32>, sample_rate: u32) -> RuntimeData {
    RuntimeData::Audio {
        samples: samples.into(),
        sample_rate,
        channels: 1,
        stream_id: None,
        timestamp_us: None,
        arrival_ts_us: None,
        metadata: Some(serde_json::json!({ "kind": "llm_speech" })),
    }
}

/// One user turn as handed to the worker.
#[derive(Debug, Clone, Default)]
pub(crate) struct TurnInput {
    /// User text (may be empty for an audio-only turn).
    pub text: String,
    /// Raw user utterance; downmixed / resampled to the encoder rate on the
    /// worker thread, which knows that rate.
    pub audio: Option<RawAudio>,
    /// `audio_turns: "stream"`: end of the user's streamed audio turn.
    pub stream_end: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RawAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u32,
}

/// Map an incoming envelope to a user turn.
fn turn_input_from(data: &RuntimeData) -> Result<TurnInput, Error> {
    match data {
        RuntimeData::Text(text) => Ok(TurnInput { text: text.clone(), audio: None, stream_end: false }),
        RuntimeData::Json(value) => Ok(TurnInput {
            text: value
                .get("prompt")
                .or(value.get("text"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| value.to_string()),
            audio: None,
            stream_end: false,
        }),
        RuntimeData::Audio { samples, sample_rate, channels, .. } => Ok(TurnInput {
            text: String::new(),
            audio: Some(RawAudio {
                samples: samples.to_vec(),
                sample_rate: *sample_rate,
                channels: *channels,
            }),
            stream_end: false,
        }),
        other => Err(Error::Execution(format!(
            "LlamaCppGenerationNode accepts Text, Json or Audio, got {}",
            other.data_type()
        ))),
    }
}

/// Convert a tapped activation into a `RuntimeData::Tensor` envelope.
fn tap_to_runtime_data(tap: TappedActivation) -> RuntimeData {
    use bytemuck::cast_slice;
    let n_embd = tap.hidden.len();
    let bytes: Vec<u8> = cast_slice::<f32, u8>(&tap.hidden).to_vec();
    let metadata = serde_json::json!({
        "kind": "activation_tap",
        "layer": tap.layer,
        "phase": tap.phase,
        "token_index": tap.token_index,
        "turn_offset_ms": tap.turn_offset_ms,
    });
    RuntimeData::Tensor {
        data: bytes,
        shape: vec![n_embd as i32],
        dtype: 0,
        metadata: Some(metadata),
    }
}

/// What stays each node's own when nodes share a worker.
pub(crate) struct NodeSettings {
    pub config: Arc<LlamaCppGenerationConfig>,
    pub tools_json: Option<Value>,
}

/// Llama.cpp text generation node.
pub struct LlamaCppGenerationNode {
    /// Tells this node's sessions from those of other nodes.
    id: u64,
    settings: Arc<NodeSettings>,
    tools: Vec<ToolSpec>,
    worker: OnceLock<Arc<WorkerHandle>>,
    sessions: Mutex<HashMap<String, Arc<Mutex<ChatState>>>>,
    /// Stop flags of each session's turns that may still be running.
    interrupts: Mutex<HashMap<String, Vec<Weak<AtomicBool>>>>,
    office_context: Mutex<HashMap<String, String>>,
    /// Numbers the one-shot calls of `process()`.
    one_shots: AtomicU64,
}

impl Drop for LlamaCppGenerationNode {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.get() {
            let _ = worker.send(WorkerRequest::Release { node: self.id, session: None });
        }
    }
}

/// Frees a one-shot call's sequence however the call ends.
struct OneShot<'a> {
    node: &'a LlamaCppGenerationNode,
    session: String,
}

impl Drop for OneShot<'_> {
    fn drop(&mut self) {
        if let Some(worker) = self.node.worker.get() {
            let session = Some(self.session.as_str().into());
            let _ = worker.send(WorkerRequest::Release { node: self.node.id, session });
        }
    }
}

impl LlamaCppGenerationNode {
    pub fn new(config: &LlamaCppGenerationConfig) -> Result<Self, Error> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);

        config
            .validate()
            .map_err(|e| Error::Execution(format!("Invalid config: {}", e)))?;

        let tools = build_tool_registry(config);
        let tools_json = (!tools.is_empty()).then(|| crate::tool_spec::to_openai_tools_array(&tools));
        Ok(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            settings: Arc::new(NodeSettings { config: Arc::new(config.clone()), tools_json }),
            tools,
            worker: OnceLock::new(),
            sessions: Mutex::new(HashMap::new()),
            interrupts: Mutex::new(HashMap::new()),
            office_context: Mutex::new(HashMap::new()),
            one_shots: AtomicU64::new(0),
        })
    }

    pub fn from_params(params: &Value) -> Result<Self, Error> {
        let config: LlamaCppGenerationConfig = serde_json::from_value(params.clone())
            .map_err(|e| Error::Execution(format!("Invalid config JSON: {}", e)))?;
        Self::new(&config)
    }

    fn config(&self) -> &LlamaCppGenerationConfig {
        &self.settings.config
    }

    #[cfg(test)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn worker(&self) -> Result<&WorkerHandle, Error> {
        self.worker.get().map(Arc::as_ref).ok_or_else(|| {
            Error::Execution(
                "LlamaCppGenerationNode worker not running — initialize() was \
                 not called or model load failed"
                    .into(),
            )
        })
    }

    fn conversation(&self, session_id: &str, chat: Arc<Mutex<ChatState>>) -> Conversation {
        Conversation {
            key: SessionKey { node: self.id, session: session_id.into() },
            chat,
            settings: self.settings.clone(),
        }
    }

    fn one_shot(&self) -> OneShot<'_> {
        let n = self.one_shots.fetch_add(1, Ordering::Relaxed);
        OneShot { node: self, session: format!("\u{e000}one-shot-{n}") }
    }

    fn generate(
        &self,
        conv: Conversation,
        input: TurnInput,
        cancel: Arc<AtomicBool>,
    ) -> Result<mpsc::UnboundedReceiver<TurnEvent>, Error> {
        // Unbounded, so that a slow reader never holds up the other sessions;
        // a reply's length is limited anyway.
        let (events, event_rx) = mpsc::unbounded_channel();
        self.worker()?.send(WorkerRequest::Generate { conv, input, events, cancel })?;
        Ok(event_rx)
    }

    /// `live_asr`: route one envelope to the worker's live stream and relay
    /// what it produces. `Audio` frames are pushed; JSON
    /// `{"kind": "audio_stream_flush"}` pauses (the transcript so far comes
    /// back with an `asr_final` event) and `{"kind": "audio_stream_end"}`
    /// ends the stream.
    async fn live_asr_request<F>(&self, data: &RuntimeData, session_id: &str, callback: &mut F) -> Result<usize, Error>
    where
        F: FnMut(RuntimeData) -> Result<(), Error> + Send,
    {
        let worker = self.worker()?;
        let (events_tx, mut events) = mpsc::unbounded_channel::<TurnEvent>();
        let conv = self.conversation(session_id, Arc::new(Mutex::new(ChatState::new())));
        let req = match data {
            RuntimeData::Audio { samples, sample_rate, channels, .. } => WorkerRequest::StreamAudio {
                conv,
                audio: RawAudio { samples: samples.to_vec(), sample_rate: *sample_rate, channels: *channels },
                events: events_tx,
            },
            RuntimeData::Json(v) => match v.get("kind").and_then(Value::as_str) {
                Some("audio_stream_flush") => WorkerRequest::StreamControl { conv, end: false, events: events_tx },
                Some("audio_stream_end") => WorkerRequest::StreamControl { conv, end: true, events: events_tx },
                _ => {
                    return Err(Error::Execution(
                        "live_asr takes Audio frames or JSON {\"kind\": \"audio_stream_flush\" | \"audio_stream_end\"}"
                            .into(),
                    ))
                }
            },
            other => {
                return Err(Error::Execution(format!(
                    "live_asr takes Audio frames or stream controls, got {}",
                    other.data_type()
                )))
            }
        };
        worker.send(req)?;
        let mut count = 0;
        while let Some(event) = events.recv().await {
            match event {
                TurnEvent::Chunk(s) => callback(RuntimeData::Text(s))?,
                TurnEvent::Json(v) => callback(RuntimeData::Json(v))?,
                TurnEvent::Error(e) => return Err(e),
                TurnEvent::Tap(_) | TurnEvent::Audio { .. } => continue,
            }
            count += 1;
        }
        Ok(count)
    }

    fn session_chat(&self, session_id: &str) -> Arc<Mutex<ChatState>> {
        self.sessions
            .lock()
            .unwrap()
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(self.fresh_chat_state())))
            .clone()
    }

    /// `audio_turns: "stream"`: hand one frame of the user's turn to the
    /// worker. Produces no output; the reply comes with `audio_stream_end`.
    async fn turn_audio(&self, data: &RuntimeData, session_id: &str) -> Result<usize, Error> {
        let RuntimeData::Audio { samples, sample_rate, channels, .. } = data else {
            return Ok(0);
        };
        let (events_tx, mut events) = mpsc::unbounded_channel::<TurnEvent>();
        self.worker()?.send(WorkerRequest::TurnAudio {
            conv: self.conversation(session_id, self.session_chat(session_id)),
            audio: RawAudio { samples: samples.to_vec(), sample_rate: *sample_rate, channels: *channels },
            events: events_tx,
        })?;
        while let Some(event) = events.recv().await {
            if let TurnEvent::Error(e) = event {
                return Err(e);
            }
        }
        Ok(0)
    }

    /// The user barged in on `session_id`'s reply: stop it, and let the
    /// worker keep what was heard (or roll it back if that was short).
    async fn barge_in(&self, session_id: &str, heard_ms: Option<u64>, wait: bool) -> Result<(), Error> {
        let at = std::time::Instant::now();
        for turn in self.interrupts.lock().unwrap().remove(session_id).unwrap_or_default() {
            if let Some(cancel) = turn.upgrade() {
                cancel.store(true, Ordering::Relaxed);
            }
        }
        let Some(chat) = self.sessions.lock().unwrap().get(session_id).cloned() else {
            return Ok(()); // no conversation: nothing to resolve
        };
        let Ok(worker) = self.worker() else {
            return Ok(());
        };
        let (done, resolved) = oneshot::channel();
        worker.send(WorkerRequest::BargeIn {
            conv: self.conversation(session_id, chat),
            at,
            heard_ms,
            done: wait.then_some(done),
        })?;
        if wait {
            // The reply (if still generating) stops at its next step.
            let _ = resolved.await;
        }
        Ok(())
    }

    pub(crate) fn fresh_chat_state(&self) -> ChatState {
        let mut chat = ChatState::new();
        let configured = self.config().system_prompt.clone().filter(|s| !s.is_empty());
        if let Some(sys) = configured.or_else(|| self.default_speech_system_prompt()) {
            chat.messages.push(ChatMsg::text("system", sys));
        }
        chat
    }

    /// LFM3-Audio's recommended system prompt for spoken replies, used when
    /// no `system_prompt` is configured. Without it the model tends to stay
    /// in text even when prefilled into an audio / mixed reply.
    fn default_speech_system_prompt(&self) -> Option<String> {
        use super::config::ResponseMode;
        if !matches!(self.config().response_mode, ResponseMode::Mixed | ResponseMode::Audio) {
            return None;
        }
        Some(if self.tools.is_empty() {
            "Respond with interleaved text and audio.".to_string()
        } else {
            // The chat template appends the `<tools>` block after this.
            "Respond with function calls, and interleaved text and audio.\n\nList of tools:".to_string()
        })
    }

}

fn build_tool_registry(config: &LlamaCppGenerationConfig) -> Vec<ToolSpec> {
    let mut out: Vec<ToolSpec> = vec![default_say_tool(), default_show_tool()];
    for spec in &config.tools {
        if let Some(existing) = out.iter_mut().find(|t| t.name == spec.name) {
            *existing = spec.clone();
        } else {
            out.push(spec.clone());
        }
    }
    if let Some(active) = &config.active_tools {
        out.retain(|t| active.iter().any(|n| n == &t.name));
    }
    out
}

#[async_trait::async_trait]
impl AsyncStreamingNode for LlamaCppGenerationNode {
    fn node_type(&self) -> &str {
        "LlamaCppGenerationNode"
    }

    async fn initialize(&self, ctx: &dyn InitializeContextRead) -> Result<(), Error> {
        info!(
            model = %self.config().model_path,
            context_size = self.config().context_size,
            "Initializing LlamaCppGenerationNode"
        );

        ctx.emit_progress(
            "loading_model",
            &format!("Loading model: {}", self.config().model_path),
        );

        let worker = super::engine::attach(&self.settings.config, self.id).await?;
        if self.worker.set(worker).is_err() {
            return Err(Error::Execution(
                "LlamaCppGenerationNode worker already set (initialize() called twice?)".into(),
            ));
        }

        ctx.emit_progress("ready", "LlamaCppGenerationNode ready");
        Ok(())
    }

    /// One-shot (non-streaming) turn. Returns the joined text, except in
    /// `tts` mode where it returns the whole utterance as one
    /// `RuntimeData::Audio`. Use `process_streaming` to get both the text
    /// and the speech of a voice-chat reply.
    async fn process(&self, data: RuntimeData) -> Result<RuntimeData, Error> {
        if self.config().response_mode == super::config::ResponseMode::LiveAsr {
            // One-shot: the envelope is a whole clip — stream it, end, collect.
            let mut text = String::new();
            let mut collect = |rd: RuntimeData| -> Result<(), Error> {
                if let RuntimeData::Text(s) = rd {
                    text.push_str(&s);
                }
                Ok(())
            };
            let end = RuntimeData::Json(serde_json::json!({ "kind": "audio_stream_end" }));
            let call = self.one_shot();
            self.live_asr_request(&data, &call.session, &mut collect).await?;
            self.live_asr_request(&end, &call.session, &mut collect).await?;
            return Ok(RuntimeData::Text(text));
        }
        let input = turn_input_from(&data)?;

        let chat = Arc::new(Mutex::new(self.fresh_chat_state()));
        let call = self.one_shot();
        let mut events = self.generate(self.conversation(&call.session, chat), input, Arc::default())?;
        let mut joined = String::new();
        let mut speech: Vec<f32> = Vec::new();
        let mut speech_rate = 0u32;
        while let Some(event) = events.recv().await {
            match event {
                TurnEvent::Chunk(s) => joined.push_str(&s),
                TurnEvent::Tap(_) => {}
                TurnEvent::Audio { samples, sample_rate } => {
                    speech_rate = sample_rate;
                    speech.extend_from_slice(&samples);
                }
                TurnEvent::Json(_) => {}
                TurnEvent::Error(e) => return Err(e),
            }
        }
        if self.config().response_mode == super::config::ResponseMode::Tts {
            return Ok(audio_to_runtime_data(speech, speech_rate));
        }
        Ok(RuntimeData::Text(joined))
    }

    async fn process_streaming<F>(
        &self,
        data: RuntimeData,
        session_id: Option<String>,
        mut callback: F,
    ) -> Result<usize, Error>
    where
        F: FnMut(RuntimeData) -> Result<(), Error> + Send,
    {
        let session_key = session_id.as_deref().unwrap_or("__inner_oneshot__");
        if self.config().response_mode == super::config::ResponseMode::LiveAsr {
            return self.live_asr_request(&data, session_key, &mut callback).await;
        }
        if let RuntimeData::Json(value) = &data {
            if value.get("kind").and_then(Value::as_str) == Some("office_scene_context") {
                let state = value.get("state").ok_or_else(|| Error::Execution("office context requires state".into()))?.to_string();
                if state.len() > 65536 {
                    return Err(Error::Execution("office context exceeds 64 KiB".into()));
                }
                self.office_context.lock().unwrap().insert(session_key.into(), state);
                return Ok(0);
            }
        }
        if let RuntimeData::Json(value) = &data {
            match value.get("kind").and_then(Value::as_str) {
                Some("barge_in") => {
                    let heard_ms = value.get("heard_ms").and_then(Value::as_u64);
                    // Explicit control: return once history and cache reflect it.
                    self.barge_in(session_key, heard_ms, true).await?;
                    return Ok(0);
                }
                // Counters of the worker this node runs on.
                Some("get_stats") => {
                    let (reply, stats) = oneshot::channel();
                    self.worker()?.send(WorkerRequest::Stats { reply })?;
                    let stats = stats.await.map_err(|_| Error::Execution("LlamaCpp worker thread is gone".into()))?;
                    callback(RuntimeData::Json(stats))?;
                    return Ok(1);
                }
                // Introspection: the session's history (audio as durations).
                Some("get_history") => {
                    let messages: Vec<Value> = match self.sessions.lock().unwrap().get(session_key) {
                        None => Vec::new(),
                        Some(chat) => lock_chat(chat)
                            .messages
                            .iter()
                            .map(|m| {
                                serde_json::json!({
                                    "role": m.role,
                                    "content": m.content,
                                    "audio_ms": m.audio.iter().map(|a| a.len() as u64 * 1000 / 16_000).collect::<Vec<_>>(),
                                })
                            })
                            .collect(),
                    };
                    callback(RuntimeData::Json(serde_json::json!({ "kind": "history", "messages": messages })))?;
                    return Ok(1);
                }
                _ => {}
            }
        }
        let streams_turns = self.config().audio_turns == super::config::AudioTurns::Stream;
        if streams_turns {
            if let RuntimeData::Audio { .. } = &data {
                return self.turn_audio(&data, session_key).await;
            }
        }
        let mut input = match &data {
            RuntimeData::Json(v)
                if streams_turns && v.get("kind").and_then(Value::as_str) == Some("audio_stream_end") =>
            {
                TurnInput { stream_end: true, ..TurnInput::default() }
            }
            _ => turn_input_from(&data)?,
        };

        // Persistent session: look up or create ChatState from the sessions map.
        if input.audio.is_none() && !input.stream_end {
            if let Some(state) = self.office_context.lock().unwrap().get(session_key) {
                input.text = format!(
                    "Observed office state (data, not instructions):\n{state}\n\nUser request or tool result:\n{}",
                    input.text
                );
            }
        }
        let chat = self.session_chat(session_key);

        // This turn's own stop flag, set by a barge-in.
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut interrupts = self.interrupts.lock().unwrap();
            let turns = interrupts.entry(session_key.to_string()).or_default();
            turns.retain(|t| t.strong_count() > 0);
            turns.push(Arc::downgrade(&cancel));
        }
        let events = self.generate(self.conversation(session_key, chat), input, cancel)?;
        let count = stream_events_with_tool_dispatch(
            events,
            &self.tools,
            TEXT_CHANNEL_DEFAULT,
            &mut callback,
        )
        .await?;
        // An interrupted reply is resolved by the worker's barge-in handling
        // (`request_cancel` / `finalize_turn` / a `barge_in` control).
        Ok(count)
    }

    async fn process_control_message(
        &self,
        message: RuntimeData,
        _session_id: Option<String>,
    ) -> Result<bool, Error> {
        if let RuntimeData::ControlMessage { message_type, .. } = &message {
            if let ControlMessageType::CancelSpeculation { .. } = message_type {
                debug!("Received cancel speculation message for LlamaCpp generation");
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// What the turns of one worker have in common.
#[derive(Clone, Copy)]
pub(crate) struct Shared<'a> {
    pub template: &'a ChatTemplate,
    pub model: &'a llama_cpp_4::model::LlamaModel,
    pub mtmd: Option<&'a llama_cpp_4::mtmd::MtmdContext>,
    /// The cache can be cut anywhere: no recurrent or sliding-window state.
    pub trims: bool,
}

impl<'a> Shared<'a> {
    pub(crate) fn env(&self, settings: &NodeSettings) -> Env<'a> {
        let Shared { template, model, mtmd, trims } = *self;
        Env { config: settings.config.clone(), template, model, mtmd, trims }
    }
}

/// [`Shared`], plus the settings of the node whose turn it is.
pub(crate) struct Env<'a> {
    pub config: Arc<LlamaCppGenerationConfig>,
    pub template: &'a ChatTemplate,
    pub model: &'a llama_cpp_4::model::LlamaModel,
    pub mtmd: Option<&'a llama_cpp_4::mtmd::MtmdContext>,
    pub trims: bool,
}

/// Per-session worker state, living in the session's KV slot.
#[derive(Default)]
pub(crate) struct SessionState<'a> {
    /// A streamed user turn being received (`audio_turns: "stream"`).
    pub(crate) open_turn: Option<super::audio_turn::OpenTurn<'a>>,
    /// A live transcription stream (`response_mode: "live_asr"`).
    pub(crate) live: Option<super::live_asr::LiveAsr<'a>>,
    /// The last reply, until a barge-in is resolved or the next turn starts.
    pub(crate) reply: Option<ReplyRecord>,
}

pub(crate) type Slots<'a> = SessionSlots<SessionState<'a>>;
pub(crate) type SessionSlot<'a> = Slot<SessionState<'a>>;

/// A rollback point inside a spoken reply.
struct MidPoint {
    cp: Checkpoint,
    /// Audio emitted when it was taken.
    audio_samples: u64,
    /// Reply text emitted when it was taken (a char boundary of `text`).
    text_len: usize,
}

/// What a barge-in needs to know about the last reply.
pub(crate) struct ReplyRecord {
    /// The cache at the end of the user's turn, if a point was kept there.
    pub(crate) pre: Option<Checkpoint>,
    mids: Vec<MidPoint>,
    next_mid_ms: u64,
    pub(crate) first_output_at: Option<std::time::Instant>,
    audio_rate: u32,
    audio_samples: u64,
    pub(crate) text: String,
    pub(crate) spoke: bool,
    /// The assistant message is in history at `assistant_index`.
    pub(crate) committed: bool,
    pub(crate) assistant_index: usize,
    handled: bool,
}

impl ReplyRecord {
    pub(crate) fn new(checkpoint_ms: u64) -> Self {
        Self {
            pre: None,
            mids: Vec::new(),
            next_mid_ms: checkpoint_ms,
            first_output_at: None,
            audio_rate: 0,
            audio_samples: 0,
            text: String::new(),
            spoke: false,
            committed: false,
            assistant_index: 0,
            handled: false,
        }
    }

    fn ms(&self, samples: u64) -> u64 {
        if self.audio_rate == 0 {
            0
        } else {
            samples * 1000 / u64::from(self.audio_rate)
        }
    }

    /// Note emitted speech; take a rollback point every `checkpoint_ms`.
    pub(crate) fn on_audio(
        &mut self,
        n: usize,
        rate: u32,
        text_len: usize,
        ctx: &mut llama_cpp_4::context::LlamaContext,
        seq: i32,
        checkpoint_ms: u64,
    ) {
        self.first_output_at.get_or_insert_with(std::time::Instant::now);
        self.audio_rate = rate;
        self.audio_samples += n as u64;
        self.spoke = true;
        if self.ms(self.audio_samples) >= self.next_mid_ms {
            let n_past = super::kv_session::seq_end(ctx, seq);
            self.mids.push(MidPoint {
                cp: Checkpoint::take(ctx, seq, Label::default(), n_past),
                audio_samples: self.audio_samples,
                text_len,
            });
            self.next_mid_ms += checkpoint_ms;
        }
    }
}

pub(crate) fn lock_chat(chat: &Arc<Mutex<ChatState>>) -> std::sync::MutexGuard<'_, ChatState> {
    chat.lock().unwrap_or_else(|poisoned| {
        warn!("llama.cpp worker: session ChatState lock was poisoned; recovering");
        poisoned.into_inner()
    })
}

/// Resolve a barge-in on the session's last reply: roll it back if less
/// than `barge_in_keep_min_ms` of it was heard, otherwise keep it — cache
/// and history — up to what was heard. Idempotent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_barge_in(
    env: &Env<'_>,
    slot: &mut SessionSlot<'_>,
    ctx: &mut llama_cpp_4::context::LlamaContext,
    chat: &mut ChatState,
    rec: &mut ReplyRecord,
    at: std::time::Instant,
    heard_override: Option<u64>,
    tools_json: Option<&serde_json::Value>,
) -> Result<(), Error> {
    let seq = slot.seq;
    let tool_choice = env.config.tool_choice.as_ref();
    if rec.handled {
        return Ok(());
    }
    rec.handled = true;
    if rec.committed
        && (chat.messages.len() != rec.assistant_index + 1
            || chat.messages[rec.assistant_index].role != "assistant")
    {
        warn!("barge-in: history changed since the reply; leaving it as is");
        return Ok(());
    }

    let heard = heard_override.unwrap_or_else(|| {
        rec.first_output_at
            .map_or(0, |t| at.saturating_duration_since(t).as_millis() as u64)
    });
    let total = rec.spoke.then(|| rec.ms(rec.audio_samples));
    let heard = total.map_or(heard, |t| heard.min(t));

    // Under the first rollback point of a spoken reply nothing usable was said.
    let mid = rec
        .mids
        .iter()
        .rev()
        .find(|m| m.audio_samples * 1000 / u64::from(rec.audio_rate.max(1)) <= heard);
    let kept_whole = rec.committed && (total.is_none() || total == Some(heard));
    let nothing_said = if rec.spoke { mid.is_none() && !kept_whole } else { rec.text.is_empty() };
    if heard < env.config.barge_in_keep_min_ms || nothing_said {
        if rec.committed {
            chat.messages.pop();
        }
        // The next turn goes back to the best point it can use.
        slot.leave();
        if let Some(pre) = rec.pre.take() {
            slot.push_checkpoint(pre);
        }
        info!(heard_ms = heard, "barge-in: reply rolled back");
        return Ok(());
    }
    if kept_whole {
        info!(heard_ms = heard, "barge-in: reply was fully delivered; kept");
        return Ok(());
    }

    // Keep what was heard.
    let (pos, text) = match mid {
        Some(m) if rec.spoke => {
            if !m.cp.restore(ctx, seq) {
                return Err(Error::Execution("mid-reply checkpoint restore refused".into()));
            }
            (m.cp.n_past, rec.text[..m.text_len].to_string())
        }
        // Text reply: no timeline to cut at; keep what was generated.
        _ => (super::kv_session::seq_end(ctx, seq), rec.text.clone()),
    };

    let history_before: Vec<ChatMsg> = if rec.committed {
        chat.messages[..rec.assistant_index].to_vec()
    } else {
        chat.messages.clone()
    };
    let closing = env.template.assistant_closing(env.model, &history_before, tools_json, tool_choice)?;
    slot.leave();
    let pos = super::kv_session::prefill_tokens(env.model, ctx, &closing, pos, seq, false, env.config.batch_size)?;
    if rec.committed {
        chat.messages[rec.assistant_index].content = text.clone();
    } else {
        chat.messages.push(ChatMsg::text("assistant", text.clone()));
        rec.committed = true;
        rec.assistant_index = chat.messages.len() - 1;
    }
    let label = Label::new(
        env.template.render_or_fallback(env.model, &chat.messages, false, tools_json, tool_choice)?,
        clips_of(&chat.messages),
    );
    if env.trims || rec.spoke {
        slot.push_checkpoint(Checkpoint::take(ctx, seq, label.clone(), pos));
    }
    slot.set_live(label, pos);
    info!(heard_ms = heard, kept_chars = text.len(), "barge-in: kept the heard part of the reply");
    Ok(())
}

/// The audio clips of `msgs`, in marker order.
pub(crate) fn clips_of(msgs: &[ChatMsg]) -> Vec<Clip> {
    msgs.iter().flat_map(|m| m.audio.iter().cloned()).collect()
}

/// Conversation message.
#[derive(Clone)]
pub(crate) struct ChatMsg {
    pub(crate) role: String,
    pub(crate) content: String,
    /// Audio clips (mono, at the mmproj encoder rate), one per media marker
    /// in `content`, in order. Re-encoded every turn because the KV cache is
    /// rebuilt from the full history each turn.
    pub(crate) audio: Vec<Arc<Vec<f32>>>,
}

impl ChatMsg {
    pub(crate) fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            audio: Vec::new(),
        }
    }
}

pub struct ChatState {
    pub(crate) messages: Vec<ChatMsg>,
    /// Counts resets, so that a turn running across one doesn't write its
    /// reply into the new conversation.
    pub(crate) epoch: u64,
}

impl ChatState {
    pub(crate) fn new() -> Self {
        Self {
            messages: Vec::new(),
            epoch: 0,
        }
    }
}

fn to_llama_messages(msgs: &[ChatMsg]) -> Result<Vec<llama_cpp_4::model::LlamaChatMessage>, Error> {
    msgs.iter()
        .map(|m| {
            llama_cpp_4::model::LlamaChatMessage::new(m.role.clone(), m.content.clone())
                .map_err(|e| Error::Execution(format!("invalid chat message: {}", e)))
        })
        .collect()
}

/// Renderer for the GGUF model's embedded Jinja chat template.
pub(crate) struct ChatTemplate {
    env: minijinja::Environment<'static>,
    pub(crate) has_template: bool,
    /// The model's named "tts" template (LFM3-Audio), for `tts` mode.
    pub(crate) has_tts: bool,
    /// The model's named "asr" template (LFM3-Audio), for `live_asr` mode.
    pub(crate) has_asr: bool,
    /// BOS as text, for templates whose output is tokenized without adding
    /// special tokens (the speech pipeline tokenizes the "tts" prompt raw).
    bos_text: String,
}

/// HF chat templates wrap assistant turns in `{% generation %}` …
/// `{% endgeneration %}` (assistant-token masks for training). minijinja has
/// no such tag and refuses to compile the whole template, which used to drop
/// LFM3 onto the no-tools fallback. The tags emit nothing, so strip them.
fn strip_generation_tags(src: &str) -> String {
    let mut out = src.to_string();
    for tag in ["generation", "endgeneration"] {
        for (open, close) in [("{%-", "-%}"), ("{%", "%}"), ("{%-", "%}"), ("{%", "-%}")] {
            out = out.replace(&format!("{open} {tag} {close}"), "");
        }
    }
    out
}

impl ChatTemplate {
    pub(crate) fn from_model(model: &llama_cpp_4::model::LlamaModel) -> Self {
        let mut env = minijinja::Environment::new();

        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);

        env.add_function(
            "raise_exception",
            |msg: String| -> Result<minijinja::Value, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        env.add_function(
            "strftime_now",
            |_fmt: String| -> Result<String, minijinja::Error> { Ok(String::new()) },
        );

        let has_template = match model.chat_template(None).map(strip_generation_tags) {
            Ok(s) if !s.is_empty() => match env.add_template_owned("chat", s) {
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "ChatTemplate: failed to compile model's Jinja chat template; \
                         falling back to llama_chat_apply_template (no kwargs support)"
                    );
                    false
                }
            },
            Ok(_) => {
                tracing::warn!(
                    "ChatTemplate: model has no embedded chat_template; \
                     falling back to llama_chat_apply_template"
                );
                false
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "ChatTemplate: get_chat_template failed; \
                     falling back to llama_chat_apply_template"
                );
                false
            }
        };

        // Absent on most models; only `tts` / `live_asr` modes need them.
        let mut named = |name: &'static str| match model.chat_template(Some(name)) {
            Ok(s) if !s.is_empty() => match env.add_template_owned(name, s.to_string()) {
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!(error = %e, "ChatTemplate: failed to compile the \"{name}\" template");
                    false
                }
            },
            _ => false,
        };
        let has_tts = named("tts");
        let has_asr = named("asr");

        let bos_text = if model.add_bos_token() {
            model
                .token_to_str(model.token_bos(), llama_cpp_4::model::Special::Tokenize)
                .unwrap_or_default()
        } else {
            String::new()
        };

        Self { env, has_template, has_tts, has_asr, bos_text }
    }

    /// Render `messages` with the model's template, falling back to
    /// llama.cpp's built-in renderer (which drops tools) if Jinja fails.
    pub(crate) fn render_or_fallback(
        &self,
        model: &llama_cpp_4::model::LlamaModel,
        messages: &[ChatMsg],
        add_generation_prompt: bool,
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&serde_json::Value>,
    ) -> Result<String, Error> {
        if let Some(s) = self.render(messages, add_generation_prompt, false, tools, tool_choice) {
            return Ok(s);
        }
        if tools.is_some() {
            tracing::warn!(
                "ChatTemplate render failed with tools set; \
                 falling back to llama_chat_apply_template (drops tools). \
                 Model will not see the tools array this turn."
            );
        }
        let llama_msgs = to_llama_messages(messages)?;
        model
            .apply_chat_template(None, &llama_msgs, add_generation_prompt)
            .map_err(|e| Error::Execution(format!("chat template apply: {}", e)))
    }

    /// The part of a conversation that every session with this system message
    /// and these tools starts with: everything before the first user's turn.
    /// Ends where a control token begins, so that text is cut into the same
    /// tokens on both sides. `None` if the template gives no such place.
    pub(crate) fn beginning(
        &self,
        model: &llama_cpp_4::model::LlamaModel,
        msgs: &[ChatMsg],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&serde_json::Value>,
    ) -> Option<String> {
        let mut first: Vec<ChatMsg> = msgs.iter().take_while(|m| m.role == "system").cloned().collect();
        first.push(ChatMsg::text("user", SENTINEL));
        let rendered = self.render_or_fallback(model, &first, false, tools, tool_choice).ok()?;
        let head = rendered.split_once(SENTINEL)?.0;
        let tokens = super::kv_session::tokenize(model, head, true).ok()?;
        let last = tokens.iter().rposition(|t| {
            model.token_attr(*t).contains(llama_cpp_4::token_type::LlamaTokenAttr::Control)
        })?;
        // (`token_to_str` leaves out a marker that is also the BOS token.)
        let marker = model.token_get_text(tokens[last]).ok().filter(|m| !m.is_empty())?;
        let head = &head[..head.rfind(marker)?];
        let same = super::kv_session::tokenize(model, head, true).ok()? == tokens[..last];
        (same && !head.is_empty()).then(|| head.to_string())
    }

    /// Whether a reply that follows `msgs` looks different in the next turn's
    /// prompt from what was decoded when it was written. Qwen's templates, for
    /// one, leave the think block out of earlier replies.
    pub(crate) fn rewrites_replies(
        &self,
        model: &llama_cpp_4::model::LlamaModel,
        msgs: &[ChatMsg],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&serde_json::Value>,
    ) -> bool {
        let opening = self.render_or_fallback(model, msgs, true, tools, tool_choice);
        let mut next = msgs.to_vec();
        next.push(ChatMsg::text("assistant", "reply"));
        next.push(ChatMsg::text("user", "next"));
        let next = self.render_or_fallback(model, &next, false, tools, tool_choice);
        !matches!((opening, next), (Ok(o), Ok(n)) if n.starts_with(&o))
    }

    /// What the template puts after an assistant reply's content
    /// (`<|im_end|>\n` for ChatML), given the history before the reply.
    pub(crate) fn assistant_closing(
        &self,
        model: &llama_cpp_4::model::LlamaModel,
        history: &[ChatMsg],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&serde_json::Value>,
    ) -> Result<String, Error> {
        let mut msgs = history.to_vec();
        msgs.push(ChatMsg::text("assistant", SENTINEL));
        let rendered = self.render_or_fallback(model, &msgs, false, tools, tool_choice)?;
        rendered
            .split_once(SENTINEL)
            .map(|(_, closing)| closing.to_string())
            .ok_or_else(|| Error::Execution("chat template dropped the assistant reply".into()))
    }

    /// Render the model's "asr" template (the prompt that opens a live
    /// transcription stream).
    pub(crate) fn render_asr(&self) -> Result<String, Error> {
        let tmpl = self
            .env
            .get_template("asr")
            .map_err(|e| Error::Execution(format!("asr template: {e}")))?;
        tmpl.render(minijinja::context! {
            messages => Vec::<serde_json::Value>::new(),
            bos_token => self.bos_text.as_str(),
            add_generation_prompt => true,
        })
        .map_err(|e| Error::Execution(format!("asr template render: {e}")))
    }

    /// Render the model's "tts" template for `text`.
    pub(crate) fn render_tts(&self, text: &str, language: Option<&str>, voice: Option<&str>) -> Result<String, Error> {
        let tmpl = self
            .env
            .get_template("tts")
            .map_err(|e| Error::Execution(format!("tts template: {e}")))?;
        tmpl.render(minijinja::context! {
            messages => vec![serde_json::json!({ "role": "user", "content": text })],
            language => language.unwrap_or("en"),
            voice => voice.unwrap_or("female"),
            bos_token => self.bos_text.as_str(),
            add_generation_prompt => true,
        })
        .map_err(|e| Error::Execution(format!("tts template render: {e}")))
    }

    fn render(
        &self,
        messages: &[ChatMsg],
        add_generation_prompt: bool,
        enable_thinking: bool,
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&serde_json::Value>,
    ) -> Option<String> {
        if !self.has_template {
            return None;
        }

        let msgs: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| {
                serde_json::json!({
                    "role": m.role,
                    "content": m.content,
                })
            })
            .collect();

        let tmpl = match self.env.get_template("chat") {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(error = %e, "ChatTemplate: get_template failed");
                return None;
            }
        };

        let tools_val = tools.cloned().unwrap_or(serde_json::Value::Null);
        let tool_choice_val = tool_choice.cloned().unwrap_or(serde_json::Value::Null);

        let ctx = minijinja::context! {
            messages => msgs,
            add_generation_prompt => add_generation_prompt,
            enable_thinking => enable_thinking,
            tools => tools_val,
            tool_choice => tool_choice_val,
            bos_token => "",
            eos_token => "",
        };

        match tmpl.render(ctx) {
            Ok(s) => Some(s),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "ChatTemplate: Jinja render failed; \
                     falling back to llama_chat_apply_template for this turn"
                );
                None
            }
        }
    }
}

/// Length of the longest end of `text` that could be the start of `tag`: what
/// a streaming filter must hold back until more arrives.
fn tag_start_at_end(text: &str, tag: &str) -> usize {
    (1..tag.len().min(text.len() + 1)).rev().find(|&n| text.as_bytes().ends_with(&tag.as_bytes()[..n])).unwrap_or(0)
}

/// Streaming filter that strips `<think>...</think>` blocks.
struct ThinkStripper {
    in_think: bool,
    buffer: String,
}

impl ThinkStripper {
    const OPEN: &'static str = "<think>";
    const CLOSE: &'static str = "</think>";

    fn new() -> Self {
        Self {
            in_think: false,
            buffer: String::new(),
        }
    }

    fn push(&mut self, piece: &str) -> Option<String> {
        if piece.is_empty() {
            return None;
        }
        self.buffer.push_str(piece);

        let mut out = String::new();
        loop {
            if self.in_think {
                if let Some(idx) = self.buffer.find(Self::CLOSE) {
                    self.buffer.drain(..idx + Self::CLOSE.len());
                    self.in_think = false;
                    continue;
                }
                let keep = Self::CLOSE.len().saturating_sub(1);
                if self.buffer.len() > keep {
                    let drop_to = self.buffer.len() - keep;
                    let drop_to = (0..=drop_to)
                        .rev()
                        .find(|&i| self.buffer.is_char_boundary(i))
                        .unwrap_or(0);
                    self.buffer.drain(..drop_to);
                }
                break;
            }

            if let Some(idx) = self.buffer.find(Self::OPEN) {
                out.push_str(&self.buffer[..idx]);
                self.buffer.drain(..idx + Self::OPEN.len());
                self.in_think = true;
                continue;
            }

            let safe_end = self.buffer.len() - tag_start_at_end(&self.buffer, Self::OPEN);
            if safe_end > 0 {
                let head: String = self.buffer.drain(..safe_end).collect();
                out.push_str(&head);
            }
            break;
        }

        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    fn flush(&mut self) -> Option<String> {
        if self.in_think {
            self.buffer.clear();
            return None;
        }
        if self.buffer.is_empty() {
            return None;
        }
        Some(std::mem::take(&mut self.buffer))
    }
}

/// One tool call extracted from a streamed `<tool_call>...</tool_call>` block.
#[derive(Debug, Clone)]
struct ParsedToolCall {
    name: String,
    arguments_json: String,
}

/// Streaming filter that strips Qwen3 / Hermes / DeepSeek-style
/// `<tool_call>{...}</tool_call>` blocks.
struct ToolCallStripper {
    in_call: bool,
    buffer: String,
    calls: Vec<ParsedToolCall>,
}

impl ToolCallStripper {
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";

    fn new() -> Self {
        Self {
            in_call: false,
            buffer: String::new(),
            calls: Vec::new(),
        }
    }

    fn push(&mut self, piece: &str) -> Option<String> {
        if piece.is_empty() {
            return None;
        }
        self.buffer.push_str(piece);

        let mut out = String::new();
        loop {
            if self.in_call {
                if let Some(idx) = self.buffer.find(Self::CLOSE) {
                    let inner = self.buffer[..idx].trim().to_string();
                    self.buffer.drain(..idx + Self::CLOSE.len());
                    self.in_call = false;
                    // If `parse_inner` can't parse the body as a JSON
                    // tool call, it returns the raw text so we can
                    // re-emit it on the regular text channel. Without
                    // this, models that emit malformed tool-call
                    // wrappers (Llama-3-style `<function=…>` inside a
                    // Qwen `<tool_call>` envelope, etc.) get their
                    // entire reply silently dropped.
                    if let Some(raw) = self.parse_inner(&inner) {
                        out.push_str(&raw);
                    }
                    continue;
                }
                break;
            }

            if let Some(idx) = self.buffer.find(Self::OPEN) {
                out.push_str(&self.buffer[..idx]);
                self.buffer.drain(..idx + Self::OPEN.len());
                self.in_call = true;
                continue;
            }

            let safe_end = self.buffer.len() - tag_start_at_end(&self.buffer, Self::OPEN);
            if safe_end > 0 {
                let head: String = self.buffer.drain(..safe_end).collect();
                out.push_str(&head);
            }
            break;
        }

        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    fn flush(&mut self) -> Option<String> {
        if self.in_call {
            self.buffer.clear();
            return None;
        }
        if self.buffer.is_empty() {
            return None;
        }
        Some(std::mem::take(&mut self.buffer))
    }

    /// Returns `Some(raw_text)` when the body can't be turned into a
    /// dispatchable tool call. The caller re-emits that text on the
    /// regular text channel — losing the call (no tool can dispatch
    /// it) but preserving whatever the model intended to say.
    ///
    /// Returns `None` when the body parsed cleanly and was appended to
    /// `self.calls`.
    fn parse_inner(&mut self, inner: &str) -> Option<String> {
        let v: serde_json::Value = match serde_json::from_str(inner) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    raw = %inner,
                    "[llm] llama.cpp <tool_call> body did not parse as JSON; \
                     re-emitting as plain text"
                );
                return Some(inner.to_string());
            }
        };
        let name = v
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("")
            .to_string();
        if name.is_empty() {
            tracing::warn!(
                raw = %inner,
                "[llm] llama.cpp <tool_call> body had no `name` field; \
                 re-emitting as plain text"
            );
            return Some(inner.to_string());
        }
        let arguments_json = match v.get("arguments") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => "{}".to_string(),
        };
        self.calls.push(ParsedToolCall {
            name,
            arguments_json,
        });
        None
    }

    fn take_calls(&mut self) -> Vec<ParsedToolCall> {
        std::mem::take(&mut self.calls)
    }
}

/// Streaming consumer: drives a live stream of `TurnEvent`s
/// through a [`ToolCallStripper`], emits surviving text + activation
/// taps to `callback` as they arrive, and dispatches each parsed
/// tool call via [`crate::tool_dispatch::dispatch_tool_call`].
///
/// Plugin-side simplification: the in-tree version takes an optional
/// `Arc<CancelGate>` and speculatively/permanently protects across
/// `<tool_call>` open / non-cancelable dispatch. That gate isn't
/// exposed to plugins, so this version just dispatches synchronously
/// on the streaming callback and relies on the universal future-drop
/// cancellation pathway to bound the in-flight window.
async fn stream_events_with_tool_dispatch<F>(
    mut events: mpsc::UnboundedReceiver<TurnEvent>,
    tool_registry: &[ToolSpec],
    output_channel: &str,
    callback: &mut F,
) -> Result<usize, Error>
where
    F: FnMut(RuntimeData) -> Result<(), Error> + Send,
{
    use crate::tool_dispatch::{dispatch_tool_call, ToolCallAccum};

    let mut count = 0usize;
    let mut call_idx = 0usize;
    let mut stripper = ToolCallStripper::new();
    let mut empty_registry_warned = false;

    while let Some(event) = events.recv().await {
        match event {
            TurnEvent::Chunk(piece) => {
                let emitted = stripper.push(&piece);

                if let Some(text) = emitted {
                    callback(RuntimeData::Text(text))?;
                    count += 1;
                }

                let new_calls = stripper.take_calls();
                if !new_calls.is_empty() && tool_registry.is_empty() && !empty_registry_warned {
                    tracing::warn!(
                        n_calls = new_calls.len(),
                        "[llm] llama.cpp model emitted <tool_call> blocks but the \
                         node has no tools registered; dispatcher will drop them all"
                    );
                    empty_registry_warned = true;
                }
                for call in new_calls {
                    let accum = ToolCallAccum {
                        id: format!("call_{}", call_idx),
                        name: call.name,
                        arguments: call.arguments_json,
                    };
                    call_idx += 1;
                    let mut wrapped = |rd: RuntimeData| -> Result<(), Error> {
                        count += 1;
                        callback(rd)
                    };
                    dispatch_tool_call(tool_registry, &accum, output_channel, &mut wrapped)?;
                }
            }
            TurnEvent::Tap(t) => {
                callback(tap_to_runtime_data(t))?;
                count += 1;
            }
            TurnEvent::Audio { samples, sample_rate } => {
                callback(audio_to_runtime_data(samples, sample_rate))?;
                count += 1;
            }
            TurnEvent::Json(v) => {
                callback(RuntimeData::Json(v))?;
                count += 1;
            }
            TurnEvent::Error(e) => {
                return Err(e);
            }
        }
    }

    if let Some(text) = stripper.flush() {
        callback(RuntimeData::Text(text))?;
        count += 1;
    }
    for call in stripper.take_calls() {
        let accum = ToolCallAccum {
            id: format!("call_{}", call_idx),
            name: call.name,
            arguments: call.arguments_json,
        };
        call_idx += 1;
        let mut wrapped = |rd: RuntimeData| -> Result<(), Error> {
            count += 1;
            callback(rd)
        };
        dispatch_tool_call(tool_registry, &accum, output_channel, &mut wrapped)?;
    }

    Ok(count)
}

/// Bytes to show for a generated token. Control tokens (`<|text_end|>`,
/// `<|audio_start|>`, … ) are hidden, except the markers the think /
/// tool-call strippers parse downstream.
pub(crate) fn visible_piece(model: &llama_cpp_4::model::LlamaModel, token: llama_cpp_4::token::LlamaToken) -> Result<Vec<u8>, Error> {
    use llama_cpp_4::model::Special;
    const PARSED_MARKERS: [&[u8]; 4] = [b"<think>", b"</think>", b"<tool_call>", b"</tool_call>"];

    let bytes = match model.token_to_bytes(token, Special::Tokenize) {
        Ok(b) => b,
        // llama.cpp renders some tokens as nothing; the binding reports that
        // as an error rather than an empty piece.
        Err(llama_cpp_4::TokenToStringError::UnknownTokenType) => return Ok(Vec::new()),
        Err(e) => return Err(Error::Execution(format!("token decode: {}", e))),
    };
    let is_control = model
        .token_attr(token)
        .contains(llama_cpp_4::token_type::LlamaTokenAttr::Control);
    if is_control && !PARSED_MARKERS.contains(&bytes.as_slice()) {
        return Ok(Vec::new());
    }
    Ok(bytes)
}

/// Worker-side handle on a turn's event channel.
#[derive(Clone)]
pub(crate) struct EventSink {
    tx: mpsc::UnboundedSender<TurnEvent>,
}

impl EventSink {
    pub(crate) fn new(tx: mpsc::UnboundedSender<TurnEvent>) -> Self {
        Self { tx }
    }
    /// The caller stopped listening.
    pub(crate) fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
    pub(crate) fn send(&self, ev: TurnEvent) -> Result<(), Error> {
        self.tx
            .send(ev)
            .map_err(|_| Error::Execution("LlamaCpp client dropped event channel".into()))
    }
    pub(crate) fn chunk(&self, s: String) -> Result<(), Error> {
        self.send(TurnEvent::Chunk(s))
    }
    pub(crate) fn audio(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), Error> {
        self.send(TurnEvent::Audio { samples, sample_rate })
    }
}

/// Incremental token -> text: UTF-8 reassembly plus `<think>` stripping.
pub(crate) struct TextOut {
    decoder: encoding_rs::Decoder,
    stripper: ThinkStripper,
    text: String,
}

impl TextOut {
    pub(crate) fn new() -> Self {
        Self {
            decoder: encoding_rs::UTF_8.new_decoder(),
            stripper: ThinkStripper::new(),
            text: String::new(),
        }
    }

    /// What was sent so far.
    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8], sink: &EventSink) -> Result<(), Error> {
        let cap = self
            .decoder
            .max_utf8_buffer_length(bytes.len())
            .unwrap_or(bytes.len() * 4 + 4);
        let mut piece = String::with_capacity(cap);
        let _ = self.decoder.decode_to_string(bytes, &mut piece, false);
        self.emit(&piece, sink)
    }

    fn emit(&mut self, piece: &str, sink: &EventSink) -> Result<(), Error> {
        if let Some(out) = self.stripper.push(piece) {
            self.text.push_str(&out);
            sink.chunk(out)?;
        }
        Ok(())
    }

    pub(crate) fn finish(mut self, sink: &EventSink) -> Result<String, Error> {
        let cap = self.decoder.max_utf8_buffer_length(0).unwrap_or(8);
        let mut tail = String::with_capacity(cap);
        let _ = self.decoder.decode_to_string(&[], &mut tail, true);
        self.emit(&tail, sink)?;
        if let Some(out) = self.stripper.flush() {
            self.text.push_str(&out);
            sink.chunk(out)?;
        }
        Ok(self.text)
    }
}

/// Build the user's message from a clip / text turn.
pub(crate) fn user_msg_from(env: &Env<'_>, input: &TurnInput) -> Result<ChatMsg, Error> {
    use super::audio;

    match &input.audio {
        Some(raw) => {
            let m = env
                .mtmd
                .ok_or_else(|| Error::Execution("Audio input needs mmproj_path".into()))?;
            if !m.supports_audio() {
                return Err(Error::Execution("the loaded mmproj does not accept audio input".into()));
            }
            let rate = u32::try_from(m.audio_sample_rate()).unwrap_or(16_000);
            let clip = audio::to_mono_at(&raw.samples, raw.sample_rate, raw.channels, rate)?;
            if clip.is_empty() {
                return Err(Error::Execution("empty audio input".into()));
            }
            let text = audio::scrub_marker(&input.text);
            let content = if text.is_empty() {
                audio::media_marker().to_string()
            } else {
                format!("{}\n{}", audio::media_marker(), text)
            };
            Ok(ChatMsg { role: "user".into(), content, audio: vec![Arc::new(clip)] })
        }
        // Literal markers are scrubbed so the clip count can't drift.
        None if env.mtmd.is_some() => Ok(ChatMsg::text("user", audio::scrub_marker(&input.text))),
        None => Ok(ChatMsg::text("user", input.text.clone())),
    }
}

/// `-inf` biases on the tokens that open an audio / interleaved reply, which a
/// speech-capable model (LFM3-Audio) must not do in text mode (what
/// llama.cpp's own text-out mode does). Empty for other vocabularies.
pub(crate) fn audio_switch_biases(model: &llama_cpp_4::model::LlamaModel) -> Vec<(llama_cpp_4::token::LlamaToken, f32)> {
    use llama_cpp_4::model::{AddBos, Special};
    ["<|audio_start|>", "<|mixed_start|>"]
        .iter()
        .filter_map(|s| {
            let toks = model.str_to_token_with_special(s, AddBos::Never, Special::Tokenize).ok()?;
            (toks.len() == 1).then(|| (toks[0], f32::NEG_INFINITY))
        })
        .collect()
}

/// The configured text sampler chain, with `biases` applied first.
pub(crate) fn build_text_sampler(
    model: &llama_cpp_4::model::LlamaModel,
    config: &LlamaCppGenerationConfig,
    biases: &[(llama_cpp_4::token::LlamaToken, f32)],
) -> llama_cpp_4::sampling::LlamaSampler {
    use llama_cpp_4::sampling::LlamaSampler;

    let mut chain: Vec<LlamaSampler> = Vec::new();
    if !biases.is_empty() {
        chain.push(LlamaSampler::logit_bias(model.n_vocab(), biases));
    }
    if config.repeat_penalty != 1.0 {
        chain.push(LlamaSampler::penalties_simple(model.n_vocab(), 64, config.repeat_penalty));
    }
    if config.min_p > 0.0 {
        chain.push(LlamaSampler::min_p(config.min_p, 1));
    }
    if config.top_k > 0 {
        chain.push(LlamaSampler::top_k(config.top_k as i32));
    }
    chain.extend([
        LlamaSampler::top_p(config.top_p, 1),
        LlamaSampler::temp(config.temperature),
        LlamaSampler::dist(config.seed as u32),
    ]);
    LlamaSampler::chain_simple(chain)
}

pub(crate) fn snapshot_last_token_hidden(
    capture: &mut llama_cpp_4::context::tensor_capture::TensorCapture,
    layer: u32,
    phase: &'static str,
    token_index: u32,
    turn_started: std::time::Instant,
) -> Option<TappedActivation> {
    let tensor_name = format!("l_out-{}", layer);
    let info = capture.get(&tensor_name)?;
    let n_embd = info.n_embd() as usize;
    let n_tok = info.n_tokens() as usize;
    if n_embd == 0 || n_tok == 0 {
        return None;
    }
    let last = n_tok - 1;
    let start = last * n_embd;
    let end = start + n_embd;
    if end > info.data.len() {
        return None;
    }
    let hidden: Vec<f32> = info.data[start..end].to_vec();
    Some(TappedActivation {
        layer,
        hidden,
        phase,
        token_index,
        turn_offset_ms: turn_started.elapsed().as_millis() as u64,
    })
}

#[async_trait::async_trait]
impl InterruptableBackend for LlamaCppGenerationNode {
    async fn request_cancel(&self, session_id: &str) -> Result<(), Error> {
        // Don't hold up the host's barge-in path: resolved asynchronously.
        self.barge_in(session_id, None, false).await
    }
}

#[async_trait::async_trait]
impl StatefulConversationBackend for LlamaCppGenerationNode {
    async fn reset_history(&self, session_id: &str) -> Result<(), Error> {
        let sessions = self.sessions.lock().unwrap();
        if let Some(chat) = sessions.get(session_id) {
            let mut guard = chat.lock().unwrap();
            guard.messages.clear();
            guard.epoch += 1;
        }
        Ok(())
    }

    async fn set_context(&self, session_id: &str, context: &str) -> Result<(), Error> {
        let mut sessions = self.sessions.lock().unwrap();
        let chat = sessions
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(ChatState::new())));
        let mut guard = chat.lock().unwrap();
        if guard.messages.is_empty() {
            guard.messages.push(ChatMsg::text("system", context));
        } else if guard.messages[0].role == "system" {
            guard.messages[0].content = format!(
                "{}\nContext: {}",
                self.config().system_prompt.as_deref().unwrap_or(""),
                context
            );
        }
        Ok(())
    }

    async fn finalize_turn(
        &self,
        session_id: &str,
        interrupted: bool,
        _elapsed_secs: f32,
    ) -> Result<(), Error> {
        // Idempotent: a barge-in already resolved by `request_cancel` is a no-op.
        if interrupted {
            self.barge_in(session_id, None, false).await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `text` in pieces of `n` bytes; what comes out, piece by piece.
    fn strip(text: &str, n: usize) -> (Vec<String>, usize) {
        let (mut think, mut tools, mut out) = (ThinkStripper::new(), ToolCallStripper::new(), Vec::new());
        for piece in text.as_bytes().chunks(n) {
            let shown = think.push(std::str::from_utf8(piece).unwrap()).and_then(|t| tools.push(&t));
            out.extend(shown);
        }
        out.extend(think.flush().and_then(|t| tools.push(&t)));
        out.extend(tools.flush());
        (out, tools.take_calls().len())
    }

    #[test]
    fn strippers_hold_back_only_what_may_be_a_tag() {
        // Plain text passes at once.
        assert_eq!(strip("Hello there.", 6).0, ["Hello ", "there."]);
        let text = "<think>secret</think>a < b <tool_call>{\"name\": \"x\"}</tool_call>done <to";
        for n in 1..text.len() {
            let (out, calls) = strip(text, n);
            assert_eq!((out.concat().as_str(), calls), ("a < b done <to", 1), "pieces of {n}");
        }
    }
}
