//! The thread that owns a llama.cpp context and advances every session on it.
//!
//! llama.cpp contexts can't cross threads, so nodes send [`WorkerRequest`]s
//! here and read [`TurnEvent`]s back. The loop never runs a reply to its end;
//! each round it
//!
//! 1. takes in new requests and starts the turns that can start (one at a
//!    time per session, in order),
//! 2. stops the turns whose caller interrupted or hung up,
//! 3. puts one next token of every reply being written, plus bounded pieces
//!    of the prompts still being read, into **one** decode, and samples,
//! 4. advances every spoken reply by one token or audio frame.
//!
//! Sessions that begin with the same instructions and tools share them: the
//! first one reads them, the others wait for that and take them over
//! ([`SharedPrompts`]).
//!
//! Batched: reading text prompts, writing text replies, the few tokens that
//! close a reply. One at a time, but only a step per round: encoding an audio
//! clip, one frame of streamed audio, one step of a spoken reply. With an
//! activation tap each session decodes alone, because the captured tensors
//! hold the last decode only.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use llama_cpp_4::context::tensor_capture::TensorCapture;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::mtmd::MtmdAudioOutMode;
use llama_cpp_4::sampling::LlamaSampler;
use llama_cpp_4::token::LlamaToken;
use llama_cpp_4::DecodeError;
use remotemedia_plugin_sdk::types::Error;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, error, info, warn};

use super::config::ResponseMode;
use super::generation::{
    audio_switch_biases, build_text_sampler, clips_of, lock_chat, resolve_barge_in, snapshot_last_token_hidden,
    user_msg_from, visible_piece, ChatMsg, ChatState, Env, EventSink, NodeSettings, RawAudio, ReplyRecord,
    ReplyText, Slots, TextOut, TurnEvent, TurnInput, TEXT_END,
};
use super::kv_session::{eval_with_media, rewind, seq_end, tokenize, Checkpoint, Clip, Label, SessionKey, SharedPrompts};
use super::speech::Speaker;
use crate::tool_calls::End;

/// A session whose streamed audio went quiet for this long may be evicted.
const OPEN_STREAM_GRACE: Duration = Duration::from_secs(10);

/// Copying this many bytes of rollback state out and back costs at most about
/// as much as reading one prompt token again, so a snapshot is taken only once
/// that many tokens would otherwise have to be repeated.
const STATE_BYTES_PER_TOKEN: usize = 1024 * 1024;

/// A shorter common beginning isn't worth sharing.
const MIN_SHARED_TOKENS: usize = 32;

/// The session's history and its node's own settings.
#[derive(Clone)]
pub(crate) struct Conversation {
    pub key: SessionKey,
    pub chat: Arc<Mutex<ChatState>>,
    pub settings: Arc<NodeSettings>,
}

pub(crate) enum WorkerRequest {
    Generate {
        conv: Conversation,
        input: TurnInput,
        events: mpsc::UnboundedSender<TurnEvent>,
        cancel: Arc<AtomicBool>,
    },
    /// `audio_turns: "stream"`: one frame of the session's user turn.
    TurnAudio { conv: Conversation, audio: RawAudio, events: mpsc::UnboundedSender<TurnEvent> },
    /// The user barged in on the session's reply at `at`.
    BargeIn {
        conv: Conversation,
        at: Instant,
        /// Client-reported playback position, overriding the estimate.
        heard_ms: Option<u64>,
        /// Dropped once the barge-in is resolved, which wakes a waiter.
        done: Option<oneshot::Sender<()>>,
    },
    /// `live_asr`: one frame of a continuous audio stream.
    StreamAudio { conv: Conversation, audio: RawAudio, events: mpsc::UnboundedSender<TurnEvent> },
    /// `live_asr`: a pause (`end = false`: transcript so far, stream stays
    /// open) or the end of the stream.
    StreamControl { conv: Conversation, end: bool, events: mpsc::UnboundedSender<TurnEvent> },
    /// Stop and forget a session, or with `None` every session of the node.
    Release { node: u64, session: Option<Arc<str>> },
    Stats { reply: oneshot::Sender<Value> },
    #[cfg(test)]
    Trace { key: SessionKey, reply: oneshot::Sender<super::kv_session::trace::Tokens> },
}

impl WorkerRequest {
    fn conversation(&self) -> Option<&Conversation> {
        match self {
            Self::Generate { conv, .. }
            | Self::TurnAudio { conv, .. }
            | Self::BargeIn { conv, .. }
            | Self::StreamAudio { conv, .. }
            | Self::StreamControl { conv, .. } => Some(conv),
            Self::Release { .. } | Self::Stats { .. } => None,
            #[cfg(test)]
            Self::Trace { .. } => None,
        }
    }

    fn refuse(self, e: Error) {
        match self {
            Self::Generate { events, .. }
            | Self::TurnAudio { events, .. }
            | Self::StreamAudio { events, .. }
            | Self::StreamControl { events, .. } => {
                let _ = events.send(TurnEvent::Error(e));
            }
            _ => {}
        }
    }
}

struct Queued {
    /// Taken out when it starts.
    req: Option<WorkerRequest>,
    key: SessionKey,
    since: Instant,
}

/// What is left to decode before a turn can go on.
enum Op {
    Tokens(Vec<LlamaToken>),
    /// Text with audio clips spliced in, through the mmproj.
    Media { text: String, clips: Vec<Clip>, start: bool },
    /// The sequence stands exactly at this point of the conversation.
    Mark { label: Label, keep: Keep },
    /// The sequence holds exactly this beginning, which others can use.
    Share(Arc<str>),
}

/// Whether an [`Op::Mark`] becomes a rollback point.
#[derive(Clone, Copy, PartialEq)]
enum Keep {
    /// Always; it is also where a barge-in on the reply goes back to.
    BeforeReply,
    Always,
    /// If going back without it would repeat enough tokens to be worth it.
    IfWorth,
    /// No: the next prompt goes on from here, or the template rewrites it.
    Never,
}

/// A text reply being written.
struct Writer {
    sampler: Sampler,
    out: TextOut,
    /// Sampled and sent, not decoded yet.
    next: LlamaToken,
    n_tokens: u32,
}

enum Sampler {
    /// Temperature 0 without penalties: the most likely token, never one of
    /// these. Same result as the chain, without building a candidate list.
    Greedy(Vec<LlamaToken>),
    Chain(LlamaSampler),
}

impl Sampler {
    fn new(env: &Env<'_>, biases: &[(LlamaToken, f32)]) -> Self {
        let c = &env.config;
        if c.temperature == 0.0 && c.repeat_penalty == 1.0 && biases.iter().all(|b| b.1 == f32::NEG_INFINITY) {
            Self::Greedy(biases.iter().map(|b| b.0).collect())
        } else {
            Self::Chain(build_text_sampler(env.model, c, biases))
        }
    }

    fn sample(&self, ctx: &LlamaContext, row: i32) -> Result<LlamaToken, Error> {
        match self {
            Self::Greedy(never) => Ok(LlamaToken(argmax(ctx.get_logits_ith(row), never))),
            Self::Chain(s) => s
                .try_sample(ctx, row)
                .map_err(|e| Error::Execution(format!("sampling: {e}"))),
        }
    }
}

/// Index of the first largest value whose index isn't in `never`.
fn argmax(logits: &[f32], never: &[LlamaToken]) -> i32 {
    // Blockwise maximum first: that part vectorizes.
    let mut best = (0usize, f32::NEG_INFINITY);
    for (b, block) in logits.chunks(256).enumerate() {
        if block.iter().fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m }) > best.1 {
            for (i, &v) in block.iter().enumerate() {
                let i = b * 256 + i;
                if v > best.1 && !never.iter().any(|t| t.0 as usize == i) {
                    best = (i, v);
                }
            }
        }
    }
    best.0 as i32
}

enum Phase<'a> {
    /// Reading the prompt.
    Reading,
    Writing(Writer),
    Speaking(Box<Speaker<'a>>),
    /// The reply is out; its last tokens still go into the cache.
    Closing,
}

/// One turn in progress.
struct Job<'a> {
    conv: Conversation,
    env: Env<'a>,
    seq: i32,
    /// `None` once the reply is complete (the caller's stream has ended).
    sink: Option<EventSink>,
    cancel: Arc<AtomicBool>,
    phase: Phase<'a>,
    todo: VecDeque<Op>,
    /// End of what is decoded.
    n_past: i32,
    /// The template writes replies differently once they are history (without
    /// their think block): the next turn goes back to before this reply.
    rewrites: bool,
    /// `todo` starts with reading this beginning, unless someone has it.
    beginning: Option<Arc<str>>,
    /// Prompt of a spoken reply, fed by the speech pipeline itself.
    speech: Option<(String, MtmdAudioOutMode)>,
    /// The conversation including the user's message.
    msgs: Vec<ChatMsg>,
    /// History changes made elsewhere (a reset) since the turn started.
    epoch: u64,
    /// Not in `tts` mode, which has no conversation.
    rec: Option<ReplyRecord>,
    started: Instant,
    n_reused: i32,
    n_prompt: i32,
    prefill_ms: u64,
    n_reply: u32,
    finished: bool,
}

impl Job<'_> {
    /// Tokens that can be decoded next without stopping in between.
    fn readable(&self) -> usize {
        if self.beginning.is_some() {
            return 0; // waits for another session to read it
        }
        let mut n = 0;
        for op in &self.todo {
            match op {
                Op::Tokens(t) => n += t.len(),
                // Free to trim: the point can be noted afterwards.
                Op::Mark { .. } if self.env.trims => {}
                _ => break,
            }
        }
        n
    }

    /// Whether decoding `n` more prompt tokens leads up to a text reply.
    fn reply_follows(&self, n: usize) -> bool {
        let left = self.todo.iter().map(|op| match op {
            Op::Tokens(t) => t.len(),
            Op::Mark { .. } | Op::Share(_) => 0,
            Op::Media { .. } => usize::MAX / 4,
        });
        matches!(self.phase, Phase::Reading) && self.speech.is_none() && left.sum::<usize>() == n
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed) || self.sink.as_ref().is_some_and(EventSink::is_closed)
    }
}

/// Counters since the worker started, for `{"kind": "get_stats"}`.
#[derive(Default)]
struct Stats {
    decodes: u64,
    prompt_tokens: u64,
    reply_tokens: u64,
    decode_us: u64,
    sample_us: u64,
    saves: u64,
    save_bytes: u64,
    save_us: u64,
}

/// How a worker schedules; the same for every node on it.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub batch: usize,
    pub context: i32,
    /// Prompt tokens per round while replies are being written.
    pub prompt_step: usize,
}

pub(crate) struct Worker<'a> {
    // Speech runs and audio streams point into the context and the mmproj:
    // declared, and so dropped, before the context.
    jobs: Vec<Job<'a>>,
    slots: Slots<'a>,
    prompts: SharedPrompts,
    queue: VecDeque<Queued>,
    batch: LlamaBatch,
    ctx: LlamaContext<'a>,
    tap: Option<&'a mut TensorCapture>,
    /// Lifetime-bound parts of [`Env`].
    shared: super::generation::Shared<'a>,
    limits: Limits,
    stats: Stats,
    round: usize,
}

impl<'a> Worker<'a> {
    pub(crate) fn new(
        ctx: LlamaContext<'a>,
        tap: Option<&'a mut TensorCapture>,
        shared: super::generation::Shared<'a>,
        n_sessions: usize,
        prompts: SharedPrompts,
        limits: Limits,
    ) -> Self {
        Self {
            jobs: Vec::new(),
            slots: Slots::new(n_sessions),
            prompts,
            queue: VecDeque::new(),
            batch: LlamaBatch::new(limits.batch, 1),
            ctx,
            tap,
            shared,
            limits,
            stats: Stats::default(),
            round: 0,
        }
    }

    /// Serve until every node is gone.
    pub(crate) fn run(mut self, requests: &Receiver<WorkerRequest>) {
        let mut worked = false;
        loop {
            if self.jobs.is_empty() && !worked {
                let first = if self.queue.is_empty() {
                    requests.recv().map_err(|_| RecvTimeoutError::Disconnected)
                } else {
                    // Something waits for a sequence to become free.
                    requests.recv_timeout(Duration::from_millis(50))
                };
                match first {
                    Ok(req) => self.accept(req),
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
            loop {
                match requests.try_recv() {
                    Ok(req) => self.accept(req),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
            worked = self.start_queued();
            worked |= self.advance();
        }
    }

    // -- Requests -----------------------------------------------------------

    fn accept(&mut self, req: WorkerRequest) {
        match req {
            WorkerRequest::Release { node, session } => {
                let gone = |k: &SessionKey| k.node == node && session.as_ref().map_or(true, |s| *s == k.session);
                self.queue.retain(|q| !gone(&q.key));
                self.jobs.retain(|j| !gone(&j.conv.key));
                self.slots.release(&mut self.ctx, gone);
            }
            WorkerRequest::Stats { reply } => {
                let _ = reply.send(self.report());
            }
            #[cfg(test)]
            WorkerRequest::Trace { key, reply } => {
                let _ = reply.send(self.slots.get(&key).map(|s| super::kv_session::trace::get(s.seq)).unwrap_or_default());
            }
            req => {
                let key = req.conversation().expect("handled above").key.clone();
                self.queue.push_back(Queued { req: Some(req), key, since: Instant::now() });
            }
        }
    }

    /// Start what can start, in order of arrival. `false` if nothing did.
    fn start_queued(&mut self) -> bool {
        let mut worked = false;
        // At most one piece of audio work per round.
        let mut audio_done = false;
        // Sessions whose earlier request is still waiting or running.
        let mut held: HashSet<SessionKey> = self.jobs.iter().map(|j| j.conv.key.clone()).collect();
        for i in 0..self.queue.len() {
            let (key, since) = (self.queue[i].key.clone(), self.queue[i].since);
            if held.contains(&key) {
                continue;
            }
            let req = self.queue[i].req.take().expect("started requests are removed below");
            let is_audio = matches!(
                req,
                WorkerRequest::TurnAudio { .. } | WorkerRequest::StreamAudio { .. } | WorkerRequest::StreamControl { .. }
            );
            if is_audio && audio_done {
                held.insert(key);
                self.queue[i].req = Some(req);
                continue;
            }
            // A turn that was interrupted before it began needs no sequence
            // (unless its audio is in one already).
            let skip = matches!(&req, WorkerRequest::Generate { cancel, events, input, .. }
                if !input.stream_end && (cancel.load(Ordering::Relaxed) || events.is_closed()));
            let needs_seq = !skip && !matches!(req, WorkerRequest::BargeIn { .. } | WorkerRequest::StreamControl { .. });
            if needs_seq && !self.acquire(&key) {
                let limit = Duration::from_millis(
                    req.conversation().map_or(0, |c| c.settings.config.session_wait_ms),
                );
                if since.elapsed() < limit {
                    held.insert(key);
                    self.queue[i].req = Some(req);
                } else {
                    warn!(session = %key, "llama.cpp worker: every sequence is busy; turn refused");
                    req.refuse(Error::Execution(format!(
                        "all {} sessions of this model are busy; raise max_sessions or retry (waited {} ms)",
                        self.slots.len(),
                        limit.as_millis()
                    )));
                    worked = true;
                }
                continue;
            }
            worked = true;
            audio_done |= is_audio;
            self.start(key.clone(), req, skip);
            if self.jobs.iter().any(|j| j.conv.key == key) {
                held.insert(key);
            }
        }
        self.queue.retain(|q| q.req.is_some());
        worked
    }

    /// Make sure the session has a sequence.
    fn acquire(&mut self, key: &SessionKey) -> bool {
        let running: HashSet<&SessionKey> = self.jobs.iter().map(|j| &j.conv.key).collect();
        self.slots
            .acquire(key, &mut self.ctx, |k, slot| {
                let streaming = slot.state.open_turn.is_some() || slot.state.live.is_some();
                running.contains(k) || (streaming && slot.used_at.elapsed() < OPEN_STREAM_GRACE)
            })
            .is_some()
    }

    fn start(&mut self, key: SessionKey, req: WorkerRequest, skip: bool) {
        match req {
            WorkerRequest::Generate { conv, input, events, cancel } => {
                let sink = EventSink::new(events);
                let env = self.shared.env(&conv.settings);
                let r = if skip {
                    self.skip_turn(&env, &conv, input, &sink)
                } else {
                    self.begin(conv, env, &input, sink.clone(), cancel)
                };
                if let Err(e) = r {
                    error!(session = %key, "llama.cpp worker: generation failed: {}", e);
                    self.reset_slot(&key);
                    let _ = sink.send(TurnEvent::Error(e));
                }
            }
            WorkerRequest::TurnAudio { conv, audio, events } => {
                let env = self.shared.env(&conv.settings);
                let history = lock_chat(&conv.chat).messages.clone();
                let slot = self.slots.get(&key).expect("acquired");
                let tools = conv.settings.tools_json.as_ref();
                let r = super::audio_turn::push_frame(
                    &env, slot, &mut self.ctx, &history, &audio, tools, env.config.tool_choice.as_ref(),
                );
                if let Err(e) = r {
                    error!(session = %key, "llama.cpp worker: audio turn failed: {}", e);
                    self.reset_slot(&key);
                    let _ = events.send(TurnEvent::Error(e));
                }
            }
            WorkerRequest::StreamAudio { conv, audio, events } => {
                let env = self.shared.env(&conv.settings);
                let slot = self.slots.get(&key).expect("acquired");
                let sink = EventSink::new(events);
                if let Err(e) = super::live_asr::push(&env, slot, &mut self.ctx, &audio, &sink) {
                    error!(session = %key, "llama.cpp worker: live ASR failed: {}", e);
                    slot.state.live = None;
                    let _ = sink.send(TurnEvent::Error(e));
                }
            }
            WorkerRequest::StreamControl { conv, end, events } => {
                let env = self.shared.env(&conv.settings);
                let Some(slot) = self.slots.get(&key) else {
                    return; // nothing streamed for this session: nothing to finalize
                };
                let sink = EventSink::new(events);
                if let Err(e) = super::live_asr::control(&env, slot, &mut self.ctx, end, &sink) {
                    error!(session = %key, "llama.cpp worker: live ASR failed: {}", e);
                    slot.state.live = None;
                    let _ = sink.send(TurnEvent::Error(e));
                }
            }
            WorkerRequest::BargeIn { conv, at, heard_ms, done } => {
                let _done = done;
                let env = self.shared.env(&conv.settings);
                lock_chat(&conv.chat).interrupted = true;
                let Some(slot) = self.slots.get(&key) else {
                    return;
                };
                let Some(mut rec) = slot.state.reply.take() else {
                    return;
                };
                let mut chat = lock_chat(&conv.chat);
                let tools = conv.settings.tools_json.as_ref();
                if let Err(e) = resolve_barge_in(&env, slot, &mut self.ctx, &mut chat, &mut rec, at, heard_ms, tools) {
                    warn!(session = %key, "llama.cpp worker: barge-in handling failed ({}); the cache will be rebuilt", e);
                    slot.reset(&mut self.ctx);
                }
                slot.state.reply = Some(rec);
            }
            _ => unreachable!("never queued"),
        }
    }

    /// The cache may hold half a turn: rebuild it next time.
    fn reset_slot(&mut self, key: &SessionKey) {
        if let Some(slot) = self.slots.get(key) {
            slot.state.open_turn = None;
            slot.reset(&mut self.ctx);
        }
    }

    // -- Turns --------------------------------------------------------------

    /// The caller interrupted before the turn began: keep what they said.
    fn skip_turn(&mut self, env: &Env<'a>, conv: &Conversation, input: TurnInput, sink: &EventSink) -> Result<(), Error> {
        if let Some(slot) = self.slots.get(&conv.key) {
            slot.state.reply = None;
        }
        if let Some(results) = &input.results {
            lock_chat(&conv.chat).add_results(results);
        } else if !matches!(env.config.response_mode, ResponseMode::Tts | ResponseMode::LiveAsr) {
            let msg = user_msg_from(env, &input)?;
            lock_chat(&conv.chat).add_user(msg);
        }
        let _ = sink.chunk(TEXT_END.to_string());
        Ok(())
    }

    /// Plan a turn: go back to what the cache already covers and list what
    /// is left to decode up to the reply.
    fn begin(&mut self, conv: Conversation, env: Env<'a>, input: &TurnInput, sink: EventSink, cancel: Arc<AtomicBool>) -> Result<(), Error> {
        let started = Instant::now();
        let config = env.config.clone();
        let mode = config.response_mode;
        let slot = self.slots.get(&conv.key).expect("acquired");
        let seq = slot.seq;
        let mut job = Job {
            env,
            seq,
            sink: Some(sink),
            cancel,
            phase: Phase::Reading,
            todo: VecDeque::new(),
            n_past: 0,
            rewrites: false,
            beginning: None,
            speech: None,
            msgs: Vec::new(),
            epoch: 0,
            rec: None,
            started,
            n_reused: 0,
            n_prompt: 0,
            prefill_ms: 0,
            n_reply: 0,
            finished: false,
            conv,
        };
        let env = &job.env;

        if mode == ResponseMode::LiveAsr {
            return Err(Error::Execution(
                "response_mode \"live_asr\" takes Audio frames and stream controls, not text turns".into(),
            ));
        }
        if mode == ResponseMode::Tts {
            if input.audio.is_some() {
                return Err(Error::Execution("response_mode \"tts\" speaks text input; got Audio".into()));
            }
            slot.reset(&mut self.ctx);
            let text = super::audio::scrub_marker(&input.text);
            if text.trim().is_empty() {
                return job.sink.expect("set above").chunk(TEXT_END.to_string());
            }
            let prompt = env.template.render_tts(&text, config.tts_language.as_deref(), config.tts_voice.as_deref())?;
            job.speech = Some((prompt, MtmdAudioOutMode::Auto));
            self.jobs.push(job);
            return Ok(());
        }
        if let Some(results) = &input.results {
            let go_on = lock_chat(&job.conv.chat).add_results(results);
            if !go_on || slot.state.open_turn.is_some() {
                return Ok(()); // the model sees them in a later turn
            }
        } else if !input.stream_end && slot.state.open_turn.is_some() {
            return Err(Error::Execution(
                "an audio turn is being streamed for this session; send {\"kind\": \"audio_stream_end\"} first".into(),
            ));
        }
        // A new turn closes the previous reply's barge-in window.
        slot.state.reply = None;

        let (tools, choice) = (job.conv.settings.tools_json.as_ref(), config.tool_choice.as_ref());
        let (mut msgs, epoch) = {
            let chat = lock_chat(&job.conv.chat);
            (chat.messages.clone(), chat.epoch)
        };
        let mut rec = ReplyRecord::new(config.barge_in_checkpoint_ms);

        // 1. The cache, up to the end of the user's turn.
        let base = if input.stream_end {
            let open = slot.state.open_turn.take().ok_or_else(|| {
                Error::Execution("audio_stream_end without an open audio turn for this session".into())
            })?;
            let (user, synced, base) = super::audio_turn::close(env, slot, &mut self.ctx, open, &msgs, tools, choice)?;
            rec.pre = slot.find_checkpoint(&base).cloned();
            msgs.push(user);
            job.n_past = synced.n_past;
            job.n_reused = synced.reused;
            base
        } else {
            if input.results.is_none() {
                msgs.push(user_msg_from(env, input)?);
            }
            let base = Label::new(
                env.template.render_or_fallback(env.model, &msgs, false, tools, choice)?,
                clips_of(&msgs),
            );
            let covered = rewind(slot, &mut self.ctx, &base);
            job.n_past = covered.n_past;
            job.n_reused = covered.n_past;
            let (mut text, clips) = (&base.text[covered.text_len..], &base.clips[covered.clips..]);
            let mut start = covered.n_past == 0;
            if start && self.prompts.enabled() {
                let beginning = env.template.beginning(env.model, &msgs, tools, choice);
                if let Some(b) = beginning.filter(|b| base.text.starts_with(b.as_str())) {
                    let tokens = tokenize(env.model, &b, true)?;
                    if tokens.len() >= MIN_SHARED_TOKENS && b.len() < text.len() {
                        text = &text[b.len()..];
                        start = false;
                        let b: Arc<str> = b.into();
                        job.todo.push_back(Op::Tokens(tokens));
                        job.todo.push_back(Op::Share(b.clone()));
                        job.beginning = Some(b);
                    }
                }
            }
            if !text.is_empty() {
                job.todo.push_back(if clips.is_empty() {
                    Op::Tokens(tokenize(env.model, text, start)?)
                } else {
                    Op::Media { text: text.to_string(), clips: clips.to_vec(), start }
                });
            }
            job.rewrites = !mode.speaks() && env.template.rewrites_replies(env.model, &msgs, tools, choice);
            if env.trims || mode.speaks() || !clips.is_empty() {
                job.todo.push_back(Op::Mark { label: base.clone(), keep: Keep::BeforeReply });
            } else if job.rewrites && input.results.is_none() {
                job.todo.push_back(Op::Mark { label: base.clone(), keep: Keep::IfWorth });
            }
            // Else a text turn does without the snapshot: a barge-in goes
            // back to the last one before the turn. So does the next turn if
            // this is the reply to a tool's result, as the template rewrites
            // the replies before it too.
            base
        };

        // 2. The opening of the reply.
        let full = env.template.render_or_fallback(env.model, &msgs, true, tools, choice)?;
        let gen_prompt = full
            .strip_prefix(base.text.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::Execution("chat template: the generation prompt is not a suffix of the conversation".into())
            })?;
        if mode.speaks() {
            let out_mode = match mode {
                ResponseMode::Mixed => MtmdAudioOutMode::Mixed,
                ResponseMode::Audio => MtmdAudioOutMode::Audio,
                _ => MtmdAudioOutMode::Auto,
            };
            // The speech pipeline feeds the generation prompt itself and appends
            // the reply's opening token (`<|mixed_start|>` / `<|audio_start|>`).
            job.speech = Some((gen_prompt.to_string(), out_mode));
        } else {
            // LFM3-Audio's text-chat recipe is no system prompt plus an empty
            // think block, so prefill one in exactly that case (see
            // `audio_switch_biases`). A no-op for other vocabularies.
            let has_system = msgs.first().is_some_and(|m| m.role == "system");
            let mut opening = gen_prompt.to_string();
            if !has_system && !audio_switch_biases(env.model).is_empty() {
                opening.push_str("<think></think>");
            }
            job.todo.push_back(Op::Tokens(tokenize(env.model, &opening, false)?));
        }
        job.n_prompt = job.todo.iter().map(|op| if let Op::Tokens(t) = op { t.len() as i32 } else { 0 }).sum();
        if job.n_past + job.n_prompt >= self.limits.context {
            return Err(Error::Execution(format!(
                "the conversation needs {} tokens, but context_size is {}",
                job.n_past + job.n_prompt,
                self.limits.context
            )));
        }

        // The user's turn stays in history whatever happens to the reply.
        if input.results.is_none() {
            let mut chat = lock_chat(&job.conv.chat);
            if chat.epoch == epoch {
                chat.add_user(msgs.last().expect("pushed above").clone());
            }
        }
        debug!(
            session = %job.conv.key,
            history_messages = msgs.len() - 1,
            reused = job.n_reused,
            to_read = job.n_prompt,
            "llama.cpp worker: turn started"
        );
        job.epoch = epoch;
        job.msgs = msgs;
        job.rec = Some(rec);
        self.jobs.push(job);
        Ok(())
    }

    // -- One round ----------------------------------------------------------

    fn advance(&mut self) -> bool {
        if self.jobs.is_empty() {
            return false;
        }
        self.round = self.round.wrapping_add(1);
        for i in 0..self.jobs.len() {
            if self.jobs[i].cancelled() {
                self.interrupt(i);
            }
        }
        for i in 0..self.jobs.len() {
            self.take_beginning(i);
        }
        self.each(|w, i| w.settle(i));
        self.read_one_clip();
        self.decode_together();
        self.each(|w, i| w.settle(i));
        self.each(|w, i| w.speak(i));
        self.jobs.retain(|j| !j.finished);
        true
    }

    /// Run `f` on every unfinished job; a failure ends that job only.
    fn each(&mut self, mut f: impl FnMut(&mut Self, usize) -> Result<(), Error>) {
        for i in 0..self.jobs.len() {
            if !self.jobs[i].finished {
                if let Err(e) = f(self, i) {
                    self.fail(i, e);
                }
            }
        }
    }

    fn fail(&mut self, i: usize, e: Error) {
        let job = &mut self.jobs[i];
        error!(session = %job.conv.key, "llama.cpp worker: generation failed: {}", e);
        job.finished = true;
        // A turn that never got to its reply didn't happen.
        if matches!(job.phase, Phase::Reading) && job.rec.is_some() {
            let mut chat = lock_chat(&job.conv.chat);
            if chat.epoch == job.epoch && chat.messages.len() == job.msgs.len() {
                chat.messages.pop();
            }
        }
        if let Some(sink) = job.sink.take() {
            let _ = sink.send(TurnEvent::Error(e));
        }
        let key = job.conv.key.clone();
        self.reset_slot(&key);
    }

    /// Take over the common beginning of job `i` if it has been read, or let
    /// the job read it unless another one is doing so.
    fn take_beginning(&mut self, i: usize) {
        let Some(text) = self.jobs[i].beginning.clone().filter(|_| !self.jobs[i].finished) else {
            return;
        };
        if let Some(n_past) = self.prompts.give(&mut self.ctx, &text, self.jobs[i].seq) {
            let job = &mut self.jobs[i];
            job.beginning = None;
            // Reading and sharing it.
            job.todo.drain(..2);
            job.n_past = n_past;
            job.n_reused = n_past;
            job.n_prompt -= n_past;
            if let Some(slot) = self.slots.get(&job.conv.key).filter(|_| job.env.trims) {
                slot.push_checkpoint(Checkpoint::mark(Label::new(text.to_string(), Vec::new()), n_past));
            }
            return;
        }
        let being_read = self.jobs.iter().any(|j| {
            !j.finished && j.beginning.is_none() && matches!(j.todo.get(1), Some(Op::Share(t)) if *t == text)
        });
        if !being_read {
            self.jobs[i].beginning = None;
        }
    }

    /// The caller interrupted or hung up: stop here. A barge-in request
    /// decides later what of the reply to keep.
    fn interrupt(&mut self, i: usize) {
        let job = &mut self.jobs[i];
        let Some(sink) = job.sink.take() else {
            return; // the reply is complete, only its closing is left
        };
        info!(session = %job.conv.key, "llama.cpp worker: reply interrupted");
        let mut rest = None;
        let reply = match std::mem::replace(&mut job.phase, Phase::Closing) {
            Phase::Writing(w) => {
                // Already sent, so it belongs into the cache too.
                rest = Some(w.next);
                job.n_reply = w.n_tokens;
                w.out.finish(End::Interrupted, &sink)
            }
            Phase::Speaking(s) => {
                job.n_reply = s.n_steps;
                s.finish(&job.env, &mut self.ctx, &sink, job.rec.as_mut(), true)
            }
            Phase::Reading | Phase::Closing => Ok(ReplyText::default()),
        };
        let _ = sink.chunk(TEXT_END.to_string());
        if let Some(rec) = job.rec.as_mut() {
            // The caller may be gone; what was written is still known.
            let reply = reply.unwrap_or_default();
            rec.text = reply.text;
            rec.calls = reply.calls;
        }
        job.todo.clear();
        job.speech = None;
        match rest {
            Some(token) => job.todo.push_back(Op::Tokens(vec![token])),
            None => self.done(i),
        }
    }

    /// The turn is over and its sequence idle.
    fn done(&mut self, i: usize) {
        let job = &mut self.jobs[i];
        job.finished = true;
        if let Some(slot) = self.slots.get(&job.conv.key) {
            slot.state.reply = job.rec.take();
        }
    }

    /// Pass the points reached, and move on to the reply when the prompt is
    /// read (text replies move on in [`Self::decode_together`]).
    fn settle(&mut self, i: usize) -> Result<(), Error> {
        loop {
            let job = &mut self.jobs[i];
            match job.todo.front() {
                Some(Op::Tokens(t)) if t.is_empty() => {
                    job.todo.pop_front();
                }
                Some(Op::Mark { .. }) => {
                    let Some(Op::Mark { label, keep }) = job.todo.pop_front() else { unreachable!() };
                    let n_past = job.n_past;
                    self.mark(i, label, keep, n_past);
                }
                Some(Op::Share(_)) => {
                    let Some(Op::Share(text)) = job.todo.pop_front() else { unreachable!() };
                    self.prompts.keep(&mut self.ctx, text, job.seq, job.n_past);
                }
                Some(_) => return Ok(()),
                None => break,
            }
        }
        let job = &mut self.jobs[i];
        match job.phase {
            Phase::Closing => self.done(i),
            Phase::Reading => {
                if let Some((prompt, out_mode)) = job.speech.take() {
                    job.prefill_ms = job.started.elapsed().as_millis() as u64;
                    let s = Speaker::start(&job.env, &mut self.ctx, job.seq, &prompt, job.n_past, out_mode)?;
                    job.phase = Phase::Speaking(Box::new(s));
                }
            }
            Phase::Writing(_) | Phase::Speaking(_) => {}
        }
        Ok(())
    }

    fn mark(&mut self, i: usize, label: Label, keep: Keep, n_past: i32) {
        let job = &mut self.jobs[i];
        let Some(slot) = self.slots.get(&job.conv.key) else { return };
        let exact = n_past == job.n_past;
        if keep == Keep::Never {
            if exact {
                slot.set_live(label, n_past);
            }
            return;
        }
        let cp = if job.env.trims {
            Checkpoint::mark(label.clone(), n_past)
        } else {
            if keep == Keep::IfWorth {
                let repeat = (n_past - slot.last_checkpoint_before(n_past)).max(0) as usize;
                if self.ctx.state_seq_get_size_ext(job.seq, 1) > repeat * STATE_BYTES_PER_TOKEN {
                    slot.set_live(label, n_past);
                    return;
                }
            }
            let t = Instant::now();
            let cp = Checkpoint::take(&mut self.ctx, job.seq, label.clone(), n_past);
            self.stats.saves += 1;
            self.stats.save_bytes += cp.state_bytes() as u64;
            self.stats.save_us += t.elapsed().as_micros() as u64;
            cp
        };
        if keep == Keep::BeforeReply {
            if let Some(rec) = job.rec.as_mut() {
                rec.pre = Some(cp.clone());
            }
        }
        slot.push_checkpoint(cp);
        if exact {
            slot.set_live(label, n_past);
        }
    }

    /// Encode and decode one audio clip of a prompt.
    fn read_one_clip(&mut self) {
        let Some(i) = self
            .jobs
            .iter()
            .position(|j| !j.finished && matches!(j.todo.front(), Some(Op::Media { .. })))
        else {
            return;
        };
        let job = &mut self.jobs[i];
        let Some(Op::Media { text, clips, start }) = job.todo.pop_front() else { unreachable!() };
        let r = match job.env.mtmd {
            Some(m) => {
                eval_with_media(m, &mut self.ctx, &text, &clips, job.n_past, job.seq, start, self.limits.batch as u32)
            }
            None => Err(Error::Execution("audio in history needs mmproj_path".into())),
        };
        match r {
            Ok(n_past) => {
                self.touch(i);
                self.jobs[i].n_prompt += n_past - self.jobs[i].n_past;
                self.jobs[i].n_past = n_past;
            }
            Err(e) => self.fail(i, e),
        }
    }

    /// The sequence moves on from the place it was labelled with.
    fn touch(&mut self, i: usize) {
        if let Some(slot) = self.slots.get(&self.jobs[i].conv.key) {
            slot.leave();
        }
    }

    /// One decode for everyone: a token per reply, pieces of the prompts.
    fn decode_together(&mut self) {
        let mut writing = Vec::new();
        let mut reading = Vec::new();
        for (i, j) in self.jobs.iter().enumerate().filter(|(_, j)| !j.finished) {
            match j.phase {
                Phase::Writing(_) => writing.push(i),
                Phase::Reading | Phase::Closing if j.readable() > 0 => reading.push(i),
                _ => {}
            }
        }
        // More replies than fit into a batch take turns.
        if writing.len() > self.limits.batch {
            let shift = self.round % writing.len();
            writing.rotate_left(shift);
            writing.truncate(self.limits.batch);
        }

        let room = self.limits.batch - writing.len();
        let budget = if writing.is_empty() { room } else { room.min(self.limits.prompt_step) };
        let wants: Vec<usize> = reading.iter().map(|&i| self.jobs[i].readable()).collect();
        let mut plan: Vec<(usize, usize)> = writing.into_iter().map(|i| (i, 1)).collect();
        plan.extend(reading.into_iter().zip(share_budget(&wants, budget)).filter(|p| p.1 > 0));
        if plan.is_empty() {
            return;
        }
        // Some cache layouts can only batch neighbouring sequences in order.
        plan.sort_by_key(|p| self.jobs[p.0].seq);

        if self.tap.is_some() {
            for one in plan {
                self.decode(&[one]);
            }
        } else {
            self.decode(&plan);
        }
    }

    /// Decode `plan` (job, number of tokens) and sample where a reply goes on.
    fn decode(&mut self, plan: &[(usize, usize)]) {
        self.batch.clear();
        let mut rows = Vec::with_capacity(plan.len());
        for &(i, n) in plan {
            let job = &self.jobs[i];
            let mut pos = job.n_past;
            let last = match &job.phase {
                Phase::Writing(w) => {
                    self.batch.add(w.next, pos, &[job.seq], true).expect("the plan fits the batch");
                    #[cfg(test)]
                    super::kv_session::trace::put(job.seq, pos, w.next.0, true);
                    true
                }
                _ => {
                    let last = job.reply_follows(n);
                    let tokens = job.todo.iter().filter_map(|o| if let Op::Tokens(t) = o { Some(t) } else { None }).flatten();
                    for (k, &token) in tokens.take(n).enumerate() {
                        self.batch
                            .add(token, pos, &[job.seq], last && k == n - 1)
                            .expect("the plan fits the batch");
                        #[cfg(test)]
                        super::kv_session::trace::put(job.seq, pos, token.0, false);
                        pos += 1;
                    }
                    last
                }
            };
            rows.push(last.then(|| self.batch.n_tokens() - 1));
        }

        let t = Instant::now();
        let result = self.ctx.decode(&mut self.batch);
        self.stats.decodes += 1;
        self.stats.decode_us += t.elapsed().as_micros() as u64;
        if let Err(e) = result {
            // The held beginnings' cells may be all that is missing.
            if matches!(e, DecodeError::NoKvCacheSlot) && self.prompts.clear(&mut self.ctx) {
                return self.decode(plan);
            }
            if matches!(e, DecodeError::NoKvCacheSlot) && plan.len() > 1 {
                // Someone doesn't fit: find out who.
                for &one in plan {
                    self.decode(&[one]);
                }
                return;
            }
            for &(i, _) in plan {
                self.fail(i, Error::Execution(format!("decode: {e}")));
            }
            return;
        }

        // Sampling first: the logits are gone with the next decode.
        for (&(i, n), row) in plan.iter().zip(rows) {
            self.touch(i);
            self.consume(i, n);
            if let Some(row) = row {
                let t = Instant::now();
                let r = self.go_on(i, row);
                self.stats.sample_us += t.elapsed().as_micros() as u64;
                if let Err(e) = r {
                    self.fail(i, e);
                }
            }
        }
    }

    /// Account for `n` decoded tokens of job `i`.
    fn consume(&mut self, i: usize, mut n: usize) {
        if let Phase::Writing(w) = &mut self.jobs[i].phase {
            w.n_tokens += 1;
            self.jobs[i].n_past += 1;
            self.stats.reply_tokens += 1;
            return;
        }
        self.stats.prompt_tokens += n as u64;
        let end = self.jobs[i].n_past + n as i32;
        let mut pos = self.jobs[i].n_past;
        self.jobs[i].n_past = end;
        while n > 0 {
            match self.jobs[i].todo.front_mut().expect("the plan came from here") {
                Op::Tokens(t) => {
                    let k = n.min(t.len());
                    t.drain(..k);
                    n -= k;
                    pos += k as i32;
                    if t.is_empty() {
                        self.jobs[i].todo.pop_front();
                    }
                }
                _ => {
                    // Passed on the way (only where points are free).
                    if let Some(Op::Mark { label, keep }) = self.jobs[i].todo.pop_front() {
                        self.mark(i, label, keep, pos);
                    }
                }
            }
        }
    }

    /// Sample the next token of a reply from `row` of the last decode.
    fn go_on(&mut self, i: usize, row: i32) -> Result<(), Error> {
        let job = &mut self.jobs[i];
        let tap = job.env.config.activation_tap;
        let sink = job.sink.as_ref().ok_or_else(|| Error::Execution("reply without a caller".into()))?;
        let mut snapshot = |phase: &'static str, n: u32| {
            let (Some(t), Some(cap)) = (tap, self.tap.as_deref_mut()) else { return };
            if let Some(snap) = snapshot_last_token_hidden(cap, t.layer, phase, n, job.started) {
                let _ = sink.send(TurnEvent::Tap(snap));
            }
        };

        if let Phase::Reading = job.phase {
            job.prefill_ms = job.started.elapsed().as_millis() as u64;
            snapshot("input", 0);
            // A speech-capable model must not open an audio reply in text mode.
            let sampler = Sampler::new(&job.env, &audio_switch_biases(job.env.model));
            job.phase = Phase::Writing(Writer { sampler, out: TextOut::new(&job.env), next: LlamaToken(0), n_tokens: 0 });
        } else if let Phase::Writing(w) = &job.phase {
            let every = tap.map_or(0, |t| t.every_n_tokens);
            if every > 0 && w.n_tokens % every == 0 {
                snapshot("response", w.n_tokens);
            }
        }
        let Phase::Writing(w) = &mut job.phase else {
            return Err(Error::Execution("nothing to sample for".into()));
        };
        if w.n_tokens >= job.env.config.max_tokens {
            return self.complete(i, End::CutOff);
        }
        if job.n_past + 1 >= self.limits.context {
            warn!(session = %job.conv.key, context_size = self.limits.context, "reply ends: the session's context is full");
            return self.complete(i, End::CutOff);
        }
        let token = w.sampler.sample(&self.ctx, row)?;
        if job.env.model.is_eog_token(token) {
            return self.complete(i, End::Finished);
        }
        w.next = token;
        let before = w.out.text().len();
        // A closed channel is noticed as an interruption next round.
        let _ = w.out.push_bytes(&visible_piece(job.env.model, token)?, sink);
        if w.out.text().len() > before {
            if let Some(rec) = job.rec.as_mut() {
                rec.first_output_at.get_or_insert_with(Instant::now);
            }
        }
        Ok(())
    }

    /// One step of a spoken reply.
    fn speak(&mut self, i: usize) -> Result<(), Error> {
        let job = &mut self.jobs[i];
        let (Phase::Speaking(s), Some(sink)) = (&mut job.phase, job.sink.as_ref()) else {
            return Ok(());
        };
        let over = match s.step(&job.env, &mut self.ctx, sink, job.rec.as_mut()) {
            Ok(over) => over,
            Err(_) if sink.is_closed() => return Ok(()), // an interruption
            Err(e) => return Err(e),
        };
        if let Some(slot) = self.slots.get(&job.conv.key) {
            slot.leave();
        }
        if over {
            self.complete(i, End::Finished)?;
        }
        Ok(())
    }

    /// The reply is complete: put it into history, let the caller go, and
    /// close it in the cache together with the next decodes.
    /// (`end` is for written replies; a speaker knows its own.)
    fn complete(&mut self, i: usize, end: End) -> Result<(), Error> {
        let job = &mut self.jobs[i];
        let Some(sink) = job.sink.take() else { return Ok(()) };
        let (reply, spoke) = match std::mem::replace(&mut job.phase, Phase::Closing) {
            Phase::Writing(w) => {
                job.n_reply = w.n_tokens;
                (w.out.finish(end, &sink)?, false)
            }
            Phase::Speaking(s) => {
                job.n_reply = s.n_steps;
                let reply = s.finish(&job.env, &mut self.ctx, &sink, job.rec.as_mut(), false)?;
                job.n_past = seq_end(&self.ctx, job.seq);
                (reply, job.rec.as_ref().is_some_and(|r| r.spoke))
            }
            Phase::Reading | Phase::Closing => (ReplyText::default(), false),
        };
        let first_output_ms = job
            .rec
            .as_ref()
            .and_then(|r| r.first_output_at)
            .map(|t| t.saturating_duration_since(job.started).as_millis() as u64);
        info!(
            session = %job.conv.key,
            n_decoded = job.n_prompt,
            n_reused = job.n_reused,
            n_response_tokens = job.n_reply,
            prefill_ms = job.prefill_ms,
            first_output_ms = ?first_output_ms,
            elapsed_ms = job.started.elapsed().as_millis() as u64,
            "llama.cpp worker: generation complete"
        );

        let ReplyText { text, calls, written } = reply;
        let called = !calls.is_empty();
        let mut close = None;
        if let Some(rec) = job.rec.as_mut() {
            rec.text = text.clone();
            rec.calls = calls.clone();
            if !text.is_empty() || spoke || called {
                // Around calls, the template sets the space.
                let text = if called { text.trim() } else { &text };
                let msg = ChatMsg { calls, ..ChatMsg::text("assistant", text) };
                let mut chat = lock_chat(&job.conv.chat);
                if chat.epoch == job.epoch {
                    chat.messages.push(msg.clone());
                    rec.committed = true;
                    rec.assistant_index = chat.messages.len() - 1;
                    close = Some(msg);
                }
            }
        }
        // History is up to date: the caller's stream may end.
        sink.chunk(TEXT_END.to_string())?;
        drop(sink);

        // With results to come, the next prompt is still in the same turn,
        // whose replies no template rewrites.
        let Some(mut msg) = close.filter(|m| !job.rewrites || m.calls.iter().any(|c| c.awaited || c.failed)) else {
            self.done(i);
            return Ok(());
        };
        let (env, tools) = (&job.env, job.conv.settings.tools_json.as_ref());
        let choice = env.config.tool_choice.as_ref();
        let closing = if called {
            // The cache holds the calls as the model wrote them, which the
            // template may write differently. Then the next turn reads them
            // again, without the results, which are not in the cache yet.
            msg.calls.iter_mut().for_each(|c| c.result = None);
            let opening = env.template.render_or_fallback(env.model, &job.msgs, true, tools, choice)?;
            job.msgs.push(msg);
            let whole = env.template.render_or_fallback(env.model, &job.msgs, false, tools, choice)?;
            let Some(rest) = whole.strip_prefix(&(opening + &written)) else {
                debug!(session = %job.conv.key, "the template writes these calls differently; not kept in the cache");
                self.done(i);
                return Ok(());
            };
            rest.to_string()
        } else {
            let closing = env.template.assistant_closing(env.model, &job.msgs, tools, choice)?;
            job.msgs.push(msg);
            closing
        };
        let label = Label::new(
            env.template.render_or_fallback(env.model, &job.msgs, false, tools, choice)?,
            clips_of(&job.msgs),
        );
        let keep = if job.rewrites {
            Keep::Never
        } else if env.config.response_mode.speaks() || !label.clips.is_empty() {
            Keep::Always
        } else {
            Keep::IfWorth
        };
        job.todo.push_back(Op::Tokens(tokenize(env.model, &closing, false)?));
        job.todo.push_back(Op::Mark { label, keep });
        Ok(())
    }

    fn report(&self) -> Value {
        let s = &self.stats;
        let ms = |us: u64| us as f64 / 1000.0;
        json!({
            "kind": "stats",
            "sessions_cached": self.slots.len(),
            "sessions_evicted": self.slots.evictions,
            "prompts_shared": self.prompts.given,
            "turns_running": self.jobs.len(),
            "turns_waiting": self.queue.len(),
            "decodes": s.decodes,
            "prompt_tokens": s.prompt_tokens,
            "reply_tokens": s.reply_tokens,
            "decode_ms": ms(s.decode_us),
            "sample_ms": ms(s.sample_us),
            "rollback_points": { "saved": s.saves, "bytes": s.save_bytes, "ms": ms(s.save_us) },
        })
    }
}

/// Split `budget` tokens over prompts that want `wants`, oldest first. A
/// quarter goes to the oldest, so nobody starves; the rest to the shortest
/// first, which gets the most callers answered soonest.
fn share_budget(wants: &[usize], budget: usize) -> Vec<usize> {
    let mut got = vec![0; wants.len()];
    let mut left = budget;
    if let Some(&first) = wants.first() {
        got[0] = first.min(budget.div_ceil(4));
        left -= got[0];
    }
    let mut order: Vec<usize> = (0..wants.len()).collect();
    order.sort_by_key(|&i| wants[i]);
    for i in order {
        let n = (wants[i] - got[i]).min(left);
        got[i] += n;
        left -= n;
    }
    got
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_prompts_go_first_and_the_oldest_always_moves() {
        assert_eq!(share_budget(&[], 256), Vec::<usize>::new());
        assert_eq!(share_budget(&[1000], 256), vec![256]);
        // The long old prompt keeps moving, the short ones finish now.
        assert_eq!(share_budget(&[1000, 20, 30], 256), vec![206, 20, 30]);
        assert_eq!(share_budget(&[1000, 150, 100], 256), vec![64, 92, 100]);
        assert_eq!(share_budget(&[10, 10], 0), vec![0, 0]);
        // Never more than wanted, never more than the budget.
        for budget in [1, 7, 64, 500] {
            let wants = [3, 400, 90, 1, 60];
            let got = share_budget(&wants, budget);
            assert!(got.iter().zip(wants).all(|(g, w)| *g <= w));
            assert_eq!(got.iter().sum::<usize>(), budget.min(wants.iter().sum()));
        }
    }

    #[test]
    fn argmax_skips_forbidden_tokens() {
        let mut logits = vec![0.0f32; 1000];
        logits[700] = 5.0;
        logits[300] = 4.0;
        logits[301] = 4.0;
        assert_eq!(argmax(&logits, &[]), 700);
        assert_eq!(argmax(&logits, &[LlamaToken(700)]), 300);
    }
}
