//! Streamed user turns (`audio_turns: "stream"`).
//!
//! The first `Audio` frame of a turn brings the session's cache to the start
//! of the user's message (`…<|im_start|>user\n`), then opens an
//! [`MtmdAudioStream`] without a prompt — upstream's "rows of a chat turn":
//! the audio markers plus encoder rows, decoded as the frames arrive. At
//! `audio_stream_end` the rest of the user's message is decoded and the turn
//! continues like a clip turn, so the reply starts right after the user
//! stops instead of after encoding their whole utterance.

use std::sync::Arc;

use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch_ext::LlamaBatchExt;
use llama_cpp_4::mtmd::{MtmdAudioStream, MtmdStreamStep};
use remotemedia_plugin_sdk::types::Error;
use serde_json::Value;
use tracing::{debug, info};

use super::audio::{media_marker, StreamResampler};
use super::generation::{clips_of, ChatMsg, Env, RawAudio, SessionSlot, SENTINEL};
use super::kv_session::{decode_rows, decode_text, sync_prompt, Checkpoint, Label, Synced};

/// A user turn whose audio is still arriving.
pub(crate) struct OpenTurn<'a> {
    stream: MtmdAudioStream<'a>,
    resampler: StreamResampler,
    batch: LlamaBatchExt,
    /// The turn's audio at the encoder rate, for history / rebuilds.
    pcm: Vec<f32>,
    /// End of what is decoded so far.
    n_past: i32,
    /// The cached conversation up to the user's content.
    prefix: Label,
    reused: i32,
    started: std::time::Instant,
    /// Rows decoded while the audio was arriving.
    rows_streamed: i64,
}

/// Feed one frame of the session's user turn, opening the turn first.
/// `carried`: audio at the encoder rate that the turn starts with, when it
/// is opened (a reopened turn's earlier speech).
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_frame<'a>(
    env: &Env<'a>,
    slot: &mut SessionSlot<'a>,
    ctx: &mut LlamaContext,
    history: &[ChatMsg],
    audio: &RawAudio,
    carried: Option<&[f32]>,
    tools_json: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<(), Error> {
    let seq = slot.seq;
    if slot.state.open_turn.is_none() {
        let mut turn = open(env, slot, ctx, history, audio, tools_json, tool_choice)?;
        if let Some(pcm) = carried.filter(|p| !p.is_empty()) {
            turn.pcm.extend_from_slice(pcm);
            if !turn.stream.push(pcm) {
                return Err(Error::Execution("audio turn: the stream has ended".into()));
            }
            pump(&mut turn, ctx, seq)?;
        }
        slot.state.open_turn = Some(turn);
    }
    let turn = slot.state.open_turn.as_mut().expect("opened above");
    if !turn.resampler.matches(audio.sample_rate, audio.channels) {
        return Err(Error::Execution(format!(
            "audio format changed mid-turn ({} Hz / {} ch)",
            audio.sample_rate, audio.channels
        )));
    }
    let pcm = turn.resampler.push(&audio.samples)?;
    turn.pcm.extend_from_slice(&pcm);
    if !turn.stream.push(&pcm) {
        return Err(Error::Execution("audio turn: the stream has ended".into()));
    }
    pump(turn, ctx, seq).map(|_| ())
}

/// Abandon the session's open turn (too short to be speech). The cache is
/// re-synced from its checkpoints by the next turn.
pub(crate) fn drop_turn(slot: &mut SessionSlot<'_>) -> bool {
    slot.state.open_turn.take().is_some()
}

#[allow(clippy::too_many_arguments)]
fn open<'a>(
    env: &Env<'a>,
    slot: &mut SessionSlot<'a>,
    ctx: &mut LlamaContext,
    history: &[ChatMsg],
    audio: &RawAudio,
    tools_json: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<OpenTurn<'a>, Error> {
    let mtmd = env
        .mtmd
        .ok_or_else(|| Error::Execution("audio turns need mmproj_path".into()))?;
    let mut msgs = history.to_vec();
    msgs.push(ChatMsg::text("user", SENTINEL));
    let rendered = env
        .template
        .render_or_fallback(env.model, &msgs, false, tools_json, tool_choice)?;
    let (prefix, _) = rendered
        .split_once(SENTINEL)
        .ok_or_else(|| Error::Execution("chat template dropped the user's message".into()))?;
    let prefix = Label::new(prefix.to_string(), clips_of(history));
    let Synced { n_past, reused } = sync_prompt(slot, ctx, env.model, Some(mtmd), &prefix, env.config.batch_size)?;

    let stream = MtmdAudioStream::new(mtmd, env.model, &[], env.config.stream_step_ms.map(|ms| ms as i32))
        .map_err(|e| Error::Execution(format!("audio turn: open stream: {e}")))?;
    let rate_out = u32::try_from(mtmd.audio_sample_rate()).unwrap_or(16_000);
    debug!(seq = slot.seq, n_past, reused, "audio turn: opened");
    Ok(OpenTurn {
        stream,
        resampler: StreamResampler::new(audio.sample_rate, audio.channels, rate_out)?,
        batch: LlamaBatchExt::new(ctx).map_err(|e| Error::Execution(format!("audio turn: batch: {e}")))?,
        pcm: Vec::new(),
        n_past,
        prefix,
        reused,
        started: std::time::Instant::now(),
        rows_streamed: 0,
    })
}

/// Decode whatever rows the stream has ready. `true` once it has ended.
fn pump(turn: &mut OpenTurn<'_>, ctx: &mut LlamaContext, seq: i32) -> Result<bool, Error> {
    loop {
        // Chat-turn rows carry no text: nothing is sampled, `last_token` unused.
        let step = turn
            .stream
            .step(None)
            .map_err(|e| Error::Execution(format!("audio turn: stream step: {e}")))?;
        match step {
            MtmdStreamStep::NeedAudio => return Ok(false),
            MtmdStreamStep::Ended => return Ok(true),
            MtmdStreamStep::Rows(n) => {
                turn.rows_streamed += n as i64;
                turn.n_past = decode_rows(ctx, &mut turn.batch, turn.stream.rows(), turn.stream.n_embd(), turn.n_past, seq)?;
            }
        }
    }
}

/// End of the user's turn: encode and decode the remaining audio and the
/// rest of the user's message. Returns the user's message, where the cache
/// stands, and its label (the conversation up to the reply).
pub(crate) fn close<'a>(
    env: &Env<'a>,
    slot: &mut SessionSlot<'a>,
    ctx: &mut LlamaContext,
    mut turn: OpenTurn<'a>,
    history: &[ChatMsg],
    tools_json: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<(ChatMsg, Synced, Label), Error> {
    let seq = slot.seq;
    let t_close = std::time::Instant::now();
    let rows_before = turn.rows_streamed;
    let tail = turn.resampler.finish()?;
    turn.pcm.extend_from_slice(&tail);
    turn.stream.push(&tail);
    turn.stream.flush(true);
    while !pump(&mut turn, ctx, seq)? {}
    let streamed_ms = turn.started.elapsed().as_millis() as u64;
    let flush_ms = t_close.elapsed().as_millis() as u64;
    let rows_at_close = turn.rows_streamed - rows_before;

    let clip = Arc::new(std::mem::take(&mut turn.pcm));
    let user = ChatMsg { role: "user".into(), content: media_marker().to_string(), audio: vec![clip] };
    let mut msgs = history.to_vec();
    msgs.push(user.clone());
    let base = Label::new(
        env.template.render_or_fallback(env.model, &msgs, false, tools_json, tool_choice)?,
        clips_of(&msgs),
    );

    // The cache holds `prefix` + the streamed audio. If the history is
    // unchanged since the turn opened, only the rest of the message is left.
    let rest = base
        .text
        .strip_prefix(turn.prefix.text.as_str())
        .and_then(|r| r.strip_prefix(media_marker()))
        .filter(|_| turn.prefix.is_prefix_of(&base.text, &base.clips));
    let synced = match rest {
        Some(rest) => {
            let n_past = if rest.is_empty() {
                turn.n_past
            } else {
                decode_text(ctx, env.model, env.mtmd, rest, &[], turn.n_past, seq, false, env.config.batch_size)?
            };
            slot.push_checkpoint(Checkpoint::take(ctx, seq, base.clone(), n_past));
            Synced { n_past, reused: turn.reused }
        }
        None => {
            info!("audio turn: history changed while streaming; re-decoding the turn");
            sync_prompt(slot, ctx, env.model, env.mtmd, &base, env.config.batch_size)?
        }
    };
    debug!(
        seq,
        n_past = synced.n_past,
        streamed_ms,
        rows_while_streaming = rows_before,
        rows_at_close,
        flush_ms,
        close_ms = t_close.elapsed().as_millis() as u64,
        "audio turn: closed"
    );
    Ok((user, synced, base))
}
