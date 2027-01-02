//! `response_mode: "live_asr"`: streaming transcription, one live stream per
//! session (each on the session's own KV sequence).

use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch_ext::LlamaBatchExt;
use llama_cpp_4::mtmd::{MtmdAudioStream, MtmdStreamStep};
use llama_cpp_4::sampling::LlamaSampler;
use remotemedia_plugin_sdk::types::Error;
use tracing::info;

use super::audio::StreamResampler;
use super::generation::{visible_piece, Env, EventSink, RawAudio, SessionSlot, TurnEvent};
use super::kv_session::decode_rows;

/// A session's live transcription stream.
pub(crate) struct LiveAsr<'a> {
    stream: MtmdAudioStream<'a>,
    resampler: StreamResampler,
    batch: LlamaBatchExt,
    sampler: LlamaSampler,
    last_token: Option<llama_cpp_4::token::LlamaToken>,
    /// KV position of the next row in the current sequence.
    n_past: i32,
    decoder: encoding_rs::Decoder,
    /// Transcript since the last `asr_final`.
    pending_text: String,
    /// A flush was requested and its transcript has not been finalized yet.
    awaiting_final: bool,
    /// That flush ends the stream.
    ending: bool,
    /// Audio pushed so far, in encoder-rate samples.
    n_samples: u64,
    rate: u32,
    started: std::time::Instant,
}

/// Push one frame into the session's stream (opening it if needed) and
/// transcribe as far as the audio allows.
pub(crate) fn push<'a>(
    env: &Env<'a>,
    slot: &mut SessionSlot<'a>,
    ctx: &mut LlamaContext,
    audio: &RawAudio,
    sink: &EventSink,
) -> Result<(), Error> {
    let mtmd = env.mtmd.ok_or_else(|| Error::Execution("live_asr needs mmproj_path".into()))?;
    let rate_out = u32::try_from(mtmd.audio_sample_rate()).unwrap_or(16_000);
    let seq = slot.seq;

    if let Some(l) = slot.state.live.as_ref() {
        if !l.resampler.matches(audio.sample_rate, audio.channels) {
            return Err(Error::Execution(format!(
                "live_asr: audio format changed mid-stream ({} Hz / {} ch); end the stream first",
                audio.sample_rate, audio.channels
            )));
        }
    }
    if slot.state.live.is_none() {
        slot.state.live = Some(open(env, ctx, seq, audio, rate_out)?);
    }
    let l = slot.state.live.as_mut().expect("opened above");
    let pcm = l.resampler.push(&audio.samples)?;
    l.n_samples += pcm.len() as u64;
    if !l.stream.push(&pcm) {
        return Err(Error::Execution("live_asr: the stream has ended".into()));
    }
    pump(env, l, ctx, seq, sink).map(|_| ())
}

/// A pause (`end = false`) or the end of the session's stream.
pub(crate) fn control<'a>(
    env: &Env<'a>,
    slot: &mut SessionSlot<'a>,
    ctx: &mut LlamaContext,
    end: bool,
    sink: &EventSink,
) -> Result<(), Error> {
    let seq = slot.seq;
    let Some(l) = slot.state.live.as_mut() else {
        return Ok(()); // nothing streamed (yet): nothing to finalize
    };
    if end {
        let tail = l.resampler.finish()?;
        l.n_samples += tail.len() as u64;
        l.stream.push(&tail);
    }
    l.stream.flush(end);
    l.awaiting_final = true;
    l.ending = end;
    pump(env, l, ctx, seq, sink)?;
    if end {
        slot.state.live = None;
        let _ = ctx.clear_kv_cache_seq(Some(seq as u32), None, None);
    }
    Ok(())
}

fn open<'a>(
    env: &Env<'a>,
    ctx: &mut LlamaContext,
    seq: i32,
    audio: &RawAudio,
    rate_out: u32,
) -> Result<LiveAsr<'a>, Error> {
    use llama_cpp_4::model::{AddBos, Special};

    let mtmd = env.mtmd.expect("checked by the caller");
    // The "asr" template renders BOS itself, so tokenize it raw.
    let prompt = env.template.render_asr()?;
    let prompt_tokens = env
        .model
        .str_to_token_with_special(&prompt, AddBos::Never, Special::Tokenize)
        .map_err(|e| Error::Execution(format!("live_asr: tokenize asr prompt: {e}")))?;
    let stream = MtmdAudioStream::new(mtmd, env.model, &prompt_tokens, env.config.stream_step_ms.map(|ms| ms as i32))
        .map_err(|e| Error::Execution(format!("live_asr: open stream: {e}")))?;

    // Transcription is greedy, under the stream's bias (keeps LFM3 in
    // live-ASR text: no mode switches, no end of turn).
    let bias = mtmd.audio_stream_logit_bias(env.model);
    let mut chain = Vec::new();
    if !bias.is_empty() {
        chain.push(LlamaSampler::logit_bias(env.model.n_vocab(), &bias));
    }
    chain.push(LlamaSampler::greedy());

    let _ = ctx.clear_kv_cache_seq(Some(seq as u32), None, None);
    info!(seq, rate_in = audio.sample_rate, channels = audio.channels, "live_asr: stream opened");
    Ok(LiveAsr {
        stream,
        resampler: StreamResampler::new(audio.sample_rate, audio.channels, rate_out)?,
        batch: LlamaBatchExt::new(ctx).map_err(|e| Error::Execution(format!("live_asr: batch: {e}")))?,
        sampler: LlamaSampler::chain_simple(chain),
        last_token: None,
        n_past: 0,
        decoder: encoding_rs::UTF_8.new_decoder(),
        pending_text: String::new(),
        awaiting_final: false,
        ending: false,
        n_samples: 0,
        rate: rate_out,
        started: std::time::Instant::now(),
    })
}

/// Step the stream until it needs more audio or ends; decode its rows,
/// sample the transcript, stream text deltas. Returns `true` once ended.
fn pump(
    env: &Env<'_>,
    l: &mut LiveAsr<'_>,
    ctx: &mut LlamaContext,
    seq: i32,
    sink: &EventSink,
) -> Result<bool, Error> {
    loop {
        let step = l
            .stream
            .step(l.last_token)
            .map_err(|e| Error::Execution(format!("live_asr: stream step: {e}")))?;
        // `step` folds the previous token in, which is what completes a
        // flushed chunk's text.
        if l.awaiting_final && l.stream.n_rows() >= l.stream.n_rows_flushed() {
            emit_final(l, l.ending, sink)?;
        }
        match step {
            MtmdStreamStep::NeedAudio => return Ok(false),
            MtmdStreamStep::Ended => {
                // Normally the closing flush already produced the final.
                if l.awaiting_final || !l.pending_text.is_empty() {
                    emit_final(l, true, sink)?;
                }
                return Ok(true);
            }
            MtmdStreamStep::Rows(_) => {}
        }

        // The model restarts its context on its own (every 30 s of audio).
        if l.stream.is_seq_start() {
            let _ = ctx.clear_kv_cache_seq(Some(seq as u32), None, None);
            l.n_past = 0;
        }
        l.n_past = decode_rows(ctx, &mut l.batch, l.stream.rows(), l.stream.n_embd(), l.n_past, seq)?;

        let token = l
            .sampler
            .try_sample(ctx, -1)
            .map_err(|e| Error::Execution(format!("live_asr: sampling: {e}")))?;
        l.last_token = Some(token);
        // Pad / word-boundary / chunk tokens are control tokens: hidden.
        let bytes = visible_piece(env.model, token)?;
        if !bytes.is_empty() {
            let mut piece = String::with_capacity(bytes.len() + 4);
            let _ = l.decoder.decode_to_string(&bytes, &mut piece, false);
            if !piece.is_empty() {
                l.pending_text.push_str(&piece);
                sink.chunk(piece)?;
            }
        }
    }
}

fn emit_final(l: &mut LiveAsr<'_>, end: bool, sink: &EventSink) -> Result<(), Error> {
    l.awaiting_final = false;
    let text = std::mem::take(&mut l.pending_text);
    let audio_ms = l.n_samples * 1000 / u64::from(l.rate.max(1));
    sink.send(TurnEvent::Json(serde_json::json!({
        "kind": "asr_final",
        "text": text.trim(),
        "end": end,
        "audio_ms": audio_ms,
        "elapsed_ms": l.started.elapsed().as_millis() as u64,
    })))
}
