//! Spoken replies, one generation step at a time.
//!
//! The mmproj's speech pipeline decodes its own rows on the session's
//! sequence, so it can't share a batch with other sessions. All its state is
//! in [`Speaker`]; what it needs from the context (the hidden state, the
//! logits a text token is sampled from) is taken right after its own decode.
//! Between two steps the worker may therefore decode for other sessions.

use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::mtmd::{MtmdAudioGen, MtmdAudioOutMode, MtmdAudioOutType, MtmdAudioRequest, MtmdError};
use llama_cpp_4::sampling::LlamaSampler;
use llama_cpp_4::token::LlamaToken;
use remotemedia_plugin_sdk::types::Error;
use tracing::{debug, warn};

use super::generation::{build_text_sampler, visible_piece, Env, EventSink, ReplyRecord, ReplyText, TextOut};
use crate::tool_calls::End;

fn mtmd_err(what: &str, e: MtmdError) -> Error {
    Error::Execution(format!("speech {what}: {e}"))
}

/// One spoken reply in progress: alternates text tokens (sampled here) and
/// audio frames (produced by the pipeline from the hidden state), streaming
/// both.
pub(crate) struct Speaker<'a> {
    gen: MtmdAudioGen<'a>,
    seq: i32,
    biases: Vec<(LlamaToken, f32)>,
    sampler: LlamaSampler,
    out: TextOut,
    h_state: Vec<f32>,
    /// The text token to feed next, sampled right after the last decode.
    next: Option<LlamaToken>,
    pub n_steps: u32,
    pub spoke: bool,
    started: std::time::Instant,
}

impl<'a> Speaker<'a> {
    /// Feed `prompt` (continuing `n_past` positions when > 0).
    pub(crate) fn start(
        env: &Env<'a>,
        ctx: &mut LlamaContext,
        seq: i32,
        prompt: &str,
        n_past: i32,
        out_mode: MtmdAudioOutMode,
    ) -> Result<Self, Error> {
        let config = &env.config;
        let mtmd = env.mtmd.ok_or_else(|| Error::Execution("this needs mmproj_path".into()))?;
        let started = std::time::Instant::now();
        let mut gen = MtmdAudioGen::new(ctx, mtmd).map_err(|e| mtmd_err("init", e))?;
        let mut req = MtmdAudioRequest::new(prompt);
        req.seq_id = seq;
        req.n_past = n_past;
        req.out_mode = out_mode;
        req.temp = config.audio_temperature;
        req.stream = true;
        req.out_type = MtmdAudioOutType::Pcm;
        req.seed = if config.seed == 0 { u32::MAX } else { config.seed as u32 };
        gen.set_input(&req, None).map_err(|e| mtmd_err("set_input", e))?;
        while gen.step_prompt(config.batch_size as i32).map_err(|e| mtmd_err("prompt", e))? > 0 {}
        let h_state = ctx
            .embeddings_ith(-1)
            .map_err(|e| Error::Execution(format!("speech: no hidden state after the prompt: {e}")))?
            .to_vec();
        let mut speaker = Self {
            gen,
            seq,
            sampler: build_text_sampler(env.model, config, &[]),
            biases: Vec::new(),
            out: TextOut::new(env),
            h_state,
            next: None,
            n_steps: 0,
            spoke: false,
            started,
        };
        speaker.sample_next(env, ctx)?;
        Ok(speaker)
    }

    /// If the pipeline wants a text token next, sample it under its bias.
    fn sample_next(&mut self, env: &Env<'a>, ctx: &LlamaContext) -> Result<(), Error> {
        if !self.gen.next_is_text() {
            return Ok(());
        }
        let biases: Vec<(LlamaToken, f32)> =
            self.gen.logit_bias().iter().map(|b| (LlamaToken(b.token), b.bias)).collect();
        if biases != self.biases {
            self.sampler = build_text_sampler(env.model, &env.config, &biases);
            self.biases = biases;
        }
        let token = self
            .sampler
            .try_sample(ctx, -1)
            .map_err(|e| Error::Execution(format!("speech: sampling: {e}")))?;
        self.next = Some(token);
        Ok(())
    }

    /// One text token or audio frame. `true` when the reply is complete.
    pub(crate) fn step(
        &mut self,
        env: &Env<'a>,
        ctx: &mut LlamaContext,
        sink: &EventSink,
        rec: Option<&mut ReplyRecord>,
    ) -> Result<bool, Error> {
        if self.n_steps >= env.config.max_audio_steps {
            warn!(max_audio_steps = env.config.max_audio_steps, "speech reply truncated at max_audio_steps");
            return Ok(true);
        }
        let sampled = self.next.take();
        if let Some(token) = sampled {
            self.out.push_bytes(&visible_piece(env.model, token)?, sink)?;
        }
        let (h_next, stop) = self
            .gen
            .step_gen(sampled, Some(&self.h_state), env.model)
            .map_err(|e| mtmd_err("step", e))?;
        self.n_steps += 1;
        let Some(h_state) = h_next.filter(|_| !stop) else {
            self.drain(env, ctx, sink, rec)?;
            return Ok(true);
        };
        self.h_state = h_state;
        self.sample_next(env, ctx)?;
        self.drain(env, ctx, sink, rec)?;
        Ok(false)
    }

    /// Send newly decoded audio; note it on the barge-in timeline.
    fn drain(
        &mut self,
        env: &Env<'a>,
        ctx: &mut LlamaContext,
        sink: &EventSink,
        rec: Option<&mut ReplyRecord>,
    ) -> Result<(), Error> {
        let (rate, bytes, _) = self.gen.output().map_err(|e| mtmd_err("output", e))?;
        if bytes.is_empty() {
            return Ok(());
        }
        if !self.spoke {
            debug!(steps = self.n_steps, ms = self.started.elapsed().as_millis() as u64, "speech: first audio");
        }
        self.spoke = true;
        let pcm = super::audio::pcm_f32_from_bytes(&bytes);
        let rate = u32::try_from(rate).unwrap_or(0);
        if let Some(rec) = rec {
            rec.on_audio(pcm.len(), rate, self.out.text().len(), ctx, self.seq, env.config.barge_in_checkpoint_ms);
        }
        sink.audio(pcm, rate)
    }

    /// End the reply; a cancelled (barged-in) one sends nothing more, not
    /// even the tail. Returns what it said.
    pub(crate) fn finish(
        mut self,
        env: &Env<'a>,
        ctx: &mut LlamaContext,
        sink: &EventSink,
        rec: Option<&mut ReplyRecord>,
        cancelled: bool,
    ) -> Result<ReplyText, Error> {
        if !cancelled {
            self.gen.flush().map_err(|e| mtmd_err("flush", e))?;
            self.drain(env, ctx, sink, rec)?;
        }
        let end = if cancelled {
            End::Interrupted
        } else if self.n_steps >= env.config.max_audio_steps {
            End::CutOff
        } else {
            End::Finished
        };
        self.out.finish(end, sink)
    }
}
