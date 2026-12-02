//! Persistent per-session KV sequences with rollback checkpoints.
//!
//! Each session owns one KV sequence of the shared context. A turn brings the
//! sequence to the rendered conversation with [`sync_prompt`], which restores
//! the longest matching [`Checkpoint`] and decodes only the difference;
//! anything it can't match is rebuilt from the history (audio re-encoded from
//! its PCM). Checkpoints are labelled with the *rendered* history, so matching
//! needs labels to be prefix-stable, not the cache to equal the label: a
//! spoken reply sits in the cache as LFM3's own audio frames while its label
//! holds the transcript.
//!
//! Hybrid models (LFM3: recurrent shortconv + SWA attention) can't trim
//! recurrent state back past the last ubatch, so a checkpoint snapshots the
//! partial (recurrent / SWA) state and restoring it precedes trimming the
//! attention cache. Verified bit-exact against an uninterrupted decode.

use std::collections::HashMap;
use std::sync::Arc;

use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::mtmd::MtmdContext;
use remotemedia_plugin_sdk::types::Error;
use tracing::{debug, warn};

/// `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`: the state that can't be trimmed.
const PARTIAL_ONLY: u32 = 1;

/// Labelled checkpoints kept per session (newest last).
const MAX_CHECKPOINTS: usize = 3;

/// A mono audio clip at the encoder rate, shared between history and labels.
pub(crate) type Clip = Arc<Vec<f32>>;

/// What a checkpoint stands for: the rendered conversation up to it and the
/// clips spliced into its media markers (by identity).
#[derive(Clone, Debug, Default)]
pub(crate) struct Label {
    pub text: String,
    pub clips: Vec<Clip>,
}

impl Label {
    pub(crate) fn new(text: String, clips: Vec<Clip>) -> Self {
        Self { text, clips }
    }

    /// Whether this label is a prefix of (`text`, `clips`).
    pub(crate) fn is_prefix_of(&self, text: &str, clips: &[Clip]) -> bool {
        text.starts_with(&self.text)
            && self.clips.len() <= clips.len()
            && self.clips.iter().zip(clips).all(|(a, b)| Arc::ptr_eq(a, b))
    }
}

/// A rollback point of one sequence.
#[derive(Clone)]
pub(crate) struct Checkpoint {
    pub label: Label,
    /// Positions `0..n_past` are covered.
    pub n_past: i32,
    state: Vec<u8>,
}

impl Checkpoint {
    /// Snapshot `seq` as it is now, ending at `n_past`.
    pub(crate) fn take(ctx: &mut LlamaContext, seq: i32, label: Label, n_past: i32) -> Self {
        let size = ctx.state_seq_get_size_ext(seq, PARTIAL_ONLY);
        let mut state = vec![0u8; size];
        let written = ctx.state_seq_get_data_ext(&mut state, seq, PARTIAL_ONLY);
        state.truncate(written);
        Self { label, n_past, state }
    }

    /// Roll `seq` back to this point. `false` if llama.cpp refused (the
    /// caller then rebuilds the sequence).
    pub(crate) fn restore(&self, ctx: &mut LlamaContext, seq: i32) -> bool {
        if !self.state.is_empty() && ctx.state_seq_set_data_ext(&self.state, seq, PARTIAL_ONLY) == 0 {
            return false;
        }
        ctx.clear_kv_cache_seq(Some(seq as u32), Some(self.n_past as u32), None)
            .unwrap_or(false)
    }
}

/// Index of the checkpoint with the longest label that prefixes
/// (`text`, `clips`).
pub(crate) fn best_match<'a>(
    labels: impl IntoIterator<Item = &'a Label>,
    text: &str,
    clips: &[Clip],
) -> Option<usize> {
    labels
        .into_iter()
        .enumerate()
        .filter(|(_, l)| l.is_prefix_of(text, clips))
        .max_by_key(|(_, l)| l.text.len())
        .map(|(i, _)| i)
}

/// Append `item` (newest last), first dropping one with the same label (same
/// text, same clips by identity), then the oldest past [`MAX_CHECKPOINTS`].
fn push_bounded<C>(list: &mut Vec<C>, item: C, label: impl Fn(&C) -> &Label) {
    let new = label(&item);
    let same = |l: &Label| {
        l.text == new.text && l.clips.len() == new.clips.len() && l.clips.iter().zip(&new.clips).all(|(a, b)| Arc::ptr_eq(a, b))
    };
    if let Some(i) = list.iter().position(|c| same(label(c))) {
        list.remove(i);
    }
    list.push(item);
    if list.len() > MAX_CHECKPOINTS {
        list.remove(0);
    }
}

/// One session's sequence, checkpoints and mode-specific state.
pub(crate) struct Slot<T> {
    pub seq: i32,
    checkpoints: Vec<Checkpoint>,
    pub state: T,
    last_used: u64,
}

impl<T> Slot<T> {
    /// Keep `cp` as the newest checkpoint. One already kept for the same
    /// point (a rolled-back reply's pre-reply checkpoint, pushed again) is
    /// replaced rather than kept twice, so it does not evict an older one
    /// that is still needed (the conversation before the user's turn, which
    /// a reopened turn restores).
    pub(crate) fn push_checkpoint(&mut self, cp: Checkpoint) {
        push_bounded(&mut self.checkpoints, cp, |c| &c.label);
    }

    /// The checkpoint labelled exactly `label`, if still kept.
    pub(crate) fn find_checkpoint(&self, label: &Label) -> Option<&Checkpoint> {
        self.checkpoints
            .iter()
            .rev()
            .find(|c| c.label.text == label.text && c.label.clips.len() == label.clips.len())
    }

    /// Forget everything cached for this session.
    pub(crate) fn reset(&mut self, ctx: &mut LlamaContext) {
        self.checkpoints.clear();
        let _ = ctx.clear_kv_cache_seq(Some(self.seq as u32), None, None);
    }
}

/// LRU map of session → [`Slot`], one KV sequence each.
pub(crate) struct SessionSlots<T> {
    slots: HashMap<String, Slot<T>>,
    n_seq: usize,
    clock: u64,
}

impl<T: Default> SessionSlots<T> {
    pub(crate) fn new(n_seq: usize) -> Self {
        Self { slots: HashMap::new(), n_seq: n_seq.max(1), clock: 0 }
    }

    /// The session's slot, allocating a sequence (evicting the least
    /// recently used session if all are taken).
    pub(crate) fn get(&mut self, session: &str, ctx: &mut LlamaContext) -> &mut Slot<T> {
        self.clock += 1;
        let clock = self.clock;
        if !self.slots.contains_key(session) {
            let seq = if self.slots.len() < self.n_seq {
                (0..self.n_seq as i32)
                    .find(|s| self.slots.values().all(|slot| slot.seq != *s))
                    .expect("a free sequence exists below capacity")
            } else {
                let victim = self
                    .slots
                    .iter()
                    .min_by_key(|(_, s)| s.last_used)
                    .map(|(k, _)| k.clone())
                    .expect("slots are full, so non-empty");
                let mut old = self.slots.remove(&victim).expect("just found");
                debug!(evicted = %victim, seq = old.seq, "kv sessions: evicting least recently used");
                old.reset(ctx);
                old.seq
            };
            let _ = ctx.clear_kv_cache_seq(Some(seq as u32), None, None);
            self.slots.insert(
                session.to_string(),
                Slot { seq, checkpoints: Vec::new(), state: T::default(), last_used: clock },
            );
        }
        let slot = self.slots.get_mut(session).expect("inserted above");
        slot.last_used = clock;
        slot
    }

    pub(crate) fn get_existing(&mut self, session: &str) -> Option<&mut Slot<T>> {
        self.slots.get_mut(session)
    }

    pub(crate) fn remove(&mut self, session: &str, ctx: &mut LlamaContext) {
        if let Some(mut slot) = self.slots.remove(session) {
            slot.reset(ctx);
        }
    }
}

/// How [`sync_prompt`] got there.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Synced {
    pub n_past: i32,
    /// Positions reused from a checkpoint.
    pub reused: i32,
}

/// Bring the slot's sequence to exactly `label`, decoding as little as
/// possible, and record a checkpoint there.
pub(crate) fn sync_prompt<T>(
    slot: &mut Slot<T>,
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    mtmd: Option<&MtmdContext>,
    label: &Label,
    batch_size: u32,
) -> Result<Synced, Error> {
    let seq = slot.seq;
    if let Some(i) = best_match(slot.checkpoints.iter().map(|c| &c.label), &label.text, &label.clips) {
        let cp = &slot.checkpoints[i];
        if cp.restore(ctx, seq) {
            let start = cp.n_past;
            let text = &label.text[cp.label.text.len()..];
            let clips = &label.clips[cp.label.clips.len()..];
            let n_past = if text.is_empty() {
                start
            } else {
                decode_text(ctx, model, mtmd, text, clips, start, seq, false, batch_size)?
            };
            if n_past != start || cp.label.text.len() != label.text.len() {
                slot.push_checkpoint(Checkpoint::take(ctx, seq, label.clone(), n_past));
            }
            return Ok(Synced { n_past, reused: start });
        }
        warn!(seq, "kv sessions: checkpoint restore refused; rebuilding the sequence");
    }
    slot.reset(ctx);
    let n_past = decode_text(ctx, model, mtmd, &label.text, &label.clips, 0, seq, true, batch_size)?;
    slot.push_checkpoint(Checkpoint::take(ctx, seq, label.clone(), n_past));
    Ok(Synced { n_past, reused: 0 })
}

/// Decode `text` (with one `clips` entry per media marker) at `start` on
/// `seq`; logits for the last position. Returns the new end position.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_text(
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    mtmd: Option<&MtmdContext>,
    text: &str,
    clips: &[Clip],
    start: i32,
    seq: i32,
    add_special: bool,
    batch_size: u32,
) -> Result<i32, Error> {
    match mtmd {
        Some(m) => eval_with_media(m, ctx, text, clips, start, seq, add_special, batch_size),
        None if clips.is_empty() => prefill_tokens(model, ctx, text, start, seq, add_special, batch_size),
        None => Err(Error::Execution("audio in history needs mmproj_path".into())),
    }
}

/// Tokenize and decode text in `batch_size` pieces.
pub(crate) fn prefill_tokens(
    model: &LlamaModel,
    ctx: &mut LlamaContext,
    text: &str,
    start: i32,
    seq: i32,
    add_bos: bool,
    batch_size: u32,
) -> Result<i32, Error> {
    use llama_cpp_4::llama_batch::LlamaBatch;
    use llama_cpp_4::model::AddBos;

    let add_bos = if add_bos && model.add_bos_token() { AddBos::Always } else { AddBos::Never };
    let tokens = model
        .str_to_token(text, add_bos)
        .map_err(|e| Error::Execution(format!("tokenize: {}", e)))?;
    let n = tokens.len();
    let mut pos = start;
    let mut batch = LlamaBatch::new(batch_size.max(1) as usize, 1);
    for (i, piece) in tokens.chunks(batch_size.max(1) as usize).enumerate() {
        batch.clear();
        for (j, &tok) in piece.iter().enumerate() {
            let last = i * batch_size as usize + j == n - 1;
            batch
                .add(tok, pos, &[seq], last)
                .map_err(|e| Error::Execution(format!("batch add (prefill): {}", e)))?;
            pos += 1;
        }
        ctx.decode(&mut batch)
            .map_err(|e| Error::Execution(format!("decode (prefill): {}", e)))?;
    }
    Ok(pos)
}

/// Prefill through the mmproj, splicing `clips` (in order) into the media
/// markers of `text`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_with_media(
    mtmd: &MtmdContext,
    ctx: &mut LlamaContext,
    text: &str,
    clips: &[Clip],
    start: i32,
    seq: i32,
    add_special: bool,
    batch_size: u32,
) -> Result<i32, Error> {
    use llama_cpp_4::mtmd::{MtmdBitmap, MtmdInputChunks, MtmdInputText};

    let bitmaps = clips
        .iter()
        .map(|clip| MtmdBitmap::from_audio(clip))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| Error::Execution(format!("audio bitmap: {e}")))?;
    let refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();
    let mut chunks = MtmdInputChunks::new();
    mtmd.tokenize(&MtmdInputText::new(text, add_special, true), &refs, &mut chunks)
        .map_err(|e| Error::Execution(format!("mtmd tokenize ({} audio clips): {e}", refs.len())))?;
    let mut n_past = start;
    mtmd.eval_chunks(ctx, &chunks, start, seq, batch_size as i32, true, &mut n_past)
        .map_err(|e| Error::Execution(format!("mtmd eval: {e}")))?;
    Ok(n_past)
}

/// Decode `n` embedding rows (`rows`: `n * width` floats) at `start` on
/// `seq`, logits for the last one. Returns the new end position.
pub(crate) fn decode_rows(
    ctx: &mut LlamaContext,
    batch: &mut llama_cpp_4::llama_batch_ext::LlamaBatchExt,
    rows: &[f32],
    width: usize,
    start: i32,
    seq: i32,
) -> Result<i32, Error> {
    use llama_cpp_4::llama_batch_ext::{EmbeddingRows, LlamaProcessType};

    let n = if width == 0 { 0 } else { rows.len() / width };
    let mut pos = start;
    let cap = batch.capacity().max(1) as usize;
    for piece in (0..n).collect::<Vec<_>>().chunks(cap) {
        batch.clear();
        for &i in piece {
            let entry = batch
                .add_embedding(EmbeddingRows::row(&rows[i * width..(i + 1) * width]), seq)
                .map_err(|e| Error::Execution(format!("batch add (rows): {e}")))?;
            batch
                .set_pos(entry, pos)
                .map_err(|e| Error::Execution(format!("batch pos: {e}")))?;
            batch
                .set_output(entry, i == n - 1)
                .map_err(|e| Error::Execution(format!("batch output: {e}")))?;
            pos += 1;
        }
        ctx.process(batch, LlamaProcessType::Decode)
            .map_err(|e| Error::Execution(format!("decode (rows): {e}")))?;
    }
    Ok(pos)
}

/// Position after the last cell of `seq` (0 when empty).
pub(crate) fn seq_end(ctx: &LlamaContext, seq: i32) -> i32 {
    ctx.kv_cache_seq_pos_max(seq) + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(v: f32) -> Clip {
        Arc::new(vec![v])
    }

    #[test]
    fn prefix_needs_text_and_clip_identity() {
        let a = clip(1.0);
        let l = Label::new("<s>user A".into(), vec![a.clone()]);
        assert!(l.is_prefix_of("<s>user A then B", &[a.clone(), clip(2.0)]));
        // Same samples, different clip: not the same audio turn.
        assert!(!l.is_prefix_of("<s>user A then B", &[clip(1.0)]));
        assert!(!l.is_prefix_of("<s>user X", &[a]));
    }

    #[test]
    fn a_checkpoint_pushed_again_does_not_evict_another() {
        let a = clip(1.0);
        let mut list: Vec<Label> = Vec::new();
        let push = |list: &mut Vec<Label>, l: Label| push_bounded(list, l, |l| l);
        // Before the user's turn, the turn, after the reply ...
        push(&mut list, Label::new("sys|".into(), vec![]));
        push(&mut list, Label::new("sys|u1|".into(), vec![a.clone()]));
        push(&mut list, Label::new("sys|u1|a1|".into(), vec![a.clone()]));
        // ... then the barge-in rolls the reply back and pushes the turn again.
        push(&mut list, Label::new("sys|u1|".into(), vec![a.clone()]));
        let texts: Vec<&str> = list.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, ["sys|", "sys|u1|a1|", "sys|u1|"]);
        // A different clip under the same text is another point.
        push(&mut list, Label::new("sys|u1|".into(), vec![clip(1.0)]));
        assert_eq!(list.len(), MAX_CHECKPOINTS);
        assert_eq!(list[0].text, "sys|u1|a1|");
    }

    #[test]
    fn best_match_is_longest_prefix() {
        let a = clip(1.0);
        let labels = vec![
            Label::new("sys|u1|".into(), vec![]),
            Label::new("sys|u1|a1|".into(), vec![a.clone()]),
            Label::new("sys|u1|a1|u2|x".into(), vec![a.clone()]),
        ];
        assert_eq!(best_match(&labels, "sys|u1|a1|u2|y", &[a.clone()]), Some(1));
        // Rolled back past the reply: only the first still prefixes.
        assert_eq!(best_match(&labels, "sys|u1|u3", &[]), Some(0));
        assert_eq!(best_match(&labels, "other", &[]), None);
    }
}
