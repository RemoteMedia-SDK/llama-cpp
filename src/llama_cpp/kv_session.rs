//! Persistent per-session KV sequences with rollback checkpoints.
//!
//! Each session owns one KV sequence of the shared context. A turn brings the
//! sequence to the rendered conversation: [`rewind`] goes back to the longest
//! matching [`Checkpoint`] (or stays where the sequence is), and only the
//! difference is decoded; anything it can't match is rebuilt from the history
//! (audio re-encoded from its PCM). Checkpoints are labelled with the *rendered* history, so matching
//! needs labels to be prefix-stable, not the cache to equal the label: a
//! spoken reply sits in the cache as LFM3's own audio frames while its label
//! holds the transcript.
//!
//! Hybrid models (LFM3: recurrent shortconv + SWA attention) can't trim
//! recurrent state back past the last ubatch, so a checkpoint snapshots the
//! partial (recurrent / SWA) state and restoring it precedes trimming the
//! attention cache. Verified bit-exact against an uninterrupted decode. Such a
//! snapshot can be tens of megabytes on larger models, so [`rewind`] avoids
//! restoring one when the sequence already stands in the right place.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::mtmd::MtmdContext;
use llama_cpp_4::token::LlamaToken;
use remotemedia_plugin_sdk::types::Error;
use tracing::{debug, warn};

/// `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`: the state that can't be trimmed.
const PARTIAL_ONLY: u32 = 1;

/// Labelled checkpoints kept per session (newest last).
const MAX_CHECKPOINTS: usize = 3;

/// Whose sequence it is. Session ids are only unique within a node, and nodes
/// share workers, so the node is part of the key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SessionKey {
    pub node: u64,
    pub session: Arc<str>,
}

impl std::fmt::Display for SessionKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}#{}", self.session, self.node)
    }
}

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
    /// Empty when the model can trim its cache freely.
    state: Arc<[u8]>,
}

impl Checkpoint {
    /// Snapshot `seq` as it is now, ending at `n_past`.
    pub(crate) fn take(ctx: &mut LlamaContext, seq: i32, label: Label, n_past: i32) -> Self {
        let size = ctx.state_seq_get_size_ext(seq, PARTIAL_ONLY);
        let mut state = vec![0u8; size];
        let written = ctx.state_seq_get_data_ext(&mut state, seq, PARTIAL_ONLY);
        state.truncate(written);
        Self { label, n_past, state: state.into() }
    }

    /// A rollback point of a model that can trim its cache: only a position.
    pub(crate) fn mark(label: Label, n_past: i32) -> Self {
        Self { label, n_past, state: Arc::new([]) }
    }

    pub(crate) fn state_bytes(&self) -> usize {
        self.state.len()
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

/// One session's sequence, checkpoints and mode-specific state.
pub(crate) struct Slot<T> {
    pub seq: i32,
    checkpoints: Vec<Checkpoint>,
    /// What the sequence holds right now, if it ends at a known place.
    live: Option<(Label, i32)>,
    pub state: T,
    last_used: u64,
    pub used_at: Instant,
}

impl<T> Slot<T> {
    pub(crate) fn push_checkpoint(&mut self, cp: Checkpoint) {
        self.checkpoints
            .retain(|c| c.label.text != cp.label.text || c.label.clips.len() != cp.label.clips.len());
        self.checkpoints.push(cp);
        if self.checkpoints.len() > MAX_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
    }

    /// The checkpoint labelled exactly `label`, if still kept.
    pub(crate) fn find_checkpoint(&self, label: &Label) -> Option<&Checkpoint> {
        self.checkpoints
            .iter()
            .rev()
            .find(|c| c.label.text == label.text && c.label.clips.len() == label.clips.len())
    }

    /// Position of the last checkpoint at or before `n_past`.
    pub(crate) fn last_checkpoint_before(&self, n_past: i32) -> i32 {
        self.checkpoints.iter().map(|c| c.n_past).filter(|p| *p <= n_past).max().unwrap_or(0)
    }

    /// The sequence now ends exactly at `label`.
    pub(crate) fn set_live(&mut self, label: Label, n_past: i32) {
        self.live = Some((label, n_past));
    }

    /// More was (or will be) decoded after the place it was labelled with.
    pub(crate) fn leave(&mut self) {
        self.live = None;
    }

    /// Forget everything cached for this session.
    pub(crate) fn reset(&mut self, ctx: &mut LlamaContext) {
        self.checkpoints.clear();
        self.live = None;
        let _ = ctx.clear_kv_cache_seq(Some(self.seq as u32), None, None);
    }
}

/// Where a session that needs a sequence gets it.
#[derive(Debug, PartialEq, Eq)]
enum Place {
    Has,
    Free(i32),
    Evict(SessionKey),
    /// Every sequence belongs to a session that is busy.
    Full,
}

/// Map of session → [`Slot`], one KV sequence each. When all are taken, the
/// least recently used session that isn't busy makes room.
pub(crate) struct SessionSlots<T> {
    slots: HashMap<SessionKey, Slot<T>>,
    n_seq: usize,
    clock: u64,
    pub evictions: u64,
}

impl<T: Default> SessionSlots<T> {
    pub(crate) fn new(n_seq: usize) -> Self {
        Self { slots: HashMap::new(), n_seq: n_seq.max(1), clock: 0, evictions: 0 }
    }

    fn place(&self, key: &SessionKey, busy: impl Fn(&SessionKey, &Slot<T>) -> bool) -> Place {
        if self.slots.contains_key(key) {
            return Place::Has;
        }
        if let Some(seq) = (0..self.n_seq as i32).find(|s| self.slots.values().all(|slot| slot.seq != *s)) {
            return Place::Free(seq);
        }
        self.slots
            .iter()
            .filter(|(k, s)| !busy(k, s))
            .min_by_key(|(_, s)| s.last_used)
            .map_or(Place::Full, |(k, _)| Place::Evict(k.clone()))
    }

    /// The session's slot, allocating a sequence if it has none. `None` if
    /// every sequence belongs to a `busy` session.
    pub(crate) fn acquire(
        &mut self,
        key: &SessionKey,
        ctx: &mut LlamaContext,
        busy: impl Fn(&SessionKey, &Slot<T>) -> bool,
    ) -> Option<&mut Slot<T>> {
        let seq = match self.place(key, busy) {
            Place::Has => None,
            Place::Free(seq) => Some(seq),
            Place::Evict(victim) => {
                let mut old = self.slots.remove(&victim).expect("just found");
                debug!(evicted = %victim, seq = old.seq, "kv sessions: evicting least recently used");
                old.reset(ctx);
                self.evictions += 1;
                Some(old.seq)
            }
            Place::Full => return None,
        };
        if let Some(seq) = seq {
            let _ = ctx.clear_kv_cache_seq(Some(seq as u32), None, None);
            self.insert(key, seq);
        }
        self.clock += 1;
        let slot = self.slots.get_mut(key).expect("present or inserted above");
        slot.last_used = self.clock;
        slot.used_at = Instant::now();
        Some(slot)
    }

    fn insert(&mut self, key: &SessionKey, seq: i32) {
        let slot = Slot {
            seq,
            checkpoints: Vec::new(),
            live: None,
            state: T::default(),
            last_used: self.clock,
            used_at: Instant::now(),
        };
        self.slots.insert(key.clone(), slot);
    }

    pub(crate) fn get(&mut self, key: &SessionKey) -> Option<&mut Slot<T>> {
        self.slots.get_mut(key)
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// Wipe and free the sequences of every session `gone` selects.
    pub(crate) fn release(&mut self, ctx: &mut LlamaContext, gone: impl Fn(&SessionKey) -> bool) {
        self.slots.retain(|key, slot| {
            let drop_it = gone(key);
            if drop_it {
                slot.reset(ctx);
            }
            !drop_it
        });
    }
}

/// Conversation beginnings (instructions and tools) that several sessions
/// have in common, each held by a sequence of its own. A session that starts
/// with one gets it by sharing the cells: no decoding and, also for recurrent
/// state, no copying until the session moves on. Only an exactly equal text
/// matches, so a session never gets anything it wouldn't have decoded itself.
pub(crate) struct SharedPrompts {
    held: Vec<HeldPrompt>,
    clock: u64,
    /// Times a session was given one.
    pub given: u64,
}

struct HeldPrompt {
    seq: i32,
    text: Option<Arc<str>>,
    n_past: i32,
    last_used: u64,
}

impl SharedPrompts {
    /// Use the sequences `seqs`, which no session may own.
    pub(crate) fn new(seqs: std::ops::Range<i32>) -> Self {
        let held = seqs.map(|seq| HeldPrompt { seq, text: None, n_past: 0, last_used: 0 }).collect();
        Self { held, clock: 0, given: 0 }
    }

    pub(crate) fn enabled(&self) -> bool {
        !self.held.is_empty()
    }

    /// Let the empty sequence `seq` start with `text`. Returns its end, or
    /// `None` if nobody has decoded it yet.
    pub(crate) fn give(&mut self, ctx: &mut LlamaContext, text: &str, seq: i32) -> Option<i32> {
        self.clock += 1;
        let p = self.held.iter_mut().find(|p| p.text.as_deref() == Some(text))?;
        copy_sequence(ctx, p.seq, seq).ok()?;
        p.last_used = self.clock;
        self.given += 1;
        Some(p.n_past)
    }

    /// Keep `text`, which is all that `seq` holds, instead of the beginning
    /// that was used longest ago.
    pub(crate) fn keep(&mut self, ctx: &mut LlamaContext, text: Arc<str>, seq: i32, n_past: i32) {
        self.clock += 1;
        let clock = self.clock;
        let Some(p) = self.held.iter_mut().min_by_key(|p| p.last_used) else { return };
        let _ = ctx.clear_kv_cache_seq(Some(p.seq as u32), None, None);
        p.text = None;
        if copy_sequence(ctx, seq, p.seq).is_ok() {
            (p.text, p.n_past, p.last_used) = (Some(text), n_past, clock);
        }
    }

    /// Give the cells back; `false` if there were none.
    pub(crate) fn clear(&mut self, ctx: &mut LlamaContext) -> bool {
        let mut any = false;
        for p in self.held.iter_mut().filter(|p| p.text.is_some()) {
            let _ = ctx.clear_kv_cache_seq(Some(p.seq as u32), None, None);
            p.text = None;
            any = true;
        }
        any
    }
}

/// Always the whole sequence: some hybrid caches abort on a part of one.
fn copy_sequence(ctx: &mut LlamaContext, from: i32, to: i32) -> Result<(), Error> {
    #[cfg(test)]
    trace::copy(from, to);
    ctx.copy_kv_cache_seq(from, to, None, None)
        .map_err(|e| Error::Execution(format!("sharing a prompt: {e}")))
}

/// How far the cache already covers a conversation.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Synced {
    pub n_past: i32,
    /// Positions reused from the cache.
    pub reused: i32,
}

/// The part of a label the sequence holds after [`rewind`].
pub(crate) struct Covered {
    pub n_past: i32,
    pub text_len: usize,
    pub clips: usize,
}

/// Take the slot's sequence back to the longest beginning of `label` it can
/// reach, or empty it.
pub(crate) fn rewind<T>(slot: &mut Slot<T>, ctx: &mut LlamaContext, label: &Label) -> Covered {
    let live = slot.live.take().filter(|(l, _)| l.is_prefix_of(&label.text, &label.clips));
    let best = best_match(slot.checkpoints.iter().map(|c| &c.label), &label.text, &label.clips);
    if let Some((l, n_past)) = live {
        if best.map_or(true, |i| slot.checkpoints[i].label.text.len() <= l.text.len()) {
            return Covered { n_past, text_len: l.text.len(), clips: l.clips.len() };
        }
    }
    if let Some(i) = best {
        let cp = slot.checkpoints[i].clone();
        if cp.restore(ctx, slot.seq) {
            // Later points lost their cells.
            slot.checkpoints.retain(|c| c.n_past <= cp.n_past);
            return Covered { n_past: cp.n_past, text_len: cp.label.text.len(), clips: cp.label.clips.len() };
        }
        warn!(seq = slot.seq, "kv sessions: checkpoint restore refused; rebuilding the sequence");
    }
    slot.reset(ctx);
    Covered { n_past: 0, text_len: 0, clips: 0 }
}

/// Bring the slot's sequence to exactly `label` in one go, decoding as little
/// as possible, and record a checkpoint there. (Text turns do the same in
/// pieces, see `worker`.)
pub(crate) fn sync_prompt<T>(
    slot: &mut Slot<T>,
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    mtmd: Option<&MtmdContext>,
    label: &Label,
    batch_size: u32,
) -> Result<Synced, Error> {
    let Covered { n_past: start, text_len, clips } = rewind(slot, ctx, label);
    let (text, clips) = (&label.text[text_len..], &label.clips[clips..]);
    let n_past = if text.is_empty() {
        start
    } else {
        decode_text(ctx, model, mtmd, text, clips, start, slot.seq, start == 0, batch_size)?
    };
    if slot.find_checkpoint(label).is_none() {
        slot.push_checkpoint(Checkpoint::take(ctx, slot.seq, label.clone(), n_past));
    }
    Ok(Synced { n_past, reused: start })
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

/// Tokenize a piece of a conversation; `start` if it is the beginning.
pub(crate) fn tokenize(model: &LlamaModel, text: &str, start: bool) -> Result<Vec<LlamaToken>, Error> {
    use llama_cpp_4::model::AddBos;

    let add_bos = if start && model.add_bos_token() { AddBos::Always } else { AddBos::Never };
    model
        .str_to_token(text, add_bos)
        .map_err(|e| Error::Execution(format!("tokenize: {}", e)))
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

    let tokens = tokenize(model, text, add_bos)?;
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
            #[cfg(test)]
            trace::put(seq, pos, tok.0, false);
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

/// Tests only: the exact tokens each sequence of this thread's context should
/// hold, and which of them were picked by sampling.
#[cfg(test)]
pub(crate) mod trace {
    use std::cell::RefCell;
    use std::collections::HashMap;

    pub(crate) type Tokens = Vec<(i32, bool)>;

    thread_local! {
        static TRACE: RefCell<HashMap<i32, Tokens>> = RefCell::default();
    }

    pub(crate) fn put(seq: i32, pos: i32, token: i32, sampled: bool) {
        TRACE.with_borrow_mut(|t| {
            let held = t.entry(seq).or_default();
            assert!(held.len() >= pos as usize, "seq {seq}: position {pos} after {} tokens", held.len());
            held.truncate(pos as usize);
            held.push((token, sampled));
        });
    }

    pub(crate) fn copy(from: i32, to: i32) {
        let held = get(from);
        TRACE.with_borrow_mut(|t| t.insert(to, held));
    }

    pub(crate) fn get(seq: i32) -> Tokens {
        TRACE.with_borrow(|t| t.get(&seq).cloned().unwrap_or_default())
    }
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

    fn key(node: u64, session: &str) -> SessionKey {
        SessionKey { node, session: session.into() }
    }

    #[test]
    fn sequences_are_given_out_and_taken_back_in_order_of_use() {
        let mut slots: SessionSlots<()> = SessionSlots::new(2);
        let idle = |_: &SessionKey, _: &Slot<()>| false;
        // The same session id on two nodes is two sessions.
        let (a, b, c) = (key(1, "call"), key(2, "call"), key(3, "call"));
        assert_eq!(slots.place(&a, idle), Place::Free(0));
        slots.insert(&a, 0);
        slots.clock += 1;
        assert_eq!(slots.place(&b, idle), Place::Free(1));
        slots.insert(&b, 1);
        assert_eq!(slots.place(&a, idle), Place::Has);
        assert_eq!(slots.place(&c, idle), Place::Evict(a.clone()));
        // A busy session keeps its sequence; if all are busy there is none.
        assert_eq!(slots.place(&c, |k, _| *k == a), Place::Evict(b.clone()));
        assert_eq!(slots.place(&c, |_, _| true), Place::Full);
    }
}
