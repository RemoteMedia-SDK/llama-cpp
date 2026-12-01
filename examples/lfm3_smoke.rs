//! Smoke test for LFM3-Audio on the bundled llama.cpp: loads the GGUF + its
//! audio mmproj, runs one text-only turn and one ASR turn (audio in, text out).
//!
//!   cargo run --release --example lfm3_smoke -- <model.gguf> <mmproj.gguf> <speech.wav>

use std::num::NonZeroU32;
use std::time::Instant;

use llama_cpp_4::context::params::{LlamaContextParams, LlamaFlashAttnType};
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_backend::LlamaBackend;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::{LlamaChatMessage, LlamaModel, Special};
use llama_cpp_4::mtmd::{MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputChunks, MtmdInputText};
use llama_cpp_4::sampling::LlamaSampler;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const N_BATCH: u32 = 2048;
const MAX_NEW: usize = 96;

fn prompt(model: &LlamaModel, system: &str, user: &str) -> Res<String> {
    let msgs = vec![
        LlamaChatMessage::new("system".into(), system.into())?,
        LlamaChatMessage::new("user".into(), user.into())?,
    ];
    Ok(model.apply_chat_template(None, &msgs, true)?)
}

/// Greedy-decode from the current KV position until EOG or `MAX_NEW` tokens.
fn generate(model: &LlamaModel, ctx: &mut LlamaContext<'_>, mut n_past: i32) -> Res<String> {
    let mut sampler = LlamaSampler::greedy();
    let mut out = String::new();
    let mut batch = LlamaBatch::new(1, 1);
    for _ in 0..MAX_NEW {
        let tok = sampler.sample(ctx, -1);
        sampler.accept(tok);
        if model.is_eog_token(tok) {
            break;
        }
        out.push_str(&model.token_to_str(tok, Special::Tokenize)?);
        batch.clear();
        batch.add(tok, n_past, &[0], true)?;
        ctx.decode(&mut batch)?;
        n_past += 1;
    }
    Ok(out)
}

/// Tokenize `text` (with one media marker per bitmap) through mtmd and evaluate it.
fn eval(
    mtmd: &mut MtmdContext,
    ctx: &mut LlamaContext<'_>,
    text: &str,
    bitmaps: &[&MtmdBitmap],
) -> Res<i32> {
    let mut chunks = MtmdInputChunks::new();
    mtmd.tokenize(&MtmdInputText::new(text, true, true), bitmaps, &mut chunks)?;
    let mut n_past = 0;
    mtmd.eval_chunks(ctx, &chunks, 0, 0, N_BATCH as i32, true, &mut n_past)?;
    Ok(n_past)
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model_path, mmproj_path, wav_path] = args.as_slice() else {
        return Err("usage: lfm3_smoke <model.gguf> <mmproj.gguf> <speech.wav>".into());
    };

    let backend = LlamaBackend::init()?;
    let t = Instant::now();
    let model = LlamaModel::load_from_file(
        &backend,
        model_path,
        &LlamaModelParams::default().with_n_gpu_layers(999),
    )?;
    println!("[load] model in {:.2?}: n_embd={} n_vocab={}", t.elapsed(), model.n_embd(), model.n_vocab());

    let t = Instant::now();
    let mut mtmd = MtmdContext::init_from_file(mmproj_path, &model, MtmdContextParams::default())?;
    println!(
        "[load] mmproj in {:.2?}: audio={} vision={} sample_rate={} gen_audio={}",
        t.elapsed(),
        mtmd.supports_audio(),
        mtmd.supports_vision(),
        mtmd.audio_sample_rate(),
        mtmd.gen_audio_info().is_some(),
    );

    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(4096))
        .with_n_batch(N_BATCH)
        .with_flash_attn_type(LlamaFlashAttnType::Auto);

    // 1. Text-only turn.
    {
        let mut ctx = model.new_context(&backend, ctx_params.clone())?;
        let p = prompt(&model, "You are a helpful assistant.", "What is the capital of France? Answer in one sentence.")?;
        let t = Instant::now();
        let n_past = eval(&mut mtmd, &mut ctx, &p, &[])?;
        let reply = generate(&model, &mut ctx, n_past)?;
        println!("[text] {:.2?}: {}", t.elapsed(), reply.trim());
    }

    // 2. ASR turn: audio in, text out.
    {
        let mut ctx = model.new_context(&backend, ctx_params)?;
        let audio = MtmdBitmap::from_file(&mtmd, wav_path)?;
        println!("[asr] audio bitmap: {} bytes, is_audio={}", audio.n_bytes(), audio.is_audio());
        let p = prompt(&model, "Perform ASR in English.", MtmdContext::default_marker())?;
        let t = Instant::now();
        let n_past = eval(&mut mtmd, &mut ctx, &p, &[&audio])?;
        let reply = generate(&model, &mut ctx, n_past)?;
        println!("[asr] {:.2?} (prompt {} tokens): {}", t.elapsed(), n_past, reply.trim());
    }
    Ok(())
}
