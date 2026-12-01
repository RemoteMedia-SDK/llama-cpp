//! End-to-end check of `LlamaCppGenerationNode` audio support on LFM3-Audio:
//! drives the real node (worker thread, chat state, streaming) through
//! `AsyncStreamingNode`, writes every spoken reply to a WAV, then transcribes
//! those WAVs back through the node to check the speech says what the text
//! says.
//!
//!   cargo run --release --example lfm3_voice_chat -- <model.gguf> <mmproj.gguf> <speech.wav> <out_dir>

use std::path::{Path, PathBuf};
use std::time::Instant;

use llama_cpp_plugin::LlamaCppGenerationNode;
use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::types::{split_text_str, RuntimeData};
use serde_json::json;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

struct Ctx;
impl InitializeContextRead for Ctx {
    fn session_id(&self) -> &str {
        "lfm3-voice-chat"
    }
    fn node_id(&self) -> &str {
        "llm"
    }
    fn emit_progress(&self, status: &str, message: &str) {
        println!("  [init] {status}: {message}");
    }
}

/// Minimal reader for PCM16 / float32 WAV files.
fn read_wav(path: &Path) -> Res<(Vec<f32>, u32, u32)> {
    let b = std::fs::read(path)?;
    let (mut i, mut fmt, mut out) = (12usize, None, None);
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let len = u32::from_le_bytes(b[i + 4..i + 8].try_into()?) as usize;
        let body = &b[i + 8..(i + 8 + len).min(b.len())];
        if id == b"fmt " {
            let format = u16::from_le_bytes(body[0..2].try_into()?);
            let ch = u16::from_le_bytes(body[2..4].try_into()?) as u32;
            let rate = u32::from_le_bytes(body[4..8].try_into()?);
            let bits = u16::from_le_bytes(body[14..16].try_into()?);
            fmt = Some((format, ch, rate, bits));
        } else if id == b"data" {
            out = Some(body.to_vec());
        }
        i += 8 + len + (len & 1);
    }
    let (format, ch, rate, bits) = fmt.ok_or("no fmt chunk")?;
    let data = out.ok_or("no data chunk")?;
    let samples = match (format, bits) {
        (1, 16) => data.chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0).collect(),
        (3, 32) => data.chunks_exact(4).map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]])).collect(),
        _ => return Err(format!("unsupported WAV format {format}/{bits}-bit").into()),
    };
    Ok((samples, rate, ch))
}

fn write_wav(path: &Path, samples: &[f32], rate: u32) -> Res<()> {
    let data: Vec<u8> = samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
        .collect();
    let mut b = Vec::with_capacity(44 + data.len());
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data.len() as u32).to_le_bytes());
    b.extend_from_slice(&data);
    std::fs::write(path, b)?;
    Ok(())
}

fn audio_env(samples: Vec<f32>, rate: u32, channels: u32) -> RuntimeData {
    RuntimeData::Audio {
        samples: samples.into(),
        sample_rate: rate,
        channels,
        stream_id: None,
        timestamp_us: None,
        arrival_ts_us: None,
        metadata: None,
    }
}

#[derive(Default)]
struct TurnOut {
    text: String,
    speech: Vec<f32>,
    rate: u32,
    n_audio_msgs: usize,
    first_audio_ms: Option<u128>,
}

async fn turn(node: &LlamaCppGenerationNode, session: &str, input: RuntimeData) -> Res<TurnOut> {
    let t = Instant::now();
    let mut out = TurnOut::default();
    node.process_streaming(input, Some(session.to_string()), |rd| {
        match rd {
            RuntimeData::Text(s) => {
                let (_, content) = split_text_str(&s);
                out.text.push_str(content);
            }
            RuntimeData::Audio { samples, sample_rate, .. } => {
                out.first_audio_ms.get_or_insert(t.elapsed().as_millis());
                out.rate = sample_rate;
                out.n_audio_msgs += 1;
                out.speech.extend_from_slice(&samples);
            }
            _ => {}
        }
        Ok(())
    })
    .await?;
    // The node ends every reply with a `<|text_end|>` sentinel, which can
    // arrive split across text chunks.
    if let Some(stripped) = out.text.trim_end().strip_suffix("<|text_end|>") {
        out.text = stripped.to_string();
    }
    let secs = if out.rate > 0 { out.speech.len() as f32 / out.rate as f32 } else { 0.0 };
    println!(
        "  {:.2?} total, first audio after {:?} ms, {} audio msgs, {:.2} s speech @ {} Hz",
        t.elapsed(),
        out.first_audio_ms,
        out.n_audio_msgs,
        secs,
        out.rate
    );
    println!("  text: {:?}", out.text.trim());
    Ok(out)
}

async fn node(base: serde_json::Value, extra: serde_json::Value) -> Res<LlamaCppGenerationNode> {
    let mut cfg = base;
    for (k, v) in extra.as_object().unwrap() {
        cfg[k] = v.clone();
    }
    let n = LlamaCppGenerationNode::from_params(&cfg)?;
    n.initialize(&Ctx).await?;
    Ok(n)
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, mmproj, wav, out_dir] = args.as_slice() else {
        return Err("usage: lfm3_voice_chat <model.gguf> <mmproj.gguf> <speech.wav> <out_dir>".into());
    };
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .init();
    let out_dir = PathBuf::from(out_dir);
    std::fs::create_dir_all(&out_dir)?;
    let (pcm, rate, ch) = read_wav(Path::new(wav))?;
    println!("input: {wav} ({:.2} s, {rate} Hz, {ch} ch)", pcm.len() as f32 / rate as f32 / ch as f32);

    let base = json!({
        "model_path": model,
        "mmproj_path": mmproj,
        "backend": { "gpu_offload": "all" },
        "context_size": 8192,
        "max_tokens": 200,
        "temperature": 0.0,
        "seed": 42,
        "active_tools": [],
    });

    // 0. Plain text node, no mmproj (the pre-audio code path).
    println!("\n[0] text only, no mmproj");
    let mut plain = base.clone();
    plain.as_object_mut().unwrap().remove("mmproj_path");
    let text_only = node(plain, json!({})).await?;
    turn(&text_only, "plain", RuntimeData::Text("What is the capital of France? One sentence.".into())).await?;
    drop(text_only);

    // 1. Audio in -> text out (ASR through the node).
    println!("\n[1] audio in, text out (ASR)");
    let asr = node(base.clone(), json!({ "system_prompt": "Perform ASR in English." })).await?;
    let t1 = turn(&asr, "asr-1", audio_env(pcm.clone(), rate, ch)).await?;

    // 2. Audio in -> interleaved text + speech (voice chat), then a text
    //    follow-up in the same session so the audio stays in the history.
    println!("\n[2] voice chat: audio in, mixed text + speech out");
    let chat = node(base.clone(), json!({ "response_mode": "mixed" })).await?;
    let t2 = turn(&chat, "chat", audio_env(pcm.clone(), rate, ch)).await?;
    write_wav(&out_dir.join("chat-turn1.wav"), &t2.speech, t2.rate)?;
    println!("\n[2b] follow-up turn (text in, history has the audio turn)");
    let t2b = turn(&chat, "chat", RuntimeData::Text("What day did I mention?".into())).await?;
    write_wav(&out_dir.join("chat-turn2.wav"), &t2b.speech, t2b.rate)?;

    // 2c. Voice chat with the node's default `say` / `show` tools advertised
    //     (exercises the model's Jinja template with a `<tools>` block).
    println!("\n[2c] voice chat with default tools");
    let mut with_tools = base.clone();
    with_tools.as_object_mut().unwrap().remove("active_tools");
    let chat_tools = node(with_tools, json!({ "response_mode": "mixed" })).await?;
    let t2c = turn(&chat_tools, "chat-tools", audio_env(pcm.clone(), rate, ch)).await?;
    write_wav(&out_dir.join("chat-tools.wav"), &t2c.speech, t2c.rate)?;
    // Each node holds its own model + context + mmproj on the GPU.
    drop(chat);
    drop(chat_tools);

    // 3. TTS mode.
    println!("\n[3] tts mode");
    let tts_text = "Hello from the llama cpp plugin. This sentence was spoken by LFM3 Audio.";
    let tts = node(base.clone(), json!({ "response_mode": "tts", "tts_voice": "male" })).await?;
    let t3 = turn(&tts, "tts", RuntimeData::Text(tts_text.into())).await?;
    write_wav(&out_dir.join("tts.wav"), &t3.speech, t3.rate)?;

    // 4. Round trip: transcribe the generated speech with the ASR node.
    println!("\n[4] round trip: ASR of the generated speech");
    for (name, t) in [("chat-turn1", &t2), ("chat-turn2", &t2b), ("tts", &t3)] {
        if t.speech.is_empty() {
            println!("  {name}: NO SPEECH");
            continue;
        }
        print!("  {name}:");
        let back = turn(&asr, &format!("rt-{name}"), audio_env(t.speech.clone(), t.rate, 1)).await?;
        let _ = back;
    }

    println!("\nASR (step 1): {:?}", t1.text.trim());
    println!("WAVs in {}", out_dir.display());
    Ok(())
}
