//! Streaming transcription (`response_mode: live_asr`) through the real
//! `LlamaCppGenerationNode`: audio goes in as 20 ms frames, transcript text
//! streams out while the audio is still arriving.
//!
//!   cargo run --release --example lfm3_live_asr -- <model.gguf> <mmproj.gguf> <speech.wav>

use std::path::Path;
use std::time::{Duration, Instant};

use llama_cpp_plugin::LlamaCppGenerationNode;
use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::types::{split_text_str, RuntimeData};
use serde_json::json;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

struct Ctx;
impl InitializeContextRead for Ctx {
    fn session_id(&self) -> &str {
        "lfm3-live-asr"
    }
    fn node_id(&self) -> &str {
        "asr"
    }
    fn emit_progress(&self, _status: &str, _message: &str) {}
}

/// Minimal PCM16 WAV reader.
fn read_wav(path: &Path) -> Res<(Vec<f32>, u32, u32)> {
    let b = std::fs::read(path)?;
    let (mut i, mut fmt, mut data) = (12usize, None, None);
    while i + 8 <= b.len() {
        let len = u32::from_le_bytes(b[i + 4..i + 8].try_into()?) as usize;
        let body = &b[i + 8..(i + 8 + len).min(b.len())];
        match &b[i..i + 4] {
            b"fmt " => {
                fmt = Some((
                    u16::from_le_bytes(body[2..4].try_into()?) as u32,
                    u32::from_le_bytes(body[4..8].try_into()?),
                ))
            }
            b"data" => data = Some(body.to_vec()),
            _ => {}
        }
        i += 8 + len + (len & 1);
    }
    let (ch, rate) = fmt.ok_or("no fmt chunk")?;
    let pcm = data
        .ok_or("no data chunk")?
        .chunks_exact(2)
        .map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0)
        .collect();
    Ok((pcm, rate, ch))
}

fn frame(samples: &[f32], rate: u32, ch: u32) -> RuntimeData {
    RuntimeData::Audio {
        samples: samples.to_vec().into(),
        sample_rate: rate,
        channels: ch,
        stream_id: None,
        timestamp_us: None,
        arrival_ts_us: None,
        metadata: None,
    }
}

fn control(kind: &str) -> RuntimeData {
    RuntimeData::Json(json!({ "kind": kind }))
}

/// Everything the node sent, with the wall time it arrived at.
#[derive(Default)]
struct Log {
    deltas: Vec<(Duration, String)>,
    finals: Vec<(Duration, serde_json::Value)>,
}

async fn send(node: &LlamaCppGenerationNode, session: &str, data: RuntimeData, t0: Instant, log: &mut Log) -> Res<()> {
    node.process_streaming(data, Some(session.to_string()), |rd| {
        match rd {
            RuntimeData::Text(s) => log.deltas.push((t0.elapsed(), split_text_str(&s).1.to_string())),
            RuntimeData::Json(v) => log.finals.push((t0.elapsed(), v)),
            _ => {}
        }
        Ok(())
    })
    .await?;
    Ok(())
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Res<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()))
        .init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, mmproj, wav] = args.as_slice() else {
        return Err("usage: lfm3_live_asr <model.gguf> <mmproj.gguf> <speech.wav>".into());
    };
    let (pcm, rate, ch) = read_wav(Path::new(wav))?;
    let secs = pcm.len() as f32 / rate as f32 / ch as f32;
    println!("input: {wav} ({secs:.2} s, {rate} Hz, {ch} ch)");

    let node = LlamaCppGenerationNode::from_params(&json!({
        "model_path": model,
        "mmproj_path": mmproj,
        "backend": { "gpu_offload": "all" },
        "response_mode": "live_asr",
    }))?;
    node.initialize(&Ctx).await?;

    let frame_len = (rate as usize / 50) * ch as usize; // 20 ms

    // 1. Real-time paced, with a pause flush after the first sentence.
    println!("\n[1] real-time, 20 ms frames, flush at 3.4 s, end at {secs:.2} s");
    let mut log = Log::default();
    let t0 = Instant::now();
    let pause_at = (3.4 * rate as f32) as usize * ch as usize;
    let mut flushed = false;
    for (i, f) in pcm.chunks(frame_len).enumerate() {
        let due = Duration::from_millis(20 * i as u64);
        if let Some(wait) = due.checked_sub(t0.elapsed()) {
            tokio::time::sleep(wait).await;
        }
        send(&node, "rt", frame(f, rate, ch), t0, &mut log).await?;
        if !flushed && (i + 1) * frame_len >= pause_at {
            send(&node, "rt", control("audio_stream_flush"), t0, &mut log).await?;
            flushed = true;
        }
    }
    let audio_done = t0.elapsed();
    send(&node, "rt", control("audio_stream_end"), t0, &mut log).await?;
    for (t, d) in &log.deltas {
        println!("  {:>6} ms  +{d:?}", t.as_millis());
    }
    for (t, v) in &log.finals {
        println!("  {:>6} ms  FINAL {v}", t.as_millis());
    }
    let last = log.finals.last().map(|(t, _)| *t).unwrap_or_default();
    println!(
        "  audio ended at {} ms; final transcript {} ms after the end",
        audio_done.as_millis(),
        last.saturating_sub(audio_done).as_millis()
    );

    // 2. Long stream (> 30 s) at full speed: crosses the model's sequence restart.
    let reps = (35.0 / secs).ceil() as usize;
    println!("\n[2] {reps}x the clip back to back ({:.0} s), as fast as possible", secs * reps as f32);
    let mut log = Log::default();
    let t0 = Instant::now();
    for _ in 0..reps {
        for f in pcm.chunks(frame_len) {
            send(&node, "long", frame(f, rate, ch), t0, &mut log).await?;
        }
    }
    send(&node, "long", control("audio_stream_end"), t0, &mut log).await?;
    let text: String = log.deltas.iter().map(|(_, d)| d.as_str()).collect();
    println!("  {:.2?} for {:.0} s of audio", t0.elapsed(), secs * reps as f32);
    println!("  transcript: {:?}", text.trim());
    println!(
        "  'quick brown fox' x{}, 'Tuesday' x{}",
        text.matches("quick brown fox").count(),
        text.matches("Tuesday").count()
    );

    // 3. One-shot process(): the whole clip, end, joined text.
    println!("\n[3] process() one-shot");
    let t0 = Instant::now();
    let out = node.process(frame(&pcm, rate, ch)).await?;
    if let RuntimeData::Text(s) = out {
        println!("  {:.2?}: {:?}", t0.elapsed(), s.trim());
    }
    Ok(())
}
