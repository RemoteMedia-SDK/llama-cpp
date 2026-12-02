//! Persistent multi-session cache, streamed audio turns and barge-in on
//! LFM3-Audio, through the real `LlamaCppGenerationNode`. Run with
//! `RUST_LOG=llama_cpp_plugin=info` to see per-turn `n_decoded` / `n_reused`
//! and the barge-in decisions.
//!
//!   cargo run --release --example lfm3_sessions -- <model.gguf> <mmproj.gguf> <speech.wav>

use std::path::Path;
use std::time::{Duration, Instant};

use llama_cpp_plugin::LlamaCppGenerationNode;
use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::traits::InterruptableBackend;
use remotemedia_plugin_sdk::types::{split_text_str, RuntimeData};
use serde_json::{json, Value};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

struct Ctx;
impl InitializeContextRead for Ctx {
    fn session_id(&self) -> &str {
        "lfm3-sessions"
    }
    fn node_id(&self) -> &str {
        "llm"
    }
    fn emit_progress(&self, _: &str, _: &str) {}
}

fn read_wav(path: &Path) -> Res<(Vec<f32>, u32, u32)> {
    let b = std::fs::read(path)?;
    let (mut i, mut fmt, mut data) = (12usize, None, None);
    while i + 8 <= b.len() {
        let len = u32::from_le_bytes(b[i + 4..i + 8].try_into()?) as usize;
        let body = &b[i + 8..(i + 8 + len).min(b.len())];
        match &b[i..i + 4] {
            b"fmt " => {
                fmt = Some((u16::from_le_bytes(body[2..4].try_into()?) as u32, u32::from_le_bytes(body[4..8].try_into()?)))
            }
            b"data" => data = Some(body.to_vec()),
            _ => {}
        }
        i += 8 + len + (len & 1);
    }
    let (ch, rate) = fmt.ok_or("no fmt")?;
    let pcm = data
        .ok_or("no data")?
        .chunks_exact(2)
        .map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0)
        .collect();
    Ok((pcm, rate, ch))
}

fn audio(samples: &[f32], rate: u32, ch: u32) -> RuntimeData {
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

fn kind(k: &str) -> RuntimeData {
    RuntimeData::Json(json!({ "kind": k }))
}

#[derive(Default, Debug)]
struct Out {
    text: String,
    speech_s: f32,
    first_audio: Option<Duration>,
}

async fn turn(node: &LlamaCppGenerationNode, session: &str, data: RuntimeData) -> Res<Out> {
    let t = Instant::now();
    let mut o = Out::default();
    node.process_streaming(data, Some(session.into()), |rd| {
        match rd {
            RuntimeData::Text(s) => o.text.push_str(split_text_str(&s).1),
            RuntimeData::Audio { samples, sample_rate, .. } => {
                o.first_audio.get_or_insert(t.elapsed());
                o.speech_s += samples.len() as f32 / sample_rate as f32;
            }
            _ => {}
        }
        Ok(())
    })
    .await?;
    if let Some(s) = o.text.trim_end().strip_suffix("<|text_end|>") {
        o.text = s.trim().to_string();
    }
    Ok(o)
}

async fn say(node: &LlamaCppGenerationNode, session: &str, text: &str) -> Res<Out> {
    let o = turn(node, session, RuntimeData::Text(text.into())).await?;
    println!("  [{session}] > {text}\n  [{session}] < {:?} ({:.1} s speech)", o.text, o.speech_s);
    Ok(o)
}

async fn history(node: &LlamaCppGenerationNode, session: &str) -> Res<Vec<Value>> {
    let mut h = Vec::new();
    node.process_streaming(kind("get_history"), Some(session.into()), |rd| {
        if let RuntimeData::Json(v) = rd {
            h = v["messages"].as_array().cloned().unwrap_or_default();
        }
        Ok(())
    })
    .await?;
    Ok(h)
}

fn check(label: &str, ok: bool) {
    println!("  {} {label}", if ok { "PASS" } else { "FAIL" });
}

async fn node(model: &str, mmproj: &str, extra: Value) -> Res<LlamaCppGenerationNode> {
    let mut cfg = json!({
        "model_path": model,
        "mmproj_path": mmproj,
        "backend": { "gpu_offload": "all" },
        "response_mode": "mixed",
        "temperature": 0.0,
        "seed": 42,
        "active_tools": [],
        "max_tokens": 300,
    });
    for (k, v) in extra.as_object().unwrap() {
        cfg[k] = v.clone();
    }
    let n = LlamaCppGenerationNode::from_params(&cfg)?;
    n.initialize(&Ctx).await?;
    Ok(n)
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Res<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()))
        .init();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [model, mmproj, wav] = a.as_slice() else {
        return Err("usage: lfm3_sessions <model.gguf> <mmproj.gguf> <speech.wav>".into());
    };
    let (pcm, rate, ch) = read_wav(Path::new(wav))?;

    // A. Two sessions interleaved: each keeps its own cached conversation.
    println!("\n[A] two sessions, interleaved");
    let n = node(model, mmproj, json!({})).await?;
    say(&n, "alice", "Hi, I'm Alice. My favourite colour is green.").await?;
    say(&n, "bob", "Hello, I'm Bob. I have a dog called Rex.").await?;
    let a2 = say(&n, "alice", "What is my favourite colour?").await?;
    let b2 = say(&n, "bob", "What is my dog called?").await?;
    let a3 = say(&n, "alice", "And what is my name?").await?;
    let b3 = say(&n, "bob", "And what is my name?").await?;
    check("alice: green", a2.text.to_lowercase().contains("green"));
    check("bob: Rex", b2.text.contains("Rex"));
    check("alice: Alice", a3.text.contains("Alice"));
    check("bob: Bob", b3.text.contains("Bob"));
    drop(n);

    // B. More sessions than slots: evicted sessions are rebuilt from history.
    println!("\n[B] max_sessions 2, three sessions (eviction + rebuild)");
    let n = node(model, mmproj, json!({ "max_sessions": 2 })).await?;
    say(&n, "s1", "Remember the number 41.").await?;
    say(&n, "s2", "Remember the number 72.").await?;
    say(&n, "s3", "Remember the number 13.").await?;
    let r1 = say(&n, "s1", "Which number did I ask you to remember?").await?;
    let r2 = say(&n, "s2", "Which number did I ask you to remember?").await?;
    let norm = |s: &str| s.replace('\u{2011}', "-").to_lowercase();
    check("s1: 41", norm(&r1.text).contains("41") || norm(&r1.text).contains("forty-one"));
    check("s2: 72", norm(&r2.text).contains("72") || norm(&r2.text).contains("seventy-two"));
    drop(n);

    // C. Streamed audio turn vs clip turn: time from the end of the user's
    // speech to the first reply audio, median of 7 alternating trials on the
    // same (warm) node. A clip turn's audio only arrives once it ended.
    println!("\n[C] streamed vs clip audio turn (7 trials each)");
    let n = node(model, mmproj, json!({ "audio_turns": "stream" })).await?;
    let clip_node = node(model, mmproj, json!({})).await?;
    let frame = (rate as usize / 50) * ch as usize;
    let (mut t_clip, mut t_stream) = (Vec::new(), Vec::new());
    let mut last = Out::default();
    for trial in 0..7 {
        let c = turn(&clip_node, &format!("clip{trial}"), audio(&pcm, rate, ch)).await?;
        t_clip.push(c.first_audio.unwrap_or(Duration::MAX));
        let t0 = Instant::now();
        let id = format!("stream{trial}");
        for (i, f) in pcm.chunks(frame).enumerate() {
            if let Some(w) = Duration::from_millis(20 * i as u64).checked_sub(t0.elapsed()) {
                tokio::time::sleep(w).await;
            }
            turn(&n, &id, audio(f, rate, ch)).await?;
        }
        last = turn(&n, &id, kind("audio_stream_end")).await?;
        t_stream.push(last.first_audio.unwrap_or(Duration::MAX));
        println!("  trial {trial}: clip {:?}, stream {:?}", t_clip[trial], t_stream[trial]);
    }
    t_clip.sort();
    t_stream.sort();
    println!("  median first reply audio: clip {:?}, stream {:?}", t_clip[3], t_stream[3]);
    check("streamed turn understood (Tuesday)", last.text.contains("Tuesday"));
    let f = say(&n, "stream2", "What day did I mention?").await?;
    check("follow-up uses the streamed audio turn", f.text.contains("Tuesday"));
    drop(n);
    drop(clip_node);

    // D. Barge-in.
    println!("\n[D] barge-in");
    let n = node(model, mmproj, json!({ "max_audio_steps": 4096 })).await?;
    let story = "Tell me a long story about a lighthouse keeper named Tom.";

    // D1: after the reply finished, only ~1 s was heard -> rolled back.
    say(&n, "d1", story).await?;
    n.process_streaming(RuntimeData::Json(json!({ "kind": "barge_in", "heard_ms": 1000 })), Some("d1".into()), |_| Ok(()))
        .await?;
    let h = history(&n, "d1").await?;
    check("d1 (<2 s heard): reply rolled back, user turn kept", h.last().map(|m| m["role"] == "user").unwrap_or(false));

    // D2: after the reply finished, ~3 s was heard -> kept, truncated.
    let full = say(&n, "d2", story).await?;
    n.process_streaming(RuntimeData::Json(json!({ "kind": "barge_in", "heard_ms": 3000 })), Some("d2".into()), |_| Ok(()))
        .await?;
    let h = history(&n, "d2").await?;
    let kept = h.last().and_then(|m| m["content"].as_str()).unwrap_or("").to_string();
    println!("  d2 full reply {} chars / {:.1} s; kept {:?}", full.text.len(), full.speech_s, kept);
    check(
        "d2 (3 s heard): reply kept, truncated to the heard part",
        h.last().map(|m| m["role"] == "assistant").unwrap_or(false) && !kept.is_empty() && kept.len() < full.text.len(),
    );
    let q = say(&n, "d2", "What were you just telling me about?").await?;
    check("d2: follow-up knows the heard part (Tom / lighthouse)", q.text.contains("Tom") || q.text.to_lowercase().contains("lighthouse"));

    // D3: barge-in while the reply is still being generated (estimate from timing).
    let started = Instant::now();
    let (r, _) = tokio::join!(turn(&n, "d3", RuntimeData::Text(story.into())), async {
        tokio::time::sleep(Duration::from_millis(3800)).await;
        n.request_cancel("d3").await
    });
    let r = r?;
    let h = history(&n, "d3").await?;
    let kept = h.last().and_then(|m| m["content"].as_str()).unwrap_or("").to_string();
    println!(
        "  d3 cancelled at 3.8 s (first audio at {:?}), generated {:.1} s speech; kept {:?}",
        r.first_audio,
        r.speech_s,
        kept
    );
    let _ = started;
    check("d3 (mid-generation, ~3.5 s heard): truncated reply kept", h.last().map(|m| m["role"] == "assistant").unwrap_or(false) && !kept.is_empty());
    let q = say(&n, "d3", "Please continue the story.").await?;
    check("d3: continues without a rebuild (see n_reused)", !q.text.is_empty());
    drop(n);

    // E. Host-pipeline integration (desk-call): one GPU, Kokoro-style speech
    //    metadata, the playout hold, and a coordinator barge-in — the host
    //    drops the in-flight call, then sends the `barge_in` aux envelope.
    println!("\n[E] host integration: main_gpu, speech_end, playout hold, coordinator barge");
    let n = node(model, mmproj, json!({ "backend": { "gpu_offload": "all", "main_gpu": 1 }, "playout_latency_ms": 300 })).await?;
    let t0 = Instant::now();
    let mut kinds: Vec<String> = Vec::new();
    let mut epochs = Vec::new();
    let mut first_audio = None;
    let mut audio_s = 0.0f32;
    n.process_streaming(RuntimeData::Text("Say hello in one short sentence.".into()), Some("e1".into()), |rd| {
        match &rd {
            RuntimeData::Text(s) => kinds.push(format!("text:{}", split_text_str(s).1)),
            RuntimeData::Audio { samples, sample_rate, metadata, .. } => {
                first_audio.get_or_insert(t0.elapsed());
                audio_s += samples.len() as f32 / *sample_rate as f32;
                if let Some(m) = metadata {
                    epochs.push((m["speech_epoch"].as_u64(), m["pts_us"].as_u64()));
                }
                kinds.push("audio".into());
            }
            RuntimeData::Json(v) => kinds.push(format!("json:{}", v["kind"].as_str().unwrap_or("?"))),
            _ => {}
        }
        Ok(())
    })
    .await?;
    let total = t0.elapsed();
    let last = kinds.last().cloned().unwrap_or_default();
    let n_sentinels = kinds.iter().filter(|k| k.contains("<|text_end|>")).count();
    println!("  first audio {first_audio:?}, {audio_s:.2} s speech, call returned after {total:?}; last = {last:?}");
    check("e: <|text_end|> is one chunk, last", last == "text:<|text_end|>" && n_sentinels == 1);
    check("e: speech_end precedes it", kinds.iter().rev().nth(1).map(|k| k == "json:speech_end").unwrap_or(false));
    check("e: audio stamped (epoch 0, pts from 0)", epochs.first() == Some(&(Some(0), Some(0))));
    let hold_until = first_audio.unwrap_or_default() + Duration::from_millis(300) + Duration::from_secs_f32(audio_s);
    check("e: <|text_end|> held until playout", total + Duration::from_millis(30) >= hold_until);

    // Host-style barge: drop the call ~2.5 s into a long reply, then the aux envelope.
    let dropped = tokio::time::timeout(Duration::from_millis(2500), turn(&n, "e1", RuntimeData::Text(story.into()))).await;
    check("e: call dropped mid-reply", dropped.is_err());
    n.process_control_message(
        RuntimeData::Json(json!({ "__aux_port__": "barge_in", "payload": { "text": "barge" } })),
        Some("e1".into()),
    )
    .await?;
    tokio::time::sleep(Duration::from_millis(300)).await; // resolved asynchronously, like the host
    let h = history(&n, "e1").await?;
    let roles: Vec<&str> = h.iter().filter_map(|m| m["role"].as_str()).collect();
    println!("  history after barge: {roles:?}; last = {:?}", h.last().map(|m| &m["content"]));
    check("e: barge kept the user turn (no rebuild / no error)", roles.len() >= 4);
    // The next reply starts a new speech epoch.
    let mut next_epoch = None;
    n.process_streaming(RuntimeData::Text("Thanks, that's all.".into()), Some("e1".into()), |rd| {
        if let RuntimeData::Audio { metadata: Some(m), .. } = &rd {
            next_epoch.get_or_insert((m["speech_epoch"].as_u64(), m["pts_us"].as_u64()));
        }
        Ok(())
    })
    .await?;
    check("e: next reply on epoch 1 from pts 0", next_epoch == Some((Some(1), Some(0))));
    Ok(())
}
