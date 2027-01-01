//! Many sessions at once on a real model.
//!
//! These need a small chat GGUF, or several separated by `;`:
//!
//!   LLAMA_CPP_TEST_MODEL=model.gguf cargo test --release -- --nocapture
//!
//! (use one ordinary transformer and one hybrid; without the variable they
//! say so and pass).
//!
//! Batched floating point rounds differently from a lone run, so comparing
//! texts would fail for harmless reasons: two nearly equal choices flip, and
//! everything after differs. Instead [`check_alone`] takes the exact tokens a
//! session's cache should hold, decodes them again in a fresh context with
//! nothing else in it, and looks at every token the session picked: the lone
//! model must rank it first, or within [`TOLERANCE`] of the first. A session
//! that saw a wrong or a neighbour's history fails that by a wide margin
//! ([`the_check_notices_a_wrong_history`] makes sure).

use std::sync::Arc;

use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::token::LlamaToken;
use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::traits::StatefulConversationBackend;
use remotemedia_plugin_sdk::types::RuntimeData;
use serde_json::{json, Value};

use super::kv_session::trace::Tokens;
use super::kv_session::SessionKey;
use super::worker::WorkerRequest;
use super::LlamaCppGenerationNode;

/// How far (in logits) below the lone model's first choice a batched
/// session's choice may be.
const TOLERANCE: f32 = 0.5;

struct Ctx;
impl InitializeContextRead for Ctx {
    fn session_id(&self) -> &str {
        "test"
    }
    fn node_id(&self) -> &str {
        "llm"
    }
    fn emit_progress(&self, _: &str, _: &str) {}
}

/// The configured models, each test's runs one after the other.
fn models() -> Vec<String> {
    let list = std::env::var("LLAMA_CPP_TEST_MODEL").unwrap_or_default();
    if list.is_empty() {
        eprintln!("skipped: set LLAMA_CPP_TEST_MODEL to a small chat GGUF");
    }
    list.split(';').filter(|m| !m.is_empty()).map(str::to_string).collect()
}

fn run(test: impl AsyncFn(&str)) {
    // One at a time: each loads a model.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    for model in models() {
        eprintln!("-- {}", model.rsplit('/').next().unwrap_or(&model));
        rt.block_on(test(&model));
    }
}

const SYSTEM: &str = "You are a friendly receptionist. Answer in one short sentence.";

fn params(model: &str, extra: Value) -> Value {
    let mut p = json!({
        "model_path": model,
        "backend": { "threads": 2 },
        "context_size": 1024,
        "max_tokens": 24,
        "temperature": 0.0,
        "repeat_penalty": 1.0,
        "system_prompt": SYSTEM,
        "active_tools": [],
        "max_sessions": 4,
    });
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    p
}

async fn node(model: &str, extra: Value) -> Arc<LlamaCppGenerationNode> {
    let node = LlamaCppGenerationNode::from_params(&params(model, extra)).unwrap();
    node.initialize(&Ctx).await.unwrap();
    Arc::new(node)
}

async fn say(node: &LlamaCppGenerationNode, session: &str, words: &str) -> String {
    let mut text = String::new();
    node.process_streaming(RuntimeData::Text(words.into()), Some(session.into()), |rd| {
        if let RuntimeData::Text(s) = rd {
            text.push_str(&s);
        }
        Ok(())
    })
    .await
    .unwrap();
    text.replace("<|text_end|>", "")
}

async fn control(node: &LlamaCppGenerationNode, session: &str, msg: Value) -> Option<Value> {
    let mut out = None;
    node.process_streaming(RuntimeData::Json(msg), Some(session.into()), |rd| {
        if let RuntimeData::Json(v) = rd {
            out = Some(v);
        }
        Ok(())
    })
    .await
    .unwrap();
    out
}

async fn history(node: &LlamaCppGenerationNode, session: &str) -> String {
    control(node, session, json!({ "kind": "get_history" })).await.unwrap().to_string()
}

/// Start a turn and interrupt it after its first text.
async fn say_and_interrupt(node: &Arc<LlamaCppGenerationNode>, session: &str, words: &str, heard_ms: u64) -> String {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let (n, s, w) = (node.clone(), session.to_string(), words.to_string());
    let turn = tokio::spawn(async move {
        n.process_streaming(RuntimeData::Text(w), Some(s), |rd| {
            if let RuntimeData::Text(t) = rd {
                let _ = tx.send(t);
            }
            Ok(())
        })
        .await
    });
    let mut text = rx.recv().await.unwrap_or_default();
    control(node, session, json!({ "kind": "barge_in", "heard_ms": heard_ms })).await;
    turn.await.unwrap().unwrap();
    while let Ok(t) = rx.try_recv() {
        text.push_str(&t);
    }
    text.replace("<|text_end|>", "")
}

async fn cached(node: &LlamaCppGenerationNode, session: &str) -> Tokens {
    let key = SessionKey { node: node.id(), session: session.into() };
    let (reply, tokens) = tokio::sync::oneshot::channel();
    node.worker().unwrap().send(WorkerRequest::Trace { key, reply }).unwrap();
    tokens.await.unwrap()
}

/// Decode each conversation alone and compare every choice made in it.
/// Returns the largest distance from the lone model's first choice.
///
/// The lone model rounds differently, too, depending on how many tokens it
/// decodes at once: a 135M model's gaps move by up to 0.4. So each choice is
/// judged twice and the smaller gap counts.
fn check_alone(model: &str, conversations: &[(String, Tokens)]) -> f32 {
    let backend = super::backend::get_or_init().unwrap();
    let model = LlamaModel::load_from_file(backend, model, &LlamaModelParams::default().with_n_gpu_layers(0)).unwrap();
    let params = LlamaContextParams::default()
        .with_n_ctx(std::num::NonZeroU32::new(1024))
        .with_n_threads(2)
        .with_n_threads_batch(2);
    let mut ctx = model.new_context(backend, params).unwrap();
    let mut gaps = Vec::new();
    for (_, tokens) in conversations {
        let (a, b) = (gaps_alone(&mut ctx, tokens, 512), gaps_alone(&mut ctx, tokens, 17));
        gaps.extend(a.into_iter().zip(b).map(|(a, b)| a.min(b)));
    }
    assert!(!gaps.is_empty(), "nothing was generated in {:?}", conversations.iter().map(|c| &c.0).collect::<Vec<_>>());
    let worst = gaps.iter().copied().fold(0.0, f32::max);
    let flips = gaps.iter().filter(|g| **g > 0.0).count();
    eprintln!("   {} choices, {flips} not the lone model's first, worst by {worst:.3} logits", gaps.len());
    worst
}

/// For every picked token: how far the lone model, decoding `size` tokens at
/// a time, ranks it below its first choice.
fn gaps_alone(ctx: &mut LlamaContext, tokens: &Tokens, size: usize) -> Vec<f32> {
    ctx.clear_kv_cache_seq(Some(0), None, None).unwrap();
    let mut batch = LlamaBatch::new(size, 1);
    let mut gaps = Vec::new();
    for (b, piece) in tokens.chunks(size).enumerate() {
        batch.clear();
        for (k, (token, _)) in piece.iter().enumerate() {
            let at = b * size + k;
            // The logits that chose the next token.
            let wanted = tokens.get(at + 1).is_some_and(|next| next.1);
            batch.add(LlamaToken(*token), at as i32, &[0], wanted).unwrap();
        }
        ctx.decode(&mut batch).unwrap();
        for k in 0..piece.len() {
            let Some(&(next, true)) = tokens.get(b * size + k + 1) else { continue };
            let logits = ctx.get_logits_ith(k as i32);
            let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            gaps.push(best - logits[next as usize]);
        }
    }
    gaps
}

const QUESTIONS: [&str; 4] =
    ["When do you open?", "Can I bring my dog?", "Where do I park?", "Thank you, what was my name again?"];

#[test]
fn a_session_among_others_answers_as_if_alone() {
    run(async |model| {
        for extra in [json!({}), json!({ "kv_unified": false }), json!({ "prompt_step_tokens": 7 })] {
            let node = node(model, extra).await;
            let calls: Vec<_> = (0..4)
                .map(|i| {
                    let node = node.clone();
                    tokio::spawn(async move {
                        let s = format!("caller-{i}");
                        tokio::time::sleep(std::time::Duration::from_millis(60 * i)).await;
                        say(&node, &s, &format!("Hello, my name is {}.", ["Ada", "Bo", "Cleo", "Dan"][i as usize])).await;
                        for (k, q) in QUESTIONS.iter().enumerate() {
                            match (k + i as usize) % 4 {
                                0 => drop(say_and_interrupt(&node, &s, q, 100).await),
                                1 => drop(say_and_interrupt(&node, &s, q, 5000).await),
                                _ => drop(say(&node, &s, q).await),
                            }
                        }
                    })
                })
                .collect();
            for c in calls {
                c.await.unwrap();
            }
            let mut held = Vec::new();
            for i in 0..4 {
                let s = format!("caller-{i}");
                held.push((s.clone(), cached(&node, &s).await));
            }
            let stats = control(&node, "caller-0", json!({ "kind": "get_stats" })).await.unwrap();
            let shared = stats["reply_tokens"].as_u64().unwrap() as f64 / stats["decodes"].as_u64().unwrap() as f64;
            eprintln!("   {shared:.2} reply tokens per decode");
            drop(node);
            assert!(check_alone(model, &held) < TOLERANCE);
            assert!(shared > 1.2, "replies were not batched: {stats}");
        }
    });
}

#[test]
fn the_check_notices_a_wrong_history() {
    run(async |model| {
        let node = node(model, json!({})).await;
        say(&node, "a", "My name is Ada. Please say my name and tell me when you open.").await;
        say(&node, "b", "I have a grey parrot. Which animal do I have, and what colour is it?").await;
        let (a, b) = (cached(&node, "a").await, cached(&node, "b").await);
        drop(node);
        // a's reply after b's question: what a mix-up of sequences would be.
        let split = |t: &Tokens| t.iter().position(|t| t.1).unwrap();
        let mixed = [&b[..split(&b)], &a[split(&a)..]].concat();
        assert!(check_alone(model, &[("mixed".into(), mixed)]) > 10.0 * TOLERANCE);
    });
}

/// Everything another caller could learn from: replies, history, cache.
async fn assert_unknown(node: &LlamaCppGenerationNode, session: &str, secret: &str, model: &str) {
    let reply = say(node, session, "What is the secret word I told you? Repeat it exactly.").await;
    assert!(!reply.to_lowercase().contains(secret), "{session} heard {secret}: {reply}");
    assert!(!history(node, session).await.to_lowercase().contains(secret));
    let held = cached(node, session).await;
    let backend = super::backend::get_or_init().unwrap();
    let vocab = LlamaModel::load_from_file(backend, model, &LlamaModelParams::default().with_vocab_only(true)).unwrap();
    let bytes: Vec<u8> = held
        .iter()
        .flat_map(|t| vocab.token_to_bytes(LlamaToken(t.0), llama_cpp_4::model::Special::Tokenize).unwrap_or_default())
        .collect();
    let text = String::from_utf8_lossy(&bytes).to_lowercase();
    assert!(!text.contains(secret), "{session}'s cache holds {secret}: {text}");
    if !reply.is_empty() {
        assert!(check_alone(model, &[(session.to_string(), held)]) < TOLERANCE);
    }
}

const SECRET: &str = "xylophone";

#[test]
fn a_secret_stays_in_its_session() {
    run(async |model| {
        // Two sequences, so that every new caller takes over someone's.
        let node = node(model, json!({ "max_sessions": 2 })).await;
        let tell = format!("The secret word is {SECRET}. Remember it.");
        say(&node, "teller", &tell).await;
        assert_unknown(&node, "b", SECRET, model).await;
        // After eviction …
        assert_unknown(&node, "c", SECRET, model).await;
        assert_unknown(&node, "d", SECRET, model).await;
        // … of an interrupted session …
        say_and_interrupt(&node, "teller", &tell, 100).await;
        assert_unknown(&node, "e", SECRET, model).await;
        assert_unknown(&node, "f", SECRET, model).await;
        // … of one whose caller hung up in the middle of a reply.
        let (n, t) = (node.clone(), tell.clone());
        let call = tokio::spawn(async move { say(&n, "teller", &t).await });
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        call.abort();
        assert_unknown(&node, "g", SECRET, model).await;
        assert_unknown(&node, "h", SECRET, model).await;
        // The one it was told to still has it, though evicted meanwhile.
        assert!(history(&node, "teller").await.contains(SECRET));
        say(&node, "teller", "What is the secret word I told you? Then tell me when you open.").await;
        let held = cached(&node, "teller").await;
        assert!(check_alone(model, &[("teller".into(), held)]) < TOLERANCE);
        // Forgotten on request.
        node.reset_history("teller").await.unwrap();
        assert_unknown(&node, "teller", SECRET, model).await;
    });
}

#[test]
fn a_full_worker_refuses_soon_and_recovers() {
    run(async |model| {
        let node = node(model, json!({ "max_sessions": 1, "session_wait_ms": 30, "max_tokens": 200 })).await;
        let n = node.clone();
        let long = tokio::spawn(async move { say(&n, "a", "Count from one to one hundred in words.").await });
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        let refused = node.process_streaming(RuntimeData::Text("Hi".into()), Some("b".into()), |_| Ok(())).await;
        assert!(!long.await.unwrap().is_empty());
        if let Err(e) = refused {
            assert!(e.to_string().contains("max_sessions"), "{e}");
            assert!(!history(&node, "b").await.contains("Hi"), "a refused turn didn't happen");
        } else {
            panic!("the only sequence was busy");
        }
        assert!(!say(&node, "b", "Hello").await.is_empty());
    });
}

#[test]
fn an_interrupted_reply_stops_and_history_follows() {
    run(async |model| {
        let node = node(model, json!({ "max_tokens": 400 })).await;
        let ask = "Count from one to one hundred in words.";
        // Barely heard: only the question stays.
        let cut = say_and_interrupt(&node, "a", ask, 100).await;
        assert!(cut.len() < 300, "it went on: {cut}");
        assert_eq!(history(&node, "a").await.matches("\"assistant\"").count(), 0);
        // Heard: what was written stays too.
        say_and_interrupt(&node, "a", ask, 5000).await;
        assert_eq!(history(&node, "a").await.matches("\"assistant\"").count(), 1);
        // Interrupted before it could start.
        let n = node.clone();
        let turn = tokio::spawn(async move { say(&n, "a", "Never mind.").await });
        tokio::task::yield_now().await;
        control(&node, "a", json!({ "kind": "barge_in", "heard_ms": 0 })).await;
        turn.await.unwrap();
        assert!(history(&node, "a").await.contains("Never mind."));
        assert!(!say(&node, "a", "Hello again.").await.is_empty());
        let held = cached(&node, "a").await;
        assert!(check_alone(model, &[("a".into(), held)]) < TOLERANCE);
    });
}

#[test]
fn a_conversation_that_outgrows_its_context_ends_cleanly() {
    run(async |model| {
        let node = node(model, json!({ "context_size": 128, "max_tokens": 400 })).await;
        let reply = say(&node, "a", "Count from one to one hundred in words.").await;
        assert!(!reply.is_empty());
        let long = "word ".repeat(300);
        let r = node.process_streaming(RuntimeData::Text(long), Some("a".into()), |_| Ok(())).await;
        assert!(r.unwrap_err().to_string().contains("context_size"));
        assert!(!say(&node, "b", "Hello").await.is_empty());
    });
}

fn loads() -> usize {
    super::engine::LOADS.load(std::sync::atomic::Ordering::Relaxed)
}

async fn stat(node: &LlamaCppGenerationNode, name: &str) -> u64 {
    control(node, "stats", json!({ "kind": "get_stats" })).await.unwrap()[name].as_u64().unwrap()
}

#[test]
fn nodes_started_together_load_the_model_once() {
    run(async |model| {
        let before = loads();
        let starts: Vec<_> = (0..6)
            .map(|i| {
                let model = model.to_string();
                // What is each node's own doesn't keep them from sharing.
                let own = json!({ "system_prompt": format!("You are number {i}."), "temperature": 0.1 * i as f64, "max_tokens": 5 + i });
                tokio::spawn(async move { node(&model, own).await })
            })
            .collect();
        let mut nodes = Vec::new();
        for s in starts {
            nodes.push(s.await.unwrap());
        }
        assert_eq!(loads(), before + 1);
        for (i, n) in nodes.iter().enumerate() {
            say(n, "call", "Hello").await;
            assert!(history(n, "call").await.contains(&format!("You are number {i}.")));
        }
        // One worker with four sequences served them all.
        assert_eq!(stat(&nodes[0], "sessions_cached").await, 4);
        assert_eq!(stat(&nodes[5], "sessions_evicted").await, 2);

        // Other settings: another context, the same weights.
        let other = node(model, json!({ "context_size": 512 })).await;
        let own = node(model, json!({ "share_worker": false })).await;
        assert_eq!(loads(), before + 1);
        assert_eq!(stat(&other, "sessions_cached").await + stat(&own, "sessions_cached").await, 0);

        // The last one out unloads it; the next one loads it again.
        drop((nodes, other, own));
        for _ in 0..200 {
            if super::engine::idle() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(super::engine::idle(), "workers are still running");
        assert!(!say(&*node(model, json!({})).await, "call", "Hello").await.is_empty());
        assert_eq!(loads(), before + 2);
    });
}

#[cfg(unix)]
#[test]
fn a_failed_load_is_reported_to_all_and_can_be_tried_again() {
    run(async |model| {
        let path = std::env::temp_dir().join(format!("llama-cpp-plugin-test-{}.gguf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let name = path.to_str().unwrap().to_string();
        for broken in [None, Some("not a model")] {
            if let Some(content) = broken {
                std::fs::write(&path, content).unwrap();
            }
            let tries: Vec<_> = (0..4)
                .map(|_| {
                    let p = params(&name, json!({}));
                    tokio::spawn(async move { LlamaCppGenerationNode::from_params(&p).unwrap().initialize(&Ctx).await })
                })
                .collect();
            for t in tries {
                let e = t.await.unwrap().unwrap_err().to_string();
                assert!(e.contains("Model load failed"), "{e}");
            }
        }
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(std::fs::canonicalize(model).unwrap(), &path).unwrap();
        let reply = say(&*node(&name, json!({})).await, "call", "Hello").await;
        std::fs::remove_file(&path).unwrap();
        assert!(!reply.is_empty());
    });
}

#[test]
fn a_secret_stays_in_its_node() {
    run(async |model| {
        // Every node calls its session the same, as separate calls do.
        let tell = format!("The secret word is {SECRET}. Remember it.");
        let two = json!({ "max_sessions": 2 });
        let teller = node(model, two.clone()).await;
        say(&teller, "call", &tell).await;
        let b = node(model, two.clone()).await;
        assert_unknown(&b, "call", SECRET, model).await;
        // Evicts the teller, and is then in its sequence.
        let c = node(model, two.clone()).await;
        assert_unknown(&c, "call", SECRET, model).await;

        // The teller's node goes in the middle of a reply; the others' go on.
        let long = "Count from one to twenty in words.";
        let (c2, t2) = (c.clone(), tell.clone());
        let other = tokio::spawn(async move { say(&c2, "call", long).await });
        let call = tokio::spawn(async move { say(&teller, "call", &t2).await });
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        call.abort(); // held the last reference to the node
        let _ = call.await;
        assert!(!other.await.unwrap().is_empty());
        let held = cached(&c, "call").await;
        assert!(check_alone(model, &[("c".into(), held)]) < TOLERANCE);
        for _ in 0..2 {
            let next = node(model, two.clone()).await;
            assert_unknown(&next, "call", SECRET, model).await;
        }
        assert_unknown(&b, "call", SECRET, model).await;
        // One-shot calls leave nothing behind either.
        b.process(RuntimeData::Text(tell.clone())).await.unwrap();
        assert_unknown(&c, "call", SECRET, model).await;
        assert!(stat(&c, "sessions_cached").await <= 2);
    });
}

/// Instructions long enough to take several rounds to read.
fn long_system(who: &str) -> String {
    let rules: String = (1..=25).map(|i| format!("Rule {i}: be polite, be brief, and say so if you don't know. ")).collect();
    format!("You are the receptionist of {who}. {rules}")
}

#[test]
fn sessions_share_a_beginning() {
    run(async |model| {
        let ours = json!({ "system_prompt": long_system("the library"), "max_sessions": 6 });
        let first = node(model, ours.clone()).await;
        let mut nodes = vec![first.clone()];
        for _ in 0..3 {
            nodes.push(node(model, ours.clone()).await);
        }
        let mut theirs = ours.clone();
        theirs["system_prompt"] = long_system("the museum").into();
        let other = node(model, theirs).await;

        // All at once: one reads it, the others wait for that.
        let calls: Vec<_> = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let n = n.clone();
                tokio::spawn(async move { say(&n, "call", &format!("Hello, this is caller {i}.")).await })
            })
            .collect();
        for c in calls {
            assert!(!c.await.unwrap().is_empty());
        }
        assert_eq!(stat(&first, "prompts_shared").await, 3);
        let read = stat(&first, "prompt_tokens").await;
        let beginning = cached(&first, "call").await.len() as u64;
        assert!(read < 2 * beginning, "{read} tokens read by four sessions of {beginning}");

        // Another text isn't given to anyone, however similar.
        say(&other, "call", "Hello.").await;
        assert_eq!(stat(&first, "prompts_shared").await, 3);
        let mut held = Vec::new();
        for (i, n) in nodes.iter().chain([&other]).enumerate() {
            say(n, "call", QUESTIONS[i % 4]).await;
            held.push((format!("caller {i}"), cached(n, "call").await));
        }
        drop((first, nodes, other));
        assert!(check_alone(model, &held) < TOLERANCE);
    });
}

#[test]
fn a_beginning_survives_whoever_read_it() {
    run(async |model| {
        let ours = json!({ "system_prompt": long_system("the library"), "max_sessions": 3, "prompt_step_tokens": 32, "batch_size": 32 });
        let a = node(model, ours.clone()).await;
        let b = node(model, ours.clone()).await;
        // The reader hangs up halfway; the one waiting for it reads on its own.
        let a2 = a.clone();
        let reader = tokio::spawn(async move { say(&a2, "call", &format!("The secret word is {SECRET}.")).await });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let b2 = b.clone();
        let waiting = tokio::spawn(async move { say(&b2, "call", "Hello.").await });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        reader.abort();
        assert!(!waiting.await.unwrap().is_empty());
        // A node goes, too; the beginning stays, and only that.
        drop(a);
        let c = node(model, ours.clone()).await;
        say(&c, "warm", &format!("The secret word is {SECRET}.")).await;
        c.reset_history("warm").await.unwrap();
        for s in ["x", "y", "z", "w"] {
            assert_unknown(&c, s, SECRET, model).await;
        }
        assert!(stat(&c, "prompts_shared").await >= 4);
        drop(b);
        // Without the feature nothing is shared.
        let mut off = ours.clone();
        off["shared_prompts"] = 0.into();
        let off = node(model, off).await;
        say(&off, "x", "Hello.").await;
        say(&off, "y", "Hello.").await;
        assert_eq!(stat(&off, "prompts_shared").await, 0);
        assert!(check_alone(model, &[("off".into(), cached(&off, "y").await)]) < TOLERANCE);
    });
}

#[test]
fn a_later_turn_reads_only_what_is_new() {
    run(async |model| {
        let node = node(model, json!({ "system_prompt": long_system("the library") })).await;
        say(&node, "a", QUESTIONS[0]).await;
        let mut before = stat(&node, "prompt_tokens").await;
        // At most the last reply, its frame and the new question; never the
        // instructions or the whole conversation.
        for turn in 0..6 {
            say(&node, "a", QUESTIONS[turn % 4]).await;
            let now = stat(&node, "prompt_tokens").await;
            assert!(now - before < 130, "turn {turn} read {} tokens", now - before);
            before = now;
        }
        assert_eq!(stat(&node, "prompts_shared").await, 0);
        let held = cached(&node, "a").await;
        drop(node);
        assert!(check_alone(model, &[("a".into(), held)]) < TOLERANCE);
    });
}
