//! Many phone-like callers at once: how long each waits for the reply.
//!
//! Every caller has its own conversation (a system prompt with tools of about
//! 1,100 tokens, then 5 to 9 short turns), starts at its own moment, pauses
//! between turns as if listening and speaking, and sometimes interrupts a
//! reply. The same calls run against the node in this process or, with
//! `--server`, against a llama-server over HTTP:
//!
//!   cargo run --release --example concurrent_callers -- model.gguf --gpu
//!   llama-server -m model.gguf -ngl 99 -np 24 -c 98304 --jinja --port 8080
//!   cargo run --release --example concurrent_callers -- model.gguf --server 127.0.0.1:8080
//!
//! With pauses, tokens per second say how much was asked for, not how much the
//! machine can do. `--saturate` measures that: everybody starts at once, asks
//! three times for a reply that runs to `--max-tokens`, and never pauses.
//!
//! `scripts/compare-callers.sh` runs several builds and a llama-server in
//! turns, several times, and prints `--summary` of all runs.
//!
//! `--checkpoints` instead times what a rollback point costs on this model:
//! saving and restoring the state that can't be trimmed (hybrid and recurrent
//! models), next to decoding tokens again:
//!
//!   cargo run --release --example concurrent_callers -- model.gguf --gpu --checkpoints
//!
//! Options (defaults in brackets):
//!   --callers 1,8,16,24   numbers of callers to run, one after another
//!   --slots N             `max_sessions` [the number of callers, at least 4]
//!   --context N           `context_size` per session [4096]
//!   --max-tokens N        longest reply [96]
//!   --pace F              pauses as a share of real time; 0 = none [1.0]
//!   --one-node            one node for all callers [one node per caller]
//!   --no-interrupts       every reply is heard to its end
//!   --saturate            equal work, no pauses (see above)
//!   --label NAME          name of this side in the table
//!   --stats               also print the node's own counters
//!   --set KEY=JSON        any other node parameter, e.g. --set backend.threads=8 (repeatable)
//!   --checkpoints         time rollback points and exit
//!   --show                print the first caller's conversation
//!   --json FILE           append one JSON line per run
//!   --summary FILE        pool the runs in such a file, print a table, exit
//!
//! Times count from sending the user's words to the first text, and to the end
//! of the first sentence. Tokens are counted by tokenizing the received text,
//! the same way for both sides.

use std::sync::Arc;
use std::time::{Duration, Instant};

use llama_cpp_plugin::LlamaCppGenerationNode;
use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::types::{split_text_str, RuntimeData};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Ctx;
impl InitializeContextRead for Ctx {
    fn session_id(&self) -> &str {
        "concurrent-callers"
    }
    fn node_id(&self) -> &str {
        "llm"
    }
    fn emit_progress(&self, _: &str, _: &str) {}
}

// ---------------------------------------------------------------------------
// The calls
// ---------------------------------------------------------------------------

const SYSTEM: &str = "You answer the telephone of a public library. Your words are spoken aloud, so \
answer in one or two short plain sentences without lists, markdown, emoji or stage directions. Be warm, \
calm and to the point.\n\n\
About the library:\n\
- It is open Monday to Friday from nine in the morning to eight in the evening, Saturday from ten to five, \
and closed on Sunday and on public holidays.\n\
- A library card is free for everyone who lives in the city. A visitor card costs five euros and is valid \
for three months. To collect a card a person brings a photo identification and a proof of address.\n\
- Books can be borrowed for four weeks, films and games for one week. A loan can be extended twice unless \
another reader has reserved the item. Late items cost twenty cents a day, at most eight euros an item.\n\
- Up to thirty items can be out on one card. Reserved items wait at the front desk for seven days.\n\
- There are six study rooms on the second floor. A room can be booked for up to three hours a day, at most \
two weeks ahead. Rooms two and five have a large screen.\n\
- The children's hour is on Wednesday at three and on Saturday at eleven. The reading group meets on the \
first Thursday of each month at half past six. The repair cafe is on the last Saturday of the month.\n\
- Printing costs ten cents a page in black and white and forty cents in colour. Scanning is free.\n\
- The building has a lift, a quiet room, and an accessible toilet on every floor. Dogs may come in only as \
assistance animals. The car park behind the building is free for the first two hours.\n\n\
Rules:\n\
- Greet the caller only once. Ask one question at a time and wait for the answer.\n\
- Repeat dates, times and names back to the caller before you book or change anything.\n\
- If you do not know something, say so and offer to take a message for a librarian.\n\
- Never read out another reader's name, address, loans or reservations.\n\
- If the caller is upset, acknowledge it in a few words and then help.\n\
- When the caller says goodbye, wish them a good day and stop.";

fn tools() -> Value {
    let tool = |name: &str, description: &str, properties: Value, required: Value| {
        json!({ "name": name, "description": description, "kind": "side_effect",
                "parameters": { "type": "object", "properties": properties, "required": required } })
    };
    json!([
        tool("search_catalogue", "Search the library catalogue by title, author or subject. Use it before you \
              say whether the library has an item.",
            json!({ "query": { "type": "string", "description": "What the caller is looking for" },
                    "kind": { "type": "string", "enum": ["book", "film", "game", "any"] } }), json!(["query"])),
        tool("extend_loan", "Extend a loan by its normal period. Fails if another reader reserved the item.",
            json!({ "card_number": { "type": "string", "description": "Eight digits on the back of the card" },
                    "title": { "type": "string" } }), json!(["card_number", "title"])),
        tool("book_study_room", "Book a study room. Confirm the day, the time and the length with the caller first.",
            json!({ "day": { "type": "string", "description": "ISO date" }, "start": { "type": "string", "description": "24-hour time" },
                    "hours": { "type": "number", "minimum": 0.5, "maximum": 3 }, "name": { "type": "string" } }),
            json!(["day", "start", "hours", "name"])),
        tool("take_message", "Leave a message for a librarian who calls back on the next working day.",
            json!({ "name": { "type": "string" }, "phone": { "type": "string" }, "message": { "type": "string" } }),
            json!(["phone", "message"])),
        tool("end_call", "Hang up after the caller has said goodbye.", json!({}), json!([])),
    ])
}

const TURNS: [&str; 9] = [
    "Hello, are you open today? It is a Tuesday.",
    "And until what time on Saturday?",
    "I would like to get a library card. What do I need to bring?",
    "I live just outside the city, what does it cost for me?",
    "How long can I keep a book?",
    "What happens if I bring it back a week late?",
    "Can I park my car near the building?",
    "Is there something for small children on Wednesday?",
    "Thank you, that is all. Goodbye.",
];

/// A small deterministic generator: the same calls every time.
struct Rng(u64);
impl Rng {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % below
    }
}

// ---------------------------------------------------------------------------
// The two sides
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
struct Reply {
    text: String,
    first_text: Option<Duration>,
    first_sentence: Option<Duration>,
    total: Duration,
    interrupted: bool,
}

impl Reply {
    fn push(&mut self, s: &str, at: Duration) {
        if s.trim().is_empty() && self.text.is_empty() {
            return;
        }
        self.first_text.get_or_insert(at);
        self.text.push_str(s);
        if self.first_sentence.is_none() && self.text.trim_end().contains(['.', '?', '!']) {
            self.first_sentence = Some(at);
        }
        self.total = at;
    }

    /// Take off the node's end-of-reply mark, which may arrive in pieces.
    fn finish(mut self) -> Self {
        if let Some((text, _)) = self.text.split_once("<|text_end|>") {
            self.text = text.to_string();
        }
        if self.text.trim().is_empty() {
            self.first_text = None;
        }
        self
    }
}

enum Side {
    Node { node: Arc<LlamaCppGenerationNode>, session: String },
    Server { addr: String, history: Vec<Value>, tools: Value, max_tokens: u32 },
}

impl Side {
    /// One turn. With `cut`, the caller interrupts that long after the first text.
    async fn turn(&mut self, words: &str, cut: Option<Duration>) -> Res<Reply> {
        match self {
            Side::Node { node, session } => {
                let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(String, Duration)>();
                let t = Instant::now();
                let (n, s, words) = (node.clone(), session.clone(), words.to_string());
                let run = tokio::spawn(async move {
                    n.process_streaming(RuntimeData::Text(words), Some(s), |rd| {
                        if let RuntimeData::Text(s) = rd {
                            let _ = tx.send((split_text_str(&s).1.to_string(), t.elapsed()));
                        }
                        Ok(())
                    })
                    .await
                });
                let mut reply = Reply::default();
                let mut stop = None;
                loop {
                    let sleep = async {
                        match stop {
                            Some(at) => tokio::time::sleep_until(at).await,
                            None => std::future::pending().await,
                        }
                    };
                    tokio::select! {
                        piece = rx.recv() => match piece {
                            Some((s, at)) => reply.push(&s, at),
                            None => break,
                        },
                        () = sleep => {
                            reply.interrupted = true;
                            let heard = cut.unwrap().as_millis() as u64;
                            node.process_streaming(json_msg(json!({ "kind": "barge_in", "heard_ms": heard })), Some(session.clone()), |_| Ok(())).await?;
                            stop = None;
                        }
                    }
                    if let (Some(first), Some(cut), None, false) = (reply.first_text, cut, stop, reply.interrupted) {
                        stop = Some((t + first + cut).into());
                    }
                }
                run.await??;
                Ok(reply.finish())
            }
            Side::Server { addr, history, tools, max_tokens } => {
                history.push(json!({ "role": "user", "content": words }));
                let body = json!({
                    "messages": history, "tools": tools, "stream": true, "temperature": 0.0,
                    "repeat_penalty": 1.0, "max_tokens": max_tokens, "cache_prompt": true,
                    "chat_template_kwargs": { "enable_thinking": false },
                })
                .to_string();
                let t = Instant::now();
                let reply = http_stream(addr, &body, t, cut).await?;
                // An interrupted caller heard only the beginning, like the node's rule for short replies.
                if !reply.interrupted && !reply.text.is_empty() {
                    history.push(json!({ "role": "assistant", "content": reply.text }));
                }
                Ok(reply)
            }
        }
    }
}

fn json_msg(v: Value) -> RuntimeData {
    RuntimeData::Json(v)
}

/// POST a streaming chat completion and read its events; dropping the
/// connection is how a llama-server client interrupts.
async fn http_stream(addr: &str, body: &str, t: Instant, cut: Option<Duration>) -> Res<Reply> {
    let mut sock = tokio::net::TcpStream::connect(addr).await?;
    sock.set_nodelay(true)?;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    sock.write_all(head.as_bytes()).await?;
    sock.write_all(body.as_bytes()).await?;
    let mut lines = BufReader::new(sock).lines();
    let status = lines.next_line().await?.unwrap_or_default();
    if !status.contains(" 200") {
        let mut rest = String::new();
        while let Ok(Some(l)) = lines.next_line().await {
            rest.push_str(&l);
        }
        return Err(format!("server said {status}: {rest}").into());
    }
    let mut reply = Reply::default();
    while let Some(line) = lines.next_line().await? {
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data.trim() == "[DONE]" {
            break;
        }
        let v: Value = serde_json::from_str(data)?;
        let delta = &v["choices"][0]["delta"];
        if let Some(s) = delta["content"].as_str() {
            reply.push(s, t.elapsed());
        }
        // The node hides tool calls from the text; count their time, not their text.
        if delta["tool_calls"].is_array() {
            reply.total = t.elapsed();
        }
        if let (Some(cut), Some(first)) = (cut, reply.first_text) {
            if t.elapsed() >= first + cut {
                reply.interrupted = true;
                break;
            }
        }
    }
    Ok(reply)
}

// ---------------------------------------------------------------------------
// A run
// ---------------------------------------------------------------------------

struct Options {
    model: String,
    callers: Vec<usize>,
    slots: Option<usize>,
    context: usize,
    max_tokens: u32,
    pace: f64,
    one_node: bool,
    interrupts: bool,
    gpu: bool,
    server: Option<String>,
    extra: Vec<(String, Value)>,
    json: Option<String>,
    show: bool,
    checkpoints: bool,
    saturate: bool,
    stats: bool,
    label: Option<String>,
    summary: Option<String>,
}

fn options() -> Res<Options> {
    let mut o = Options {
        model: String::new(),
        callers: vec![1, 8, 16, 24],
        slots: None,
        context: 4096,
        max_tokens: 96,
        pace: 1.0,
        one_node: false,
        interrupts: true,
        gpu: false,
        server: None,
        extra: Vec::new(),
        json: None,
        show: false,
        checkpoints: false,
        saturate: false,
        stats: false,
        label: None,
        summary: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--callers" => o.callers = value()?.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "--slots" => o.slots = Some(value()?.parse()?),
            "--context" => o.context = value()?.parse()?,
            "--max-tokens" => o.max_tokens = value()?.parse()?,
            "--pace" => o.pace = value()?.parse()?,
            "--one-node" => o.one_node = true,
            "--no-interrupts" => o.interrupts = false,
            "--checkpoints" => o.checkpoints = true,
            "--show" => o.show = true,
            "--saturate" => o.saturate = true,
            "--stats" => o.stats = true,
            "--label" => o.label = Some(value()?),
            "--summary" => o.summary = Some(value()?),
            "--gpu" => o.gpu = true,
            "--server" => o.server = Some(value()?),
            "--json" => o.json = Some(value()?),
            "--set" => {
                let kv = value()?;
                let (k, v) = kv.split_once('=').ok_or("--set wants KEY=JSON")?;
                o.extra.push((k.to_string(), serde_json::from_str(v)?));
            }
            _ if a.starts_with("--") => return Err(format!("unknown option {a}").into()),
            _ => o.model = a,
        }
    }
    if o.model.is_empty() && o.summary.is_none() {
        return Err("give the model's GGUF file".into());
    }
    Ok(o)
}

async fn new_node(o: &Options, slots: usize) -> Res<Arc<LlamaCppGenerationNode>> {
    let tools = tools();
    let names: Vec<&str> = tools.as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    let mut cfg = json!({
        "model_path": o.model,
        "backend": { "gpu_offload": if o.gpu { "all" } else { "none" }, "flash_attention": true },
        "context_size": o.context,
        "max_tokens": o.max_tokens,
        "temperature": 0.0,
        "repeat_penalty": 1.0,
        "system_prompt": SYSTEM,
        "tools": tools,
        "active_tools": names,
        "max_sessions": slots,
    });
    for (k, v) in &o.extra {
        match k.split_once('.') {
            Some((a, b)) => cfg[a][b] = v.clone(),
            None => cfg[k] = v.clone(),
        }
    }
    let node = LlamaCppGenerationNode::from_params(&cfg)?;
    node.initialize(&Ctx).await?;
    Ok(Arc::new(node))
}

async fn call(mut side: Side, id: usize, pace: f64, interrupts: bool) -> Res<Vec<Reply>> {
    let mut rng = Rng(0x5eed + id as u64);
    let real = |ms: u64| Duration::from_secs_f64(ms as f64 / 1000.0 * pace);
    // Calls arrive over the first 12 seconds.
    tokio::time::sleep(real(rng.next(12_000))).await;
    let n_turns = 5 + rng.next(5) as usize;
    let mut replies = Vec::new();
    for i in 0..n_turns {
        // The first and last words are always the greeting and the goodbye.
        let words = if i == n_turns - 1 { TURNS[8] } else { TURNS[i] };
        let words = if i == 0 { format!("{words} My name is Caller{id:02}.") } else { words.to_string() };
        let cut = (interrupts && rng.next(5) == 0).then(|| real(300 + rng.next(900)).max(Duration::from_millis(20)));
        let reply = side.turn(&words, cut).await?;
        // Listen to the reply (about 15 letters a second), then speak for 1.5 to 4 seconds.
        let listen = if reply.interrupted { 0 } else { reply.text.len() as u64 * 1000 / 15 };
        let speak = 1500 + rng.next(2500);
        tokio::time::sleep(real(listen + speak)).await;
        replies.push(reply);
    }
    Ok(replies)
}

/// The same amount of work for every side.
async fn saturate(mut side: Side) -> Res<Vec<Reply>> {
    let mut replies = Vec::new();
    for _ in 0..3 {
        replies.push(side.turn("Please count from one to two hundred in words, and do not stop.", None).await?);
    }
    Ok(replies)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> Res<()> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).init();
    let o = options()?;
    if o.checkpoints {
        return checkpoints(&o);
    }
    if let Some(path) = &o.summary {
        return summary(path);
    }
    let vocab = Vocab::load(&o.model)?;
    let label = o.label.clone().unwrap_or_else(|| if o.server.is_some() { "server" } else { "node" }.to_string());

    println!("{HEAD}");
    for &n in &o.callers {
        let t_load = Instant::now();
        let slots = o.slots.unwrap_or(n.max(4));
        let mut sides = Vec::new();
        let mut shared = None;
        for id in 0..n {
            sides.push(match &o.server {
                Some(addr) => Side::Server {
                    addr: addr.clone(),
                    history: vec![json!({ "role": "system", "content": SYSTEM })],
                    tools: tools()
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|t| json!({ "type": "function", "function": { "name": t["name"], "description": t["description"], "parameters": t["parameters"] } }))
                        .collect(),
                    max_tokens: o.max_tokens,
                },
                None => {
                    let node = match (&shared, o.one_node) {
                        (Some(node), true) => Arc::clone(node),
                        _ => new_node(&o, slots).await?,
                    };
                    shared = Some(node.clone());
                    // The same session name everywhere: nodes must keep them apart.
                    let session = if o.one_node { format!("call-{id}") } else { "call".to_string() };
                    Side::Node { node, session }
                }
            });
        }
        let load_s = t_load.elapsed().as_secs_f64();

        let t0 = Instant::now();
        let calls: Vec<_> = sides
            .into_iter()
            .enumerate()
            .map(|(id, side)| {
                let (pace, interrupts, full) = (o.pace, o.interrupts, o.saturate);
                tokio::spawn(async move {
                    if full { saturate(side).await } else { call(side, id, pace, interrupts).await }
                })
            })
            .collect();
        let mut calls_done = Vec::new();
        for (id, c) in calls.into_iter().enumerate() {
            let replies = c.await??;
            for r in replies.iter().filter(|_| o.show && id == 0) {
                eprintln!("  {}{:?}", if r.interrupted { "(cut) " } else { "" }, r.text);
            }
            calls_done.push(replies);
        }
        let wall = t0.elapsed().as_secs_f64();
        if let Some(node) = shared.take().filter(|_| o.stats) {
            node.process_streaming(json_msg(json!({ "kind": "get_stats" })), Some("stats".into()), |rd| {
                if let RuntimeData::Json(v) = rd {
                    eprintln!("{label} {n}: {v}");
                }
                Ok(())
            })
            .await?;
        }

        let ms = |d: Option<Duration>| d.map(|d| d.as_secs_f64() * 1000.0);
        let first = |f: fn(&Reply) -> Option<Duration>| -> Vec<f64> {
            calls_done.iter().filter_map(|c| ms(f(c.first()?))).collect()
        };
        let later = |f: fn(&Reply) -> Option<Duration>| -> Vec<f64> {
            calls_done.iter().flat_map(|c| &c[1..]).filter_map(|r| ms(f(r))).collect()
        };
        let replies: Vec<&Reply> = calls_done.iter().flatten().collect();
        // Generation speed of one reply, after its first text.
        let speeds: Vec<f64> = replies
            .iter()
            .filter(|r| !r.interrupted)
            .filter_map(|r| {
                let n = vocab.count(&r.text) as f64;
                let secs = (r.total - r.first_text?).as_secs_f64();
                (n > 8.0 && secs > 0.0).then(|| n / secs)
            })
            .collect();
        let run = json!({
            "side": label, "callers": n, "saturate": o.saturate, "pace": o.pace, "load_s": load_s, "wall_s": wall,
            "turns": replies.len(),
            "cut": replies.iter().filter(|r| r.interrupted).count(),
            "silent": replies.iter().filter(|r| r.first_text.is_none()).count(),
            "tokens": replies.iter().map(|r| vocab.count(&r.text)).sum::<usize>(),
            "text_first_ms": first(|r| r.first_text),
            "text_later_ms": later(|r| r.first_text),
            "sentence_first_ms": first(|r| r.first_sentence),
            "sentence_later_ms": later(|r| r.first_sentence),
            "reply_tok_s": speeds,
        });
        println!("{}", row(&[&run]));
        if let Some(path) = &o.json {
            use std::io::Write;
            writeln!(std::fs::OpenOptions::new().create(true).append(true).open(path)?, "{run}")?;
        }
    }
    Ok(())
}

/// Times are p50 / p95 in ms. "First turn" reads the instructions, too.
const HEAD: &str = "| side | callers | runs | turns (cut, silent) | first turn: text | first turn: sentence \
| later turns: text | later turns: sentence | tok/s per reply p50 / slowest 5% | reply tokens per run | seconds per run | tok/s all (min – max) |\n\
|---|---|---|---|---|---|---|---|---|---|---|---|";

/// One table row from runs of the same kind: times of all runs pooled.
fn row(runs: &[&Value]) -> String {
    let pooled = |key: &str| -> Vec<f64> {
        let mut v: Vec<f64> = runs.iter().filter_map(|r| r[key].as_array()).flatten().filter_map(Value::as_f64).collect();
        v.sort_by(f64::total_cmp);
        v
    };
    let ms = |key: &str| {
        let v = pooled(key);
        format!("{:.0} / {:.0}", percentile(&v, 0.5), percentile(&v, 0.95))
    };
    let num = |r: &Value, key: &str| r[key].as_f64().unwrap_or(f64::NAN);
    let sum = |key: &str| runs.iter().map(|r| num(r, key)).sum::<f64>();
    let mut rates: Vec<f64> = runs.iter().map(|r| num(r, "tokens") / num(r, "wall_s")).collect();
    rates.sort_by(f64::total_cmp);
    let speeds = pooled("reply_tok_s");
    let k = runs.len() as f64;
    format!(
        "| {}{} | {} | {} | {} ({}, {}) | {} | {} | {} | {} | {:.1} / {:.1} | {:.0} | {:.1} | {:.1} ({:.1} – {:.1}) |",
        runs[0]["side"].as_str().unwrap_or("?"),
        if runs[0]["saturate"] == true { ", equal work" } else { "" },
        runs[0]["callers"],
        runs.len(),
        sum("turns"), sum("cut"), sum("silent"),
        ms("text_first_ms"), ms("sentence_first_ms"), ms("text_later_ms"), ms("sentence_later_ms"),
        percentile(&speeds, 0.5), percentile(&speeds, 0.05),
        sum("tokens") / k, sum("wall_s") / k,
        percentile(&rates, 0.5), rates[0], rates[rates.len() - 1],
    )
}

/// Runs of the same side, number of callers and mode go into one row.
fn summary(path: &str) -> Res<()> {
    let runs: Vec<Value> = std::fs::read_to_string(path)?.lines().map(serde_json::from_str).collect::<Result<_, _>>()?;
    let mut groups: std::collections::BTreeMap<(bool, u64, String), Vec<&Value>> = Default::default();
    for r in &runs {
        let key = (r["saturate"] == true, r["callers"].as_u64().unwrap_or(0), r["side"].to_string());
        groups.entry(key).or_default().push(r);
    }
    println!("{HEAD}");
    for runs in groups.values() {
        println!("{}", row(runs));
    }
    Ok(())
}

/// Time saving / restoring one sequence's untrimmable state after a prompt of
/// 1,100 tokens, and decoding short pieces, straight on llama.cpp.
fn checkpoints(o: &Options) -> Res<()> {
    use llama_cpp_4::context::params::{LlamaContextParams, LlamaFlashAttnType};
    use llama_cpp_4::llama_backend::LlamaBackend;
    use llama_cpp_4::llama_batch::LlamaBatch;
    use llama_cpp_4::model::params::LlamaModelParams;
    use llama_cpp_4::model::LlamaModel;
    use llama_cpp_4::token::LlamaToken;

    const PARTIAL_ONLY: u32 = 1;
    let backend = LlamaBackend::init()?;
    let params = LlamaModelParams::default().with_n_gpu_layers(if o.gpu { 1000 } else { 0 });
    let model = LlamaModel::load_from_file(&backend, &o.model, &params)?;
    let mut params = LlamaContextParams::default()
        .with_n_ctx(std::num::NonZeroU32::new(4096))
        .with_n_batch(512)
        .with_n_seq_max(2)
        .with_kv_unified(true)
        .with_flash_attn_type(LlamaFlashAttnType::Enabled);
    if let Some(n) = o.extra.iter().find(|(k, _)| k == "backend.threads").and_then(|(_, v)| v.as_i64()) {
        params = params.with_n_threads(n as i32).with_n_threads_batch(n as i32);
    }
    let mut ctx = model.new_context(&backend, params)?;
    let mut batch = LlamaBatch::new(512, 1);
    let mut end = 0;
    let mut decode = |ctx: &mut llama_cpp_4::context::LlamaContext, n: usize| -> Res<f64> {
        let t = Instant::now();
        for piece in (0..n).collect::<Vec<_>>().chunks(512) {
            batch.clear();
            for &i in piece {
                batch.add(LlamaToken(100 + (i as i32 * 37) % 5000), end, &[0], i == n - 1)?;
                end += 1;
            }
            ctx.decode(&mut batch)?;
        }
        ctx.synchronize();
        Ok(t.elapsed().as_secs_f64() * 1000.0)
    };
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    decode(&mut ctx, 64)?; // warm-up
    println!("| step | median ms |\n|---|---|");
    println!("| decode 1100 tokens | {:.1} |", decode(&mut ctx, 1100)?);
    for n in [1, 25, 100, 250] {
        let v = (0..5).map(|_| decode(&mut ctx, n)).collect::<Res<Vec<_>>>()?;
        println!("| decode {n} tokens | {:.2} |", median(v));
    }
    let (mut save, mut restore, mut share, mut bytes) = (Vec::new(), Vec::new(), Vec::new(), 0);
    for _ in 0..7 {
        decode(&mut ctx, 1)?;
        let t = Instant::now();
        let mut state = vec![0u8; ctx.state_seq_get_size_ext(0, PARTIAL_ONLY)];
        bytes = ctx.state_seq_get_data_ext(&mut state, 0, PARTIAL_ONLY);
        save.push(t.elapsed().as_secs_f64() * 1000.0);
        let t = Instant::now();
        ctx.state_seq_set_data_ext(&state, 0, PARTIAL_ONLY);
        ctx.synchronize();
        restore.push(t.elapsed().as_secs_f64() * 1000.0);
        let t = Instant::now();
        ctx.copy_kv_cache_seq(0, 1, None, None)?;
        share.push(t.elapsed().as_secs_f64() * 1000.0);
        ctx.clear_kv_cache_seq(Some(1), None, None)?;
    }
    println!("| save a rollback point ({:.2} MB) | {:.2} |", bytes as f64 / 1e6, median(save));
    println!("| restore it | {:.2} |", median(restore));
    println!("| share a sequence with another | {:.3} |", median(share));
    Ok(())
}

/// The model's vocabulary only, to count tokens the same way for both sides.
/// Raw calls, because the node owns the process-wide backend handle.
struct Vocab(*mut llama_cpp_sys_4::llama_model);

impl Vocab {
    fn load(path: &str) -> Res<Self> {
        let path = std::ffi::CString::new(path)?;
        // The node installs its own filter once it loads the model.
        unsafe extern "C" fn quiet(_: llama_cpp_sys_4::ggml_log_level, _: *const std::ffi::c_char, _: *mut std::ffi::c_void) {}
        // SAFETY: plain constructor calls with a NUL-terminated path; the
        // model is only used through `self` and freed once in `drop`.
        let model = unsafe {
            llama_cpp_sys_4::llama_log_set(Some(quiet), std::ptr::null_mut());
            llama_cpp_sys_4::llama_backend_init();
            let mut params = llama_cpp_sys_4::llama_model_default_params();
            params.vocab_only = true;
            llama_cpp_sys_4::llama_model_load_from_file(path.as_ptr(), params)
        };
        if model.is_null() {
            return Err("cannot read the model's vocabulary".into());
        }
        Ok(Self(model))
    }

    fn count(&self, text: &str) -> usize {
        // SAFETY: no output buffer is given, so only the count comes back,
        // as a negative number.
        let n = unsafe {
            let vocab = llama_cpp_sys_4::llama_model_get_vocab(self.0);
            llama_cpp_sys_4::llama_tokenize(vocab, text.as_ptr().cast(), text.len() as i32, std::ptr::null_mut(), 0, false, true)
        };
        n.unsigned_abs() as usize
    }
}

impl Drop for Vocab {
    fn drop(&mut self) {
        // SAFETY: loaded in `load`, freed only here.
        unsafe { llama_cpp_sys_4::llama_model_free(self.0) }
    }
}
