//! Which nodes share what.
//!
//! Nodes ask for a worker with [`attach`]. Within one process there is
//!
//! - one copy of the **weights** per model file and GPU offload, whatever
//!   else the nodes want ([`load_model`]);
//! - one **worker** (thread, context, `max_sessions` sequences) per set of
//!   settings that a context is built from ([`worker_key`]). Everything else
//!   (system prompt, tools, sampling, reply length, voice, barge-in rules)
//!   travels with each turn and stays the node's own.
//!
//! Both are held weakly here: the last node to go takes them down. Nodes that
//! ask while a worker is still loading wait for it and get the same result;
//! after a failure the next one tries again.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use llama_cpp_4::context::params::{LlamaContextParams, LlamaFlashAttnType};
use llama_cpp_4::context::tensor_capture::TensorCapture;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::mtmd::{MtmdContext, MtmdContextParams};
use remotemedia_plugin_sdk::types::Error;
use tokio::sync::watch;
use tracing::{error, info};

use super::config::{GpuOffload, LlamaCppGenerationConfig, ResponseMode};
use super::generation::{ChatTemplate, Shared};
use super::kv_session::SharedPrompts;
use super::worker::{Limits, Worker, WorkerRequest};

/// What loading came to: whether the model has a "tts" template, or the error.
type Loaded = Option<Result<bool, String>>;

/// A worker, running or still loading. It stops when the last handle is
/// dropped.
pub(crate) struct WorkerHandle {
    requests: mpsc::Sender<WorkerRequest>,
    loaded: watch::Receiver<Loaded>,
    /// The thread has ended (it failed to load, or panicked).
    over: Arc<AtomicBool>,
}

impl WorkerHandle {
    pub(crate) fn send(&self, req: WorkerRequest) -> Result<(), Error> {
        self.requests
            .send(req)
            .map_err(|_| Error::Execution("LlamaCpp worker thread is gone".into()))
    }
}

struct Entry {
    worker: Weak<WorkerHandle>,
    thread: JoinHandle<()>,
}

static WORKERS: OnceLock<Mutex<HashMap<String, Entry>>> = OnceLock::new();

fn workers() -> MutexGuard<'static, HashMap<String, Entry>> {
    WORKERS.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// The model file as it is now, and how much of it goes to the GPU.
fn model_key(config: &LlamaCppGenerationConfig) -> String {
    let path = std::fs::canonicalize(&config.model_path).unwrap_or_else(|_| config.model_path.clone().into());
    let version = std::fs::metadata(&path).ok().map(|m| (m.len(), m.modified().ok()));
    format!("{path:?} {version:?} {}", n_gpu_layers(config))
}

/// Everything a worker's context is built from. Nodes that differ in any of
/// it get different workers.
fn worker_key(config: &LlamaCppGenerationConfig, node: u64) -> String {
    format!(
        "{} {:?}",
        model_key(config),
        (
            (config.context_size, config.batch_size, config.max_sessions),
            (config.unified(), config.prompt_step_tokens, config.prompt_sequences()),
            (config.backend.flash_attention, config.backend.threads, config.backend.threads_batch),
            &config.mmproj_path,
            (config.response_mode.speaks(), config.response_mode == ResponseMode::LiveAsr),
            config.activation_tap.map(|t| t.layer),
            (!config.share_worker).then_some(node),
        )
    )
}

/// Get a worker that serves `config`, ready for requests: a running one if
/// its settings fit, else a new one.
pub(crate) async fn attach(config: &Arc<LlamaCppGenerationConfig>, node: u64) -> Result<Arc<WorkerHandle>, Error> {
    let worker = {
        let mut workers = workers();
        workers.retain(|_, e| e.worker.strong_count() > 0 || !e.thread.is_finished());
        let key = worker_key(config, node);
        let running = workers
            .get(&key)
            .and_then(|e| e.worker.upgrade())
            .filter(|w| !w.over.load(Ordering::Acquire));
        match running {
            Some(worker) => {
                info!(node, model = %config.model_path, "llama.cpp: sharing a running worker");
                worker
            }
            None => {
                // One that is shutting down frees its memory first.
                let before = workers.remove(&key).map(|e| e.thread);
                let (worker, thread) = start(config.clone(), before)?;
                workers.insert(key, Entry { worker: Arc::downgrade(&worker), thread });
                worker
            }
        }
    };
    let mut loaded = worker.loaded.clone();
    let loaded = loaded.wait_for(Option::is_some).await.map(|l| l.clone());
    let has_tts = match loaded {
        Ok(Some(r)) => r.map_err(Error::Execution)?,
        _ => return Err(Error::Execution("llama.cpp worker exited before reporting init result".into())),
    };
    if config.response_mode == ResponseMode::Tts && !has_tts {
        return Err(Error::Execution(
            "response_mode \"tts\" needs a model with a \"tts\" chat template (e.g. LFM3-Audio)".into(),
        ));
    }
    Ok(worker)
}

fn start(
    config: Arc<LlamaCppGenerationConfig>,
    before: Option<JoinHandle<()>>,
) -> Result<(Arc<WorkerHandle>, JoinHandle<()>), Error> {
    /// Set even if the thread panics.
    struct Over(Arc<AtomicBool>);
    impl Drop for Over {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let (requests, inbox) = mpsc::channel();
    let (report, loaded) = watch::channel(None);
    let over = Arc::new(AtomicBool::new(false));
    let guard = Over(over.clone());
    let thread = std::thread::Builder::new()
        .name("llama-cpp-gen".to_string())
        .spawn(move || {
            let guard = guard;
            if let Some(before) = before {
                let _ = before.join();
            }
            if let Err(e) = serve(&config, &inbox, &report) {
                error!("{}", e);
                // Out of use before anyone hears of the failure, so that
                // their next try starts afresh.
                drop(guard);
                let message = match e {
                    Error::Execution(m) => m,
                    e => e.to_string(),
                };
                report.send_replace(Some(Err(message)));
            }
        })
        .map_err(|e| Error::Execution(format!("Failed to spawn llama.cpp worker thread: {}", e)))?;
    Ok((Arc::new(WorkerHandle { requests, loaded, over }), thread))
}

/// When the process ends, let workers whose nodes are gone finish freeing
/// their memory: llama.cpp's own clean-up runs right after and would take away
/// what they are using. (Windows stops all threads before that point.)
#[cfg(not(windows))]
fn wait_for_workers_at_exit() {
    extern "C" {
        fn atexit(f: extern "C" fn()) -> std::ffi::c_int;
    }
    extern "C" fn wait() {
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(5) {
            // Someone still holding the registry is shutting down with us.
            let busy = WORKERS.get().and_then(|w| w.try_lock().ok()).map_or(true, |w| {
                w.values().any(|e| e.worker.strong_count() == 0 && !e.thread.is_finished())
            });
            if !busy {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    // SAFETY: `wait` doesn't unwind and only uses statics without destructors.
    unsafe { atexit(wait) };
}

/// Load everything, `report` success, and serve `inbox` until every handle is
/// gone.
fn serve(
    config: &LlamaCppGenerationConfig,
    inbox: &mpsc::Receiver<WorkerRequest>,
    report: &watch::Sender<Loaded>,
) -> Result<(), Error> {
    let started = Instant::now();
    let backend = super::backend::get_or_init()?;
    install_llama_log_filter();

    let model = load_model(config)?;
    info!(load_ms = started.elapsed().as_millis() as u64, "llama.cpp worker: model loaded");

    // One KV sequence per cached session, `context_size` positions each.
    let n_seq = config.max_sessions;
    let n_prompts = config.prompt_sequences();
    let mut params = LlamaContextParams::default()
        .with_n_ctx(std::num::NonZeroU32::new(config.context_size.saturating_mul(n_seq)))
        .with_n_batch(config.batch_size)
        .with_n_seq_max(n_seq + n_prompts)
        .with_kv_unified(config.unified());
    if config.backend.flash_attention {
        params = params.with_flash_attn_type(LlamaFlashAttnType::Enabled);
    }
    if let Some(threads) = config.backend.threads {
        params = params.with_n_threads(threads as i32);
    }
    if let Some(threads) = config.backend.threads_batch.or(config.backend.threads) {
        params = params.with_n_threads_batch(threads as i32);
    }
    // The speech pipeline turns the last hidden state into each audio frame.
    if config.response_mode.speaks() {
        params = params.with_embeddings(true);
    }
    let mut tap = config.activation_tap.as_ref().map(|t| TensorCapture::for_layers(&[t.layer as usize]));
    if let Some(cap) = tap.as_mut() {
        // SAFETY: `tap` is a local that is never moved and outlives the
        // context, which is dropped with the `Worker` below. The capture is
        // only read between `decode` calls on this same thread.
        params = unsafe { params.with_tensor_capture(cap) };
    }

    let template = ChatTemplate::from_model(&model);
    // Audio encoder (+ speech decoder for LFM3-Audio). Declared before the
    // worker, whose speech runs and audio streams borrow it.
    let mtmd = match config.mmproj_path.as_deref().filter(|p| !p.is_empty()) {
        Some(path) => Some(load_mtmd(path, &model, config)?),
        None => None,
    };
    if config.response_mode == ResponseMode::LiveAsr && !template.has_asr {
        return Err(Error::Execution(
            "response_mode \"live_asr\" needs a model with an \"asr\" chat template (e.g. LFM3-Audio)".into(),
        ));
    }

    let ctx = model
        .new_context(backend, params)
        .map_err(|e| Error::Execution(format!("Context creation failed: {}", e)))?;
    let trims = !(model.is_recurrent() || model.is_hybrid() || model.n_swa() > 0);
    info!(
        total_ms = started.elapsed().as_millis() as u64,
        sessions = n_seq,
        n_ctx_per_session = config.context_size,
        n_batch = config.batch_size,
        unified = config.unified(),
        trims,
        jinja_template = template.has_template,
        tts_template = template.has_tts,
        "llama.cpp worker: ready for inference"
    );
    // Exit handlers run last in, first out: after llama.cpp has set up its own.
    #[cfg(not(windows))]
    wait_for_workers_at_exit();
    report.send_replace(Some(Ok(template.has_tts)));

    let shared = Shared { template: &template, model: &model, mtmd: mtmd.as_ref(), trims };
    let prompts = SharedPrompts::new(n_seq as i32..(n_seq + n_prompts) as i32);
    let limits = Limits {
        batch: config.batch_size as usize,
        context: config.context_size as i32,
        prompt_step: config.prompt_step_tokens as usize,
    };
    Worker::new(ctx, tap.as_mut(), shared, n_seq as usize, prompts, limits).run(inbox);
    info!("llama.cpp worker: no nodes left, shutting down");
    Ok(())
}

fn n_gpu_layers(config: &LlamaCppGenerationConfig) -> u32 {
    match config.backend.gpu_offload {
        GpuOffload::None => 0,
        GpuOffload::All => 1000,
        GpuOffload::Layers(n) => u32::from(n),
    }
}

/// Whether every worker has shut down.
#[cfg(test)]
pub(crate) fn idle() -> bool {
    workers().values().all(|e| e.thread.is_finished())
}

/// Models loaded since the process started.
#[cfg(test)]
pub(crate) static LOADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The model's weights, loaded only if no worker has them yet.
fn load_model(config: &LlamaCppGenerationConfig) -> Result<Arc<LlamaModel>, Error> {
    type Models = Mutex<HashMap<String, Arc<Mutex<Weak<LlamaModel>>>>>;
    static MODELS: OnceLock<Models> = OnceLock::new();

    let cell = {
        let mut models = MODELS.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner());
        // Drop the entries nobody uses or is about to use.
        models.retain(|_, m| Arc::strong_count(m) > 1 || m.lock().map_or(false, |m| m.strong_count() > 0));
        models.entry(model_key(config)).or_default().clone()
    };
    // Held while loading: whoever else wants this model waits for it.
    let mut cell = cell.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(model) = cell.upgrade() {
        info!(
            model = %config.model_path,
            "llama.cpp worker: the weights are loaded already; adding a context with other settings"
        );
        return Ok(model);
    }
    // The binding panics on this one.
    if !std::path::Path::new(&config.model_path).is_file() {
        return Err(Error::Execution(format!("Model load failed: no such file: {}", config.model_path)));
    }
    let n_gpu_layers = n_gpu_layers(config);
    info!(
        model = %config.model_path,
        n_gpu_layers,
        "llama.cpp worker: loading model (this may take 30-60 s for large GGUF files)"
    );
    #[cfg(test)]
    LOADS.fetch_add(1, Ordering::Relaxed);
    let params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
    let model = LlamaModel::load_from_file(super::backend::get_or_init()?, &config.model_path, &params)
        .map_err(|e| Error::Execution(format!("Model load failed: {}", e)))?;
    let model = Arc::new(model);
    *cell = Arc::downgrade(&model);
    Ok(model)
}

/// Load the mmproj and check it can serve `config.response_mode`.
fn load_mtmd(path: &str, model: &LlamaModel, config: &LlamaCppGenerationConfig) -> Result<MtmdContext, Error> {
    let t = Instant::now();
    let use_gpu = config.backend.gpu_offload != GpuOffload::None;
    let mut params = MtmdContextParams::default().use_gpu(use_gpu).print_timings(false);
    if let Some(threads) = config.backend.threads {
        params = params.n_threads(threads as i32);
    }
    let mtmd = MtmdContext::init_from_file(path, model, params)
        .map_err(|e| Error::Execution(format!("mmproj load failed ({path}): {e}")))?;
    let gen = mtmd.gen_audio_info();
    info!(
        mmproj = %path,
        load_ms = t.elapsed().as_millis() as u64,
        audio_in = mtmd.supports_audio(),
        audio_in_rate = mtmd.audio_sample_rate(),
        speech_out = gen.is_some(),
        speech_out_rate = gen.as_ref().map_or(0, |g| g.sample_rate),
        "llama.cpp worker: mmproj loaded"
    );
    if config.response_mode.speaks() && gen.is_none() {
        return Err(Error::Execution(format!(
            "response_mode {:?} needs an mmproj with an audio-generation pipeline; {path} has none",
            config.response_mode
        )));
    }
    if config.response_mode == ResponseMode::LiveAsr && !mtmd.supports_audio_stream() {
        return Err(Error::Execution(format!(
            "response_mode LiveAsr needs an mmproj with streaming audio input; {path} has none"
        )));
    }
    Ok(mtmd)
}

fn install_llama_log_filter() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        unsafe extern "C" fn filter(
            level: llama_cpp_sys_4::ggml_log_level,
            text: *const std::os::raw::c_char,
            _user_data: *mut std::os::raw::c_void,
        ) {
            if level >= llama_cpp_sys_4::GGML_LOG_LEVEL_WARN && !text.is_null() {
                let s = std::ffi::CStr::from_ptr(text).to_string_lossy();
                eprint!("{}", s);
            }
        }
        // SAFETY: `filter` is a `'static` `extern "C"` fn that only reads the
        // NUL-terminated string it is handed; no user data is passed.
        unsafe {
            llama_cpp_sys_4::llama_log_set(Some(filter), std::ptr::null_mut());
            // mtmd and its helper log separately; at their default level they
            // print every prompt they tokenize (user content included).
            llama_cpp_sys_4::mtmd_log_set(Some(filter), std::ptr::null_mut());
            llama_cpp_sys_4::mtmd_helper_log_set(Some(filter), std::ptr::null_mut());
        }
    });
}
