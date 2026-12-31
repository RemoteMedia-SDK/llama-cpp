//! Starting workers: load the model, create the context, run the loop.

use std::sync::mpsc;
use std::time::Instant;

use llama_cpp_4::context::params::{LlamaContextParams, LlamaFlashAttnType};
use llama_cpp_4::context::tensor_capture::TensorCapture;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::mtmd::{MtmdContext, MtmdContextParams};
use remotemedia_plugin_sdk::types::Error;
use std::sync::Arc;
use tokio::sync::oneshot;
use tracing::{error, info};

use super::config::{GpuOffload, LlamaCppGenerationConfig, ResponseMode};
use super::generation::{ChatTemplate, Shared};
use super::worker::{Limits, Worker, WorkerRequest};

/// A running worker. It stops when the last handle is dropped.
pub(crate) struct WorkerHandle {
    requests: mpsc::Sender<WorkerRequest>,
}

impl WorkerHandle {
    pub(crate) fn send(&self, req: WorkerRequest) -> Result<(), Error> {
        self.requests
            .send(req)
            .map_err(|_| Error::Execution("LlamaCpp worker thread is gone".into()))
    }
}

/// Get a worker that serves `config`, ready for requests.
pub(crate) async fn attach(config: &Arc<LlamaCppGenerationConfig>) -> Result<Arc<WorkerHandle>, Error> {
    let (requests, inbox) = mpsc::channel();
    let (ready, is_ready) = oneshot::channel();
    let config = config.clone();
    std::thread::Builder::new()
        .name("llama-cpp-gen".to_string())
        .spawn(move || {
            let mut ready = Some(ready);
            let r = serve(&config, &inbox, || ready.take().is_some_and(|r| r.send(Ok(())).is_ok()));
            if let Err(e) = r {
                error!("{}", e);
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Err(e));
                }
            }
        })
        .map_err(|e| Error::Execution(format!("Failed to spawn llama.cpp worker thread: {}", e)))?;
    is_ready
        .await
        .map_err(|_| Error::Execution("llama.cpp worker exited before reporting init result".into()))??;
    Ok(Arc::new(WorkerHandle { requests }))
}

/// Load everything, report through `ready` (which returns whether anyone is
/// still interested), and serve `inbox` until every handle is gone.
fn serve(
    config: &LlamaCppGenerationConfig,
    inbox: &mpsc::Receiver<WorkerRequest>,
    ready: impl FnOnce() -> bool,
) -> Result<(), Error> {
    let started = Instant::now();
    let backend = super::backend::get_or_init()?;
    install_llama_log_filter();

    let model = load_model(config)?;
    info!(load_ms = started.elapsed().as_millis() as u64, "llama.cpp worker: model loaded");

    // One KV sequence per cached session, `context_size` positions each.
    let n_seq = config.max_sessions;
    let mut params = LlamaContextParams::default()
        .with_n_ctx(std::num::NonZeroU32::new(config.context_size.saturating_mul(n_seq)))
        .with_n_batch(config.batch_size)
        .with_n_seq_max(n_seq)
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
    for (mode, name, has) in [
        (ResponseMode::Tts, "tts", template.has_tts),
        (ResponseMode::LiveAsr, "asr", template.has_asr),
    ] {
        if config.response_mode == mode && !has {
            return Err(Error::Execution(format!(
                "response_mode {mode:?} needs a model with a \"{name}\" chat template (e.g. LFM3-Audio)"
            )));
        }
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
    if !ready() {
        return Ok(());
    }

    let shared = Shared { template: &template, model: &model, mtmd: mtmd.as_ref(), trims };
    let limits = Limits {
        batch: config.batch_size as usize,
        context: config.context_size as i32,
        prompt_step: config.prompt_step_tokens as usize,
    };
    Worker::new(ctx, tap.as_mut(), shared, n_seq as usize, limits).run(inbox);
    info!("llama.cpp worker: no nodes left, shutting down");
    Ok(())
}

fn load_model(config: &LlamaCppGenerationConfig) -> Result<LlamaModel, Error> {
    let n_gpu_layers = match config.backend.gpu_offload {
        GpuOffload::None => 0,
        GpuOffload::All => 1000,
        GpuOffload::Layers(n) => u32::from(n),
    };
    info!(
        model = %config.model_path,
        n_gpu_layers,
        "llama.cpp worker: loading model (this may take 30-60 s for large GGUF files)"
    );
    let params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
    LlamaModel::load_from_file(super::backend::get_or_init()?, &config.model_path, &params)
        .map_err(|e| Error::Execution(format!("Model load failed: {}", e)))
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
