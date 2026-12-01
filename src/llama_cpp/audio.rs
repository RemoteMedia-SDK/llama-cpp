//! Audio helpers for the multimodal (mmproj) path: input conditioning for
//! the audio encoder and decoding of generated PCM.

use remotemedia_plugin_sdk::types::Error;
use rubato::{FftFixedIn, Resampler};

/// Marker that `mtmd_tokenize` replaces with an audio chunk. User text is
/// scrubbed of it so a literal marker can't desync the bitmap count.
pub(crate) fn media_marker() -> &'static str {
    llama_cpp_4::mtmd::MtmdContext::default_marker()
}

/// Remove any literal media marker from user-supplied text.
pub(crate) fn scrub_marker(text: &str) -> String {
    text.replace(media_marker(), "")
}

/// Downmix interleaved `channels`-channel audio to mono and resample it to
/// `target_rate`, the rate the mmproj audio encoder expects.
pub(crate) fn to_mono_at(
    samples: &[f32],
    sample_rate: u32,
    channels: u32,
    target_rate: u32,
) -> Result<Vec<f32>, Error> {
    if sample_rate == 0 || target_rate == 0 {
        return Err(Error::Execution("audio input has a zero sample rate".into()));
    }
    let channels = channels.max(1) as usize;
    let mono: Vec<f32> = if channels == 1 {
        samples.to_vec()
    } else {
        samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    if sample_rate == target_rate || mono.is_empty() {
        return Ok(mono);
    }
    resample(&mono, sample_rate as usize, target_rate as usize)
        .map_err(|e| Error::Execution(format!("audio resample {sample_rate} -> {target_rate} Hz: {e}")))
}

fn resample(input: &[f32], rate_in: usize, rate_out: usize) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    const CHUNK: usize = 1024;
    let mut rs = FftFixedIn::<f32>::new(rate_in, rate_out, CHUNK, 2, 1)?;
    let expected = (input.len() as u64 * rate_out as u64 / rate_in as u64) as usize;
    let delay = rs.output_delay();
    let mut out: Vec<f32> = Vec::with_capacity(expected + delay + CHUNK);

    let mut pos = 0;
    while input.len() - pos >= rs.input_frames_next() {
        let n = rs.input_frames_next();
        let block = rs.process(&[&input[pos..pos + n]], None)?;
        out.extend_from_slice(&block[0]);
        pos += n;
    }
    if pos < input.len() {
        let block = rs.process_partial(Some(&[&input[pos..]]), None)?;
        out.extend_from_slice(&block[0]);
    }
    // Drain the filter until the delayed tail is out.
    while out.len() < expected + delay {
        let block = rs.process_partial::<&[f32]>(None, None)?;
        if block[0].is_empty() {
            break;
        }
        out.extend_from_slice(&block[0]);
    }

    let start = delay.min(out.len());
    let end = (start + expected).min(out.len());
    Ok(out[start..end].to_vec())
}

/// Downmix + resample for a live stream arriving in small frames. Unlike
/// [`to_mono_at`], the filter state carries across frames, so frame
/// boundaries leave no edge artifacts.
pub(crate) struct StreamResampler {
    rate_in: u32,
    channels: usize,
    rate_out: u32,
    rs: Option<FftFixedIn<f32>>,
    /// Mono input not yet consumed by the resampler.
    pending: Vec<f32>,
    /// Leading output samples still to drop (the filter delay).
    skip: usize,
    n_in: u64,
    n_out: u64,
}

impl StreamResampler {
    const CHUNK: usize = 480;

    pub(crate) fn new(rate_in: u32, channels: u32, rate_out: u32) -> Result<Self, Error> {
        if rate_in == 0 || rate_out == 0 {
            return Err(Error::Execution("audio stream has a zero sample rate".into()));
        }
        let rs = if rate_in == rate_out {
            None
        } else {
            Some(
                FftFixedIn::<f32>::new(rate_in as usize, rate_out as usize, Self::CHUNK, 2, 1)
                    .map_err(|e| Error::Execution(format!("audio resampler {rate_in} -> {rate_out} Hz: {e}")))?,
            )
        };
        let skip = rs.as_ref().map_or(0, |r| r.output_delay());
        Ok(Self {
            rate_in,
            channels: channels.max(1) as usize,
            rate_out,
            rs,
            pending: Vec::new(),
            skip,
            n_in: 0,
            n_out: 0,
        })
    }

    /// Whether a frame with this format can continue the stream.
    pub(crate) fn matches(&self, rate_in: u32, channels: u32) -> bool {
        self.rate_in == rate_in && self.channels == channels.max(1) as usize
    }

    /// Feed one interleaved frame; returns the mono output ready so far.
    pub(crate) fn push(&mut self, interleaved: &[f32]) -> Result<Vec<f32>, Error> {
        let ch = self.channels;
        let mono = interleaved
            .chunks_exact(ch)
            .map(|f| if ch == 1 { f[0] } else { f.iter().sum::<f32>() / ch as f32 });
        let Some(rs) = self.rs.as_mut() else {
            return Ok(mono.collect());
        };
        self.pending.extend(mono);
        self.n_in += (interleaved.len() / ch) as u64;
        let mut out = Vec::new();
        let mut pos = 0;
        while self.pending.len() - pos >= rs.input_frames_next() {
            let n = rs.input_frames_next();
            let block = rs
                .process(&[&self.pending[pos..pos + n]], None)
                .map_err(|e| Error::Execution(format!("audio resample: {e}")))?;
            out.extend_from_slice(&block[0]);
            pos += n;
        }
        self.pending.drain(..pos);
        Ok(self.trim(out))
    }

    /// End of stream: flush what the filter still holds.
    pub(crate) fn finish(&mut self) -> Result<Vec<f32>, Error> {
        let Some(rs) = self.rs.as_mut() else {
            return Ok(Vec::new());
        };
        let expected = self.n_in * self.rate_out as u64 / self.rate_in as u64;
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            let block = rs
                .process_partial(Some(&[&self.pending[..]]), None)
                .map_err(|e| Error::Execution(format!("audio resample: {e}")))?;
            out.extend_from_slice(&block[0]);
            self.pending.clear();
        }
        let mut out = self.trim(out);
        while self.n_out < expected {
            let rs = self.rs.as_mut().expect("checked above");
            let block = rs
                .process_partial::<&[f32]>(None, None)
                .map_err(|e| Error::Execution(format!("audio resample: {e}")))?;
            if block[0].is_empty() {
                break;
            }
            out.extend(self.trim(block[0].clone()));
        }
        let over = (self.n_out.saturating_sub(expected)) as usize;
        out.truncate(out.len().saturating_sub(over));
        self.n_out -= over as u64;
        Ok(out)
    }

    fn trim(&mut self, mut out: Vec<f32>) -> Vec<f32> {
        let drop = self.skip.min(out.len());
        self.skip -= drop;
        out.drain(..drop);
        self.n_out += out.len() as u64;
        out
    }
}

/// Reinterpret raw little-endian `f32` PCM bytes from the speech decoder.
pub(crate) fn pcm_f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_and_passthrough() {
        let stereo = [1.0, 0.0, 0.5, 0.5];
        assert_eq!(to_mono_at(&stereo, 16_000, 2, 16_000).unwrap(), vec![0.5, 0.5]);
    }

    #[test]
    fn resample_preserves_duration_and_tone() {
        // 1 s of a 440 Hz tone at 48 kHz -> 16 kHz.
        let n = 48_000;
        let tone: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin())
            .collect();
        let out = to_mono_at(&tone, 48_000, 1, 16_000).unwrap();
        assert_eq!(out.len(), 16_000);
        assert_is_440hz_at_16k(&out);
    }

    fn assert_is_440hz_at_16k(out: &[f32]) {
        // Away from the edges, the output must be the ideal 16 kHz tone up
        // to a sub-sample delay (the FFT resampler's delay is not an integer
        // number of output samples, which is irrelevant for ASR).
        let w = 2.0 * std::f32::consts::PI * 440.0 / 16_000.0;
        let max_err = |shift: f32| {
            (1000..15_000)
                .map(|i| (out[i] - (w * (i as f32 - shift)).sin()).abs())
                .fold(0.0f32, f32::max)
        };
        let (best_shift, err) = (-100..=100)
            .map(|k| k as f32 / 100.0)
            .map(|s| (s, max_err(s)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(err < 0.01, "max error {err} at best shift {best_shift} samples");

        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let ratio = rms(&out[1000..15_000]) / std::f32::consts::FRAC_1_SQRT_2;
        assert!((0.99..1.01).contains(&ratio), "rms ratio {ratio}");
    }

    #[test]
    fn stream_resampler_matches_one_shot() {
        // 1 s of 48 kHz stereo fed in 20 ms frames: same length as one-shot,
        // and the clean tone throughout — no artifacts at frame boundaries.
        let n = 48_000;
        let tone: Vec<f32> = (0..n)
            .flat_map(|i| {
                let v = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin();
                [v, v]
            })
            .collect();
        let mut rs = StreamResampler::new(48_000, 2, 16_000).unwrap();
        let mut streamed = Vec::new();
        for frame in tone.chunks(960 * 2) {
            streamed.extend(rs.push(frame).unwrap());
        }
        streamed.extend(rs.finish().unwrap());
        assert_eq!(streamed.len(), 16_000);
        assert_is_440hz_at_16k(&streamed);
    }

    #[test]
    fn stream_resampler_passthrough() {
        let mut rs = StreamResampler::new(16_000, 1, 16_000).unwrap();
        assert_eq!(rs.push(&[0.1, 0.2]).unwrap(), vec![0.1, 0.2]);
        assert!(rs.finish().unwrap().is_empty());
    }

    #[test]
    fn pcm_bytes_roundtrip() {
        let v = [0.25f32, -1.0, 0.5];
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        assert_eq!(pcm_f32_from_bytes(&bytes), v);
    }

    #[test]
    fn scrubs_marker() {
        assert_eq!(scrub_marker(&format!("a{}b", media_marker())), "ab");
    }
}
