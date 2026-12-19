use crate::config::Config;
use crate::profile::{l2_normalize, VoiceProfile};
use anyhow::{anyhow, Result};
use sherpa_onnx::{
    OfflineFunASRNanoModelConfig, OfflineQwen3ASRModelConfig, OfflineRecognizer,
    OfflineRecognizerConfig, OfflineSenseVoiceModelConfig, OfflineSpeechDenoiser,
    OfflineSpeechDenoiserConfig, OfflineSpeechDenoiserVoxLockModelConfig, OfflineWhisperModelConfig,
    SileroVadModelConfig, SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig,
    VadModelConfig, VoiceActivityDetector,
};
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

pub const SR: i32 = 16000;

#[derive(Clone, Debug)]
pub struct SegmentReport {
    pub index: usize,
    pub start_s: f32,
    pub end_s: f32,
    pub duration: f32,
    pub whole_score: Option<f32>,
    pub median_score: Option<f32>,
    pub pass_ratio: f32,
    pub max_win: Option<f32>,
    pub ambig_ratio: Option<f32>,
    pub trimmed: bool,
    pub voxlock: bool,
    pub accepted: bool,
    pub reason: &'static str,
}

#[derive(Debug, Default)]
pub struct ProcessOutcome {
    pub text: String,
    pub segments: Vec<SegmentReport>,
    pub accepted: usize,
    pub rejected: usize,
    pub max_score: Option<f32>,
    pub enhance_ms: f64,
    pub vad_ms: f64,
    pub gate_ms: f64,
    pub asr_ms: f64,
}

pub struct VadSegment {
    pub start: usize,
    pub samples: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
struct WinStats {
    wins: Vec<(usize, f32)>,
    median: f32,
    pass_acc: f32,
    pass_strong: f32,
    max_score: f32,
    ambig_ratio: f32,
}

pub struct SpeechEngine {
    pub recognizer: OfflineRecognizer,
    pub speaker: SpeakerEmbeddingExtractor,
    models_dir: PathBuf,
    engine: String,
    denoiser: Option<(u64, OfflineSpeechDenoiser)>,
}

impl SpeechEngine {
    pub fn new(cfg: &Config) -> Result<SpeechEngine> {
        let models = cfg.models_dir();
        let speaker_model = models.join("campplus.onnx");
        let vad_model = models.join("silero_vad.onnx");
        for p in [&speaker_model, &vad_model] {
            if !p.exists() {
                return Err(anyhow!("缺少模型文件: {}", p.display()));
            }
        }

        let engine = cfg.engine.trim().to_lowercase();
        let mut rcfg = OfflineRecognizerConfig::default();
        match engine.as_str() {
            "" | "sensevoice" | "sense_voice" => {
                let sv_model = models.join("sense-voice/model.int8.onnx");
                let tokens = models.join("sense-voice/tokens.txt");
                for p in [&sv_model, &tokens] {
                    if !p.exists() {
                        return Err(anyhow!("缺少模型文件: {}", p.display()));
                    }
                }
                rcfg.model_config.sense_voice = OfflineSenseVoiceModelConfig {
                    model: Some(sv_model.to_string_lossy().to_string()),
                    language: Some(cfg.language.clone()),
                    use_itn: cfg.use_itn,
                };
                rcfg.model_config.tokens = Some(tokens.to_string_lossy().to_string());
                rcfg.model_config.num_threads = cfg.num_threads.max(1);
            }
            "whisper" => {
                let dir = models.join("whisper-large-v3-turbo");
                let encoder = dir.join("turbo-encoder.int8.onnx");
                let decoder = dir.join("turbo-decoder.int8.onnx");
                let tokens = dir.join("turbo-tokens.txt");
                for p in [&encoder, &decoder, &tokens] {
                    if !p.exists() {
                        return Err(anyhow!(
                            "缺少 Whisper 模型文件: {}（请下载 sherpa-onnx-whisper-turbo 到 {}）",
                            p.display(),
                            dir.display()
                        ));
                    }
                }
                let lang = cfg.whisper_language.trim();
                let lang = if lang.is_empty() || lang.eq_ignore_ascii_case("auto") {
                    String::new()
                } else {
                    lang.to_string()
                };
                rcfg.model_config.whisper = OfflineWhisperModelConfig {
                    encoder: Some(encoder.to_string_lossy().to_string()),
                    decoder: Some(decoder.to_string_lossy().to_string()),
                    language: Some(lang),
                    task: Some("transcribe".into()),
                    tail_paddings: 0,
                    enable_token_timestamps: false,
                    enable_segment_timestamps: false,
                };
                rcfg.model_config.tokens = Some(tokens.to_string_lossy().to_string());
                rcfg.model_config.num_threads = cfg.whisper_num_threads.max(1);
            }
            "funasr_nano" | "funasr-nano" | "funasr" => {
                let dir = models.join("funasr-nano");
                let encoder_adaptor = dir.join("encoder_adaptor.int8.onnx");
                let embedding = dir.join("embedding.int8.onnx");
                let llm = dir.join("llm.int8.onnx");
                let tokenizer = dir.join("Qwen3-0.6B");
                for p in [&encoder_adaptor, &embedding, &llm, &tokenizer] {
                    if !p.exists() {
                        return Err(anyhow!(
                            "缺少 Fun-ASR Nano 模型文件: {}（请运行 scripts/download_models.sh 或手动放置模型到 {}）",
                            p.display(),
                            dir.display()
                        ));
                    }
                }
                rcfg.model_config.funasr_nano = OfflineFunASRNanoModelConfig {
                    encoder_adaptor: Some(encoder_adaptor.to_string_lossy().to_string()),
                    embedding: Some(embedding.to_string_lossy().to_string()),
                    llm: Some(llm.to_string_lossy().to_string()),
                    tokenizer: Some(tokenizer.to_string_lossy().to_string()),
                    ..Default::default()
                };
                rcfg.decoding_method = Some("greedy_search".into());
                rcfg.model_config.tokens = Some(String::new());
                rcfg.model_config.num_threads = cfg.num_threads.max(4);
            }
            "qwen3_asr" | "qwen3-asr" | "qwen3" => {
                let dir = models.join("qwen3-asr-0.6b");
                let conv_frontend = dir.join("conv_frontend.onnx");
                let encoder = dir.join("encoder.int8.onnx");
                let decoder = dir.join("decoder.int8.onnx");
                let tokenizer = dir.join("tokenizer");
                for p in [&conv_frontend, &encoder, &decoder, &tokenizer] {
                    if !p.exists() {
                        return Err(anyhow!(
                            "缺少 Qwen3-ASR 模型文件: {}（请运行 scripts/download_models.sh 或手动放置模型到 {}）",
                            p.display(),
                            dir.display()
                        ));
                    }
                }
                rcfg.model_config.qwen3_asr = OfflineQwen3ASRModelConfig {
                    conv_frontend: Some(conv_frontend.to_string_lossy().to_string()),
                    encoder: Some(encoder.to_string_lossy().to_string()),
                    decoder: Some(decoder.to_string_lossy().to_string()),
                    tokenizer: Some(tokenizer.to_string_lossy().to_string()),
                    ..Default::default()
                };
                rcfg.model_config.tokens = Some(String::new());
                rcfg.model_config.num_threads = cfg.num_threads.max(4);
            }
            other => {
                return Err(anyhow!(
                    "未知 ASR 引擎 '{}'（可选: sensevoice, whisper, funasr_nano, qwen3_asr）",
                    other
                ));
            }
        }
        rcfg.model_config.provider = Some("cpu".into());
        let recognizer = OfflineRecognizer::create(&rcfg)
            .ok_or_else(|| anyhow!("加载 ASR 模型失败 (engine={})", engine))?;

        let scfg = SpeakerEmbeddingExtractorConfig {
            model: Some(speaker_model.to_string_lossy().to_string()),
            num_threads: 1,
            debug: false,
            provider: Some("cpu".into()),
        };
        let speaker = SpeakerEmbeddingExtractor::create(&scfg)
            .ok_or_else(|| anyhow!("加载声纹模型失败: {}", speaker_model.display()))?;

        Ok(SpeechEngine {
            recognizer,
            speaker,
            models_dir: models,
            engine: if engine.is_empty() { "sensevoice".into() } else { engine },
            denoiser: None,
        })
    }

    pub fn engine_name(&self) -> &str {
        &self.engine
    }

    pub fn speaker_dim(&self) -> usize {
        self.speaker.dim() as usize
    }

    fn vad(&self, buffer_secs: f32) -> Result<VoiceActivityDetector> {
        let mut silero = SileroVadModelConfig::default();
        silero.model = Some(
            self.models_dir
                .join("silero_vad.onnx")
                .to_string_lossy()
                .to_string(),
        );
        silero.threshold = 0.5;
        silero.min_silence_duration = 0.35;
        silero.min_speech_duration = 0.20;
        silero.max_speech_duration = 30.0;
        silero.window_size = 512;
        let vcfg = VadModelConfig {
            silero_vad: silero,
            ten_vad: Default::default(),
            sample_rate: SR,
            num_threads: 1,
            provider: Some("cpu".into()),
            debug: false,
        };
        VoiceActivityDetector::create(&vcfg, buffer_secs)
            .ok_or_else(|| anyhow!("创建 Silero VAD 失败"))
    }

    /// Split audio into speech segments with Silero VAD (keeps original sample offsets).
    pub fn vad_segments(&self, samples: &[f32]) -> Result<Vec<VadSegment>> {
        let dur = samples.len() as f32 / SR as f32;
        let vad = self.vad((dur + 5.0).max(30.0))?;
        let mut out = Vec::new();
        const WIN: usize = 512;
        let mut pos = 0;
        while pos < samples.len() {
            let end = (pos + WIN).min(samples.len());
            let chunk = &samples[pos..end];
            if chunk.len() == WIN {
                vad.accept_waveform(chunk);
            } else {
                let mut padded = vec![0.0f32; WIN];
                padded[..chunk.len()].copy_from_slice(chunk);
                vad.accept_waveform(&padded);
            }
            while let Some(seg) = vad.front() {
                let start = seg.start().max(0) as usize;
                out.push(VadSegment {
                    start,
                    samples: seg.samples().to_vec(),
                });
                vad.pop();
            }
            pos = end;
        }
        vad.flush();
        while let Some(seg) = vad.front() {
            let start = seg.start().max(0) as usize;
            out.push(VadSegment {
                start,
                samples: seg.samples().to_vec(),
            });
            vad.pop();
        }
        Ok(out)
    }

    pub fn embed(&self, samples: &[f32]) -> Option<Vec<f32>> {
        let stream = self.speaker.create_stream()?;
        stream.accept_waveform(SR, samples);
        stream.input_finished();
        if !self.speaker.is_ready(&stream) {
            return None;
        }
        let mut emb = self.speaker.compute(&stream)?;
        l2_normalize(&mut emb);
        Some(emb)
    }

    pub fn transcribe(&self, samples: &[f32]) -> String {
        let stream = self.recognizer.create_stream();
        stream.accept_waveform(SR, samples);
        self.recognizer.decode(&stream);
        stream
            .get_result()
            .map(|r| r.text.trim().to_string())
            .unwrap_or_default()
    }

    /// Transcribe an entire file without VAD or gating (debug/benchmark).
    /// Audio longer than 25s is split into chunks (Whisper's encoder window is 30s).
    pub fn transcribe_only(&self, samples: &[f32]) -> String {
        let max_len = (25.0 * SR as f32) as usize;
        if samples.len() <= max_len {
            return self.transcribe(samples);
        }
        let mut texts = Vec::new();
        for chunk in samples.chunks(max_len) {
            let t = self.transcribe(chunk);
            if !t.is_empty() {
                texts.push(t);
            }
        }
        join_texts(&texts)
    }

    fn ensure_denoiser(&mut self, voice_sample: &Path) -> Result<()> {
        let mtime = std::fs::metadata(voice_sample)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        if let Some((m, _)) = &self.denoiser {
            if *m == mtime {
                return Ok(());
            }
        }
        let enroll_model = self.models_dir.join("voxlock/enroll.onnx");
        let chunk_model = self.models_dir.join("voxlock/chunk_int8.onnx");
        if !enroll_model.exists() || !chunk_model.exists() {
            return Err(anyhow!("缺少 VoxLock 模型文件"));
        }
        let mut cfg = OfflineSpeechDenoiserConfig::default();
        cfg.model.num_threads = 4;
        cfg.model.provider = Some("cpu".into());
        cfg.model.voxlock = OfflineSpeechDenoiserVoxLockModelConfig {
            enroll_model: Some(enroll_model.to_string_lossy().to_string()),
            chunk_model: Some(chunk_model.to_string_lossy().to_string()),
            voice_sample: Some(voice_sample.to_string_lossy().to_string()),
        };
        let d = OfflineSpeechDenoiser::create(&cfg)
            .ok_or_else(|| anyhow!("加载 VoxLock 模型失败"))?;
        self.denoiser = Some((mtime, d));
        Ok(())
    }

    /// Preload the VoxLock denoiser (called at daemon startup so first fallback does not pay model load).
    pub fn prewarm_voxlock(&mut self, voice_sample: &Path) -> Result<()> {
        self.ensure_denoiser(voice_sample)
    }

    fn enhance_voxlock(&mut self, samples: &[f32], voice_sample: &Path) -> Result<Vec<f32>> {
        self.ensure_denoiser(voice_sample)?;
        let (_, den) = self.denoiser.as_ref().unwrap();
        let model_sr = den.sample_rate();
        let out = den.run(samples, SR);
        if out.samples.is_empty() {
            return Ok(samples.to_vec());
        }
        if model_sr == SR && out.sample_rate == SR {
            Ok(out.samples)
        } else {
            let rs = sherpa_onnx::LinearResampler::create(out.sample_rate, SR)
                .ok_or_else(|| anyhow!("重采样增强音频失败"))?;
            Ok(rs.resample(&out.samples, true))
        }
    }

    fn embed_padded(&self, samples: &[f32], min_secs: f32) -> Option<Vec<f32>> {
        let min_len = (min_secs * SR as f32) as usize;
        if samples.len() >= min_len {
            self.embed(samples)
        } else {
            let mut v = samples.to_vec();
            v.resize(min_len, 0.0);
            self.embed(&v)
        }
    }

    fn window_positions(len: usize) -> Vec<usize> {
        let win = (1.5 * SR as f32) as usize;
        let hop = (0.75 * SR as f32) as usize;
        let mut starts = Vec::new();
        if len < win {
            return starts;
        }
        let mut pos = 0usize;
        while pos + win <= len {
            starts.push(pos);
            pos += hop;
        }
        if let Some(&last) = starts.last() {
            if len - (last + win) > (0.35 * SR as f32) as usize {
                let s = len - win;
                if starts.last() != Some(&s) {
                    starts.push(s);
                }
            }
        }
        starts
    }

    fn analyze_windows(&self, seg: &[f32], prof: &VoiceProfile, threshold: f32) -> WinStats {
        let win = (1.5 * SR as f32) as usize;
        let mut wins: Vec<(usize, f32)> = Vec::new();
        for pos in Self::window_positions(seg.len()) {
            if let Some(emb) = self.embed(&seg[pos..pos + win]) {
                wins.push((pos, prof.score(&emb)));
            }
        }
        let n = wins.len();
        if n == 0 {
            return WinStats {
                wins,
                median: -1.0,
                pass_acc: 0.0,
                pass_strong: 0.0,
                max_score: -1.0,
                ambig_ratio: 0.0,
            };
        }
        let mut sorted: Vec<f32> = wins.iter().map(|(_, s)| *s).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = sorted[n / 2];
        let t_hi = threshold + 0.10;
        let t_low = threshold - 0.15;
        let pass_acc = wins.iter().filter(|(_, s)| *s >= threshold).count() as f32 / n as f32;
        let pass_strong = wins.iter().filter(|(_, s)| *s >= t_hi).count() as f32 / n as f32;
        let ambig_ratio = wins
            .iter()
            .filter(|(_, s)| *s >= t_low && *s < threshold)
            .count() as f32
            / n as f32;
        let max_score = wins.iter().map(|(_, s)| *s).fold(-1.0f32, f32::max);
        WinStats {
            wins,
            median,
            pass_acc,
            pass_strong,
            max_score,
            ambig_ratio,
        }
    }

    /// Extract only target-like windows (score >= threshold) with padding, merging overlaps.
    fn extract_target_windows(&self, seg: &[f32], wins: &[(usize, f32)], threshold: f32) -> Option<Vec<f32>> {
        let win = (1.5 * SR as f32) as usize;
        if seg.len() < win {
            return None;
        }
        let pad = (0.15 * SR as f32) as usize;
        let mut intervals: Vec<(usize, usize)> = wins
            .iter()
            .filter(|(_, s)| *s >= threshold)
            .map(|(p, _)| {
                (
                    p.saturating_sub(pad),
                    (*p + win + pad).min(seg.len()),
                )
            })
            .collect();
        if intervals.is_empty() {
            return None;
        }
        intervals.sort_unstable();
        let join_gap = (0.10 * SR as f32) as usize;
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (a, b) in intervals {
            if let Some(last) = merged.last_mut() {
                if a <= last.1 + join_gap {
                    if b > last.1 {
                        last.1 = b;
                    }
                    continue;
                }
            }
            merged.push((a, b));
        }
        let gap = vec![0.0f32; (0.15 * SR as f32) as usize];
        let mut out: Vec<f32> = Vec::new();
        for (a, b) in merged {
            if !out.is_empty() {
                out.extend_from_slice(&gap);
            }
            out.extend_from_slice(&seg[a..b]);
        }
        if out.len() < (0.25 * SR as f32) as usize {
            return None;
        }
        Some(out)
    }

    fn try_voxlock_segment(
        &mut self,
        seg: &[f32],
        prof: &VoiceProfile,
        threshold: f32,
        voice_sample: Option<&Path>,
        outcome: &mut ProcessOutcome,
    ) -> Option<(Vec<f32>, &'static str)> {
        let p = voice_sample?;
        if !p.exists() {
            return None;
        }
        let t = Instant::now();
        let enh = match self.enhance_voxlock(seg, p) {
            Ok(v) => v,
            Err(e) => {
                crate::vlog!("段内 VoxLock 提取失败: {}", e);
                return None;
            }
        };
        outcome.enhance_ms += t.elapsed().as_secs_f64() * 1000.0;
        if enh.is_empty() {
            return None;
        }
        let orig_dur = seg.len() as f32 / SR as f32;
        let dur = enh.len() as f32 / SR as f32;
        let ratio = if orig_dur > 0.0 { dur / orig_dur } else { 0.0 };
        if !(0.5..=1.6).contains(&ratio) {
            crate::vlog!(
                "VoxLock 段内提取长度异常: raw={:.2}s enh={:.2}s ratio={:.2}，放弃",
                orig_dur,
                dur,
                ratio
            );
            return None;
        }
        let whole = self.embed(&enh).map(|e| prof.score(&e)).unwrap_or(-1.0);
        if orig_dur >= 1.8 {
            let st = self.analyze_windows(&enh, prof, threshold);
            crate::vlog!(
                "VoxLock 段内提取结果: raw_dur={:.2}s enh_dur={:.2}s whole={:.3} median={:.3} pass={:.2} maxw={:.3} ambig={:.2}",
                seg.len() as f32 / SR as f32,
                dur,
                whole,
                st.median,
                st.pass_acc,
                st.max_score,
                st.ambig_ratio
            );
            if whole >= threshold && st.median >= threshold && st.pass_acc >= 0.60 {
                return Some((enh, "voxlock_ok"));
            }
            let strong_enough = st.max_score >= threshold + 0.05 && st.pass_acc >= 0.20;
            let borderline_whole = whole >= threshold && st.median >= threshold - 0.03 && st.pass_acc >= 0.20;
            if strong_enough || borderline_whole {
                if let Some(trim) = self.extract_target_windows(&enh, &st.wins, threshold) {
                    if trim.len() as f32 / SR as f32 >= 0.50 {
                        return Some((trim, "voxlock_trim"));
                    }
                }
            }
            None
        } else if whole >= threshold {
            Some((enh, "voxlock_ok"))
        } else {
            None
        }
    }

    /// Full pipeline: optional VoxLock enhancement -> VAD -> voiceprint gate -> ASR.
    #[allow(clippy::too_many_arguments)]
    pub fn process(
        &mut self,
        samples: &[f32],
        profile: Option<&VoiceProfile>,
        gate_enabled: bool,
        threshold_override: Option<f32>,
        enhance: &str,
        voice_sample: Option<&Path>,
        min_segment_secs: f32,
        gate_mode: &str,
    ) -> Result<ProcessOutcome> {
        let mut outcome = ProcessOutcome::default();
        let mut audio: Vec<f32> = samples.to_vec();
        let adaptive = !gate_mode.eq_ignore_ascii_case("legacy");
        let auto_voxlock = enhance.eq_ignore_ascii_case("auto");

        if enhance.eq_ignore_ascii_case("voxlock") {
            match voice_sample {
                Some(p) if p.exists() => {
                    let t = Instant::now();
                    match self.enhance_voxlock(&audio, p) {
                        Ok(enh) => {
                            outcome.enhance_ms += t.elapsed().as_secs_f64() * 1000.0;
                            audio = enh;
                        }
                        Err(e) => {
                            crate::vlog!("VoxLock 增强失败，回退原始音频: {}", e);
                        }
                    }
                }
                _ => {
                    crate::vlog!("enhance=voxlock 但缺少注册音频 enroll.wav，跳过增强");
                }
            }
        }

        let t_vad = Instant::now();
        let segments = self.vad_segments(&audio)?;
        outcome.vad_ms = t_vad.elapsed().as_secs_f64() * 1000.0;

        let threshold = threshold_override.unwrap_or_else(|| {
            profile.map(|p| p.threshold).unwrap_or(0.55)
        });

        let mut accepted_items: Vec<(usize, Option<Vec<f32>>)> = Vec::new();
        let mut overridden: Vec<bool> = vec![false; segments.len()];
        let mut reports: Vec<SegmentReport> = Vec::new();
        let mut gate_ms = 0.0f64;
        let audio_len = audio.len();
        let spans: Vec<(usize, usize)> = segments
            .iter()
            .map(|v| {
                let s = v.start.min(audio_len);
                (s, (s + v.samples.len()).min(audio_len))
            })
            .collect();

        for (i, vseg) in segments.iter().enumerate() {
            let seg = &vseg.samples;
            let dur = seg.len() as f32 / SR as f32;
            let seg_start = vseg.start.min(audio_len);
            let seg_end = (seg_start + seg.len()).min(audio_len);
            let mut rep = SegmentReport {
                index: i,
                start_s: seg_start as f32 / SR as f32,
                end_s: seg_end as f32 / SR as f32,
                duration: dur,
                whole_score: None,
                median_score: None,
                pass_ratio: 0.0,
                max_win: None,
                ambig_ratio: None,
                trimmed: false,
                voxlock: false,
                accepted: false,
                reason: "",
            };
            if dur < min_segment_secs {
                rep.reason = "too_short";
                outcome.rejected += 1;
                reports.push(rep);
                continue;
            }
            let mut pending_audio: Option<Vec<f32>> = None;
            if gate_enabled {
                let Some(prof) = profile else {
                    rep.reason = "no_profile";
                    outcome.rejected += 1;
                    reports.push(rep);
                    continue;
                };
                let tg = Instant::now();
                let enh_before = outcome.enhance_ms;
                let mut embed_res = self.embed(seg);
                if embed_res.is_none() && adaptive && dur < 1.0 {
                    // Only when CAM++ rejects the raw very short clip, try zero-padding to 1.0s.
                    // (Avoid max-of-two scoring, which would double false-accept odds.)
                    embed_res = self.embed_padded(seg, 1.0);
                }
                match embed_res {
                    Some(emb) => {
                        let whole = prof.score(&emb);
                        rep.whole_score = Some(whole);

                        if !adaptive {
                            // Legacy gate rules (kept for A/B benchmarking).
                            if dur >= 1.8 {
                                let st = self.analyze_windows(seg, prof, threshold);
                                if !st.wins.is_empty() {
                                    rep.median_score = Some(st.median);
                                    rep.pass_ratio = st.pass_acc;
                                    rep.max_win = Some(st.max_score);
                                    rep.ambig_ratio = Some(st.ambig_ratio);
                                    if whole >= threshold && st.median >= threshold && st.pass_acc >= 0.6 {
                                        rep.accepted = true;
                                        rep.reason = "ok_windowed";
                                    } else {
                                        rep.reason = "voice_mismatch";
                                    }
                                } else if whole >= threshold {
                                    rep.accepted = true;
                                    rep.reason = "ok";
                                    rep.pass_ratio = 1.0;
                                } else {
                                    rep.reason = "voice_mismatch";
                                }
                            } else if whole >= threshold {
                                rep.accepted = true;
                                rep.reason = "ok";
                                rep.pass_ratio = 1.0;
                            } else {
                                rep.reason = "voice_mismatch";
                            }
                        } else if dur >= 1.8 {
                            // Adaptive layered gate + target-window trimming + VoxLock fallback.
                            let st = self.analyze_windows(seg, prof, threshold);
                            if !st.wins.is_empty() {
                                rep.median_score = Some(st.median);
                                rep.pass_ratio = st.pass_acc;
                                rep.max_win = Some(st.max_score);
                                rep.ambig_ratio = Some(st.ambig_ratio);
                            }

                            if st.wins.is_empty() {
                                if whole >= threshold {
                                    rep.accepted = true;
                                    rep.reason = "ok";
                                    rep.pass_ratio = 1.0;
                                } else {
                                    rep.reason = "voice_mismatch";
                                }
                            } else if whole >= threshold
                                && st.median >= threshold
                                && st.pass_acc >= 0.60
                            {
                                rep.accepted = true;
                                rep.reason = "ok_windowed";
                            } else {
                                let t_hi = threshold + 0.10;
                                let near_miss = (whole >= threshold + 0.13
                                    && st.pass_acc >= 0.40)
                                    || (whole >= threshold + 0.05
                                        && st.median >= threshold - 0.03
                                        && st.pass_strong >= 0.40)
                                    || (st.max_score >= t_hi && st.pass_acc >= 0.20);
                                let ambiguous_overlap =
                                    st.ambig_ratio > 0.30 && st.pass_acc < 0.75;
                                // Require evidence in BOTH the whole-segment score and the best window
                                // before entering the expensive VoxLock fallback. This blocks
                                // colleague-only clips from reaching extraction while still catching
                                // mild mixed speech (synthetic 0.4x mixes had whole~0.40-0.60, maxw~0.47-0.64).
                                let entry_evidence = st.max_score >= threshold - 0.08
                                    && whole >= threshold - 0.20;
                                let can_vox = auto_voxlock
                                    && dur >= 1.0
                                    && dur <= 15.0
                                    && entry_evidence
                                    && voice_sample.map(|p| p.exists()).unwrap_or(false);

                                let mut handled = false;
                                // Non-ambiguous near-miss: fast target-window trim (no VoxLock).
                                // Ambiguous/overlapping segments are NEVER trimmed without extraction.
                                if near_miss && !ambiguous_overlap {
                                    if let Some(trim) =
                                        self.extract_target_windows(seg, &st.wins, threshold)
                                    {
                                        rep.accepted = true;
                                        rep.trimmed = true;
                                        rep.reason = "trim_target";
                                        pending_audio = Some(trim);
                                        handled = true;
                                    }
                                }
                                if !handled && can_vox {
                                    if let Some((vox_audio, reason)) = self.try_voxlock_segment(
                                        seg,
                                        prof,
                                        threshold,
                                        voice_sample,
                                        &mut outcome,
                                    ) {
                                        rep.accepted = true;
                                        rep.voxlock = true;
                                        rep.trimmed = reason == "voxlock_trim";
                                        rep.reason = reason;
                                        pending_audio = Some(vox_audio);
                                        handled = true;
                                    }
                                }
                                if !handled {
                                    rep.reason = if can_vox { "voxlock_failed" } else { "voice_mismatch" };
                                }
                            }
                        } else if whole >= threshold {
                            rep.accepted = true;
                            rep.reason = "ok";
                            rep.pass_ratio = 1.0;
                        } else {
                            // 1.0-1.8s short segments can still benefit from VoxLock fallback when
                            // they carry weak target evidence (e.g. short phrase mixed with a colleague).
                            let weak = whole >= threshold - 0.20;
                            let can_vox_short = adaptive
                                && auto_voxlock
                                && dur >= 1.0
                                && dur <= 15.0
                                && weak
                                && voice_sample.map(|p| p.exists()).unwrap_or(false);
                            if can_vox_short {
                                if let Some((vox_audio, reason)) = self.try_voxlock_segment(
                                    seg,
                                    prof,
                                    threshold,
                                    voice_sample,
                                    &mut outcome,
                                ) {
                                    rep.accepted = true;
                                    rep.voxlock = true;
                                    rep.trimmed = reason == "voxlock_trim";
                                    rep.reason = reason;
                                    pending_audio = Some(vox_audio);
                                } else {
                                    rep.reason = "voxlock_failed";
                                }
                            } else {
                                rep.reason = "voice_mismatch";
                            }
                        }
                    }
                    None => {
                        rep.reason = "embed_failed";
                    }
                }
                let vox_ms = (outcome.enhance_ms - enh_before).max(0.0);
                gate_ms += (tg.elapsed().as_secs_f64() * 1000.0 - vox_ms).max(0.0);
                let seg_best = rep
                    .whole_score
                    .unwrap_or(-1.0)
                    .max(rep.max_win.unwrap_or(-1.0));
                outcome.max_score = Some(match outcome.max_score {
                    Some(m) => m.max(seg_best),
                    None => seg_best,
                });
            } else {
                rep.accepted = true;
                rep.reason = "gate_disabled";
            }

            if rep.accepted {
                overridden[i] = pending_audio.is_some();
                accepted_items.push((i, pending_audio));
            } else {
                outcome.rejected += 1;
            }
            reports.push(rep);
        }

        // Short-segment context inheritance: a very short utterance (<1.0s) gets an unreliable
        // speaker embedding. If it is borderline and directly adjacent (gap <= 1.0s) to an
        // already-accepted user segment, keep it instead of chopping the sentence.
        for i in 0..reports.len() {
            if reports[i].accepted || reports[i].reason != "voice_mismatch" {
                continue;
            }
            if reports[i].duration >= 1.0 {
                continue;
            }
            let Some(score) = reports[i].whole_score else { continue };
            if score < threshold - 0.10 {
                continue;
            }
            // Only inherit from an originally-accepted, un-trimmed neighbor (no chaining, and
            // trimmed/VoxLock neighbors whose audio may not reach the boundary are excluded).
            let prev_ok = i > 0
                && reports[i - 1].accepted
                && reports[i - 1].reason != "context_inherit"
                && !overridden[i - 1]
                && spans[i].0.saturating_sub(spans[i - 1].1) as f32 / SR as f32 <= 1.0;
            let next_ok = i + 1 < reports.len()
                && reports[i + 1].accepted
                && reports[i + 1].reason != "context_inherit"
                && !overridden[i + 1]
                && spans[i + 1].0.saturating_sub(spans[i].1) as f32 / SR as f32 <= 1.0;
            if prev_ok || next_ok {
                reports[i].accepted = true;
                reports[i].reason = "context_inherit";
                accepted_items.push((i, None));
                outcome.rejected = outcome.rejected.saturating_sub(1);
            }
        }
        accepted_items.sort_by_key(|(i, _)| *i);

        outcome.gate_ms = gate_ms;

        // Merge accepted speech pieces into long chunks (<=25s), decoding each chunk once.
        let gap = vec![0.0f32; (0.25 * SR as f32) as usize];
        let max_chunk = (25.0 * SR as f32) as usize;
        let pre_max = (0.8 * SR as f32) as usize;
        let post_max = (0.5 * SR as f32) as usize;
        let mut chunks: Vec<Vec<f32>> = Vec::new();
        let mut cur: Vec<f32> = Vec::new();
        let mut accepted_flags = vec![false; segments.len()];
        for (i, _) in &accepted_items {
            accepted_flags[*i] = true;
        }
        for (i, override_audio) in accepted_items {
            let slice: Vec<f32> = if let Some(a) = override_audio {
                a
            } else {
                let (s, e) = spans[i];
                let left_gap = if i > 0 { s.saturating_sub(spans[i - 1].1) } else { s };
                let right_gap = if i + 1 < spans.len() {
                    spans[i + 1].0.saturating_sub(e)
                } else {
                    audio_len.saturating_sub(e)
                };
                let prev_accepted = i > 0 && accepted_flags[i - 1];
                let next_accepted = i + 1 < spans.len() && accepted_flags[i + 1];
                // Only reserve half the gap when the neighbouring VAD segment is also being
                // sent to ASR; if it was rejected, use the whole gap up to pre_max/post_max
                // to recover weak onsets/endings without duplicating transmitted audio.
                let pre = if i == 0 || !prev_accepted {
                    pre_max.min(left_gap)
                } else {
                    let prev_post = post_max.min(left_gap / 2);
                    pre_max.min(left_gap.saturating_sub(prev_post))
                };
                let post = if i + 1 >= spans.len() || !next_accepted {
                    post_max.min(right_gap)
                } else {
                    post_max.min(right_gap / 2)
                };
                let ps = s.saturating_sub(pre);
                let pe = (e + post).min(audio_len);
                audio[ps..pe].to_vec()
            };
            // Never let a single slice exceed the 25s chunk limit (VAD can emit ~30s segments).
            // Split into balanced pieces (avoids a tiny tail chunk that can hallucinate in ASR).
            let pieces: Vec<Vec<f32>> = if slice.len() > max_chunk {
                let n_parts = (slice.len() + max_chunk - 1) / max_chunk;
                let part_len = (slice.len() + n_parts - 1) / n_parts;
                slice.chunks(part_len).map(|c| c.to_vec()).collect()
            } else {
                vec![slice]
            };
            for piece in pieces {
                if !cur.is_empty() && cur.len() + gap.len() + piece.len() > max_chunk {
                    chunks.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.extend_from_slice(&gap);
                }
                cur.extend_from_slice(&piece);
            }
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }
        debug_assert!(chunks.iter().all(|c| c.len() <= max_chunk));
        outcome.accepted = reports.iter().filter(|r| r.accepted).count();

        let t_asr = Instant::now();
        let mut texts: Vec<String> = Vec::new();
        for chunk in &chunks {
            let text = self.transcribe(chunk);
            if !text.is_empty() {
                texts.push(text);
            }
        }
        outcome.asr_ms = t_asr.elapsed().as_secs_f64() * 1000.0;
        outcome.text = join_texts(&texts);
        outcome.segments = reports;
        Ok(outcome)
    }
}

pub fn join_texts(parts: &[String]) -> String {
    let mut out = String::new();
    for p in parts {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        if out.is_empty() {
            out.push_str(p);
            continue;
        }
        let last = out.chars().last().unwrap();
        let first = p.chars().next().unwrap();
        // No forced comma insertion: keep model punctuation; add a space only at ASCII word boundary.
        if last.is_ascii_alphanumeric() && first.is_ascii_alphanumeric() {
            out.push(' ');
        }
        out.push_str(p);
    }
    out
}
