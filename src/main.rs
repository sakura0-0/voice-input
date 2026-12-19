mod audio;
mod config;
mod daemon;
mod enroll;
mod llm;
mod log;
mod profile;
mod speech;

use anyhow::{bail, Context, Result};
use audio::{read_wav, record_for, write_wav, SR};
use clap::{Parser, Subcommand};
use config::{write_default_config_if_missing, Config};
use enroll::enroll_from_samples;
use profile::{load_profile, save_profile};
use speech::SpeechEngine;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "voice-input", version, about = "SenseVoice 语音输入（声纹门控）")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// 运行全局热键守护进程（开机自启调用此命令）
    Daemon,
    /// 注册/更新声纹（用日常使用的麦克风朗读 10-15 秒）
    Enroll {
        /// 录音秒数
        #[arg(long, default_value_t = 15)]
        seconds: u64,
        /// 从已有 WAV 文件注册（调试/测试用）
        #[arg(long)]
        from_file: Option<PathBuf>,
        /// 声纹阈值（cosine），默认 0.55
        #[arg(long, default_value_t = 0.55)]
        threshold: f32,
        /// 指定 PipeWire/Pulse 录音源（默认跟随系统默认输入）
        #[arg(long)]
        source: Option<String>,
    },
    /// 用 WAV 文件测试完整流程（声纹门控 + ASR），不粘贴
    TestFile {
        file: PathBuf,
        /// 关闭声纹门控
        #[arg(long)]
        no_gate: bool,
        /// 覆盖阈值
        #[arg(long)]
        threshold: Option<f32>,
        /// 覆盖增强模式: off / voxlock
        #[arg(long)]
        enhance: Option<String>,
        /// 覆盖 ASR 引擎: sensevoice / whisper
        #[arg(long)]
        engine: Option<String>,
        /// 运行后调用本地 LLM 纠错
        #[arg(long)]
        llm: bool,
    },
    /// 仅识别 WAV 文件（VAD + 声纹门控 + ASR 或直通），不粘贴
    Transcribe {
        file: PathBuf,
        #[arg(long)]
        no_gate: bool,
        #[arg(long)]
        threshold: Option<f32>,
        /// 覆盖 ASR 引擎: sensevoice / whisper
        #[arg(long)]
        engine: Option<String>,
    },
    /// 从麦克风录一段 WAV（调试用）
    Record {
        #[arg(long, default_value_t = 5)]
        seconds: u64,
        #[arg(long, default_value = "/tmp/voice-input-record.wav")]
        out: PathBuf,
        #[arg(long)]
        source: Option<String>,
    },
    /// 多引擎对比：对一批 WAV 分别跑指定引擎，打印耗时与（可选）字符错误率
    Compare {
        /// 待测 WAV 文件列表
        files: Vec<PathBuf>,
        /// 逗号分隔的引擎列表
        #[arg(long, default_value = "sensevoice,whisper")]
        engines: String,
        /// 关闭声纹门控
        #[arg(long)]
        no_gate: bool,
        /// 覆盖阈值
        #[arg(long)]
        threshold: Option<f32>,
        /// 覆盖增强模式: off / voxlock
        #[arg(long)]
        enhance: Option<String>,
        /// 参考文本 TSV: basename<TAB>reference（每行一个文件）
        #[arg(long)]
        refs: Option<PathBuf>,
        /// 对 ASR 结果调用本地 LLM 纠错后再计算 CER
        #[arg(long)]
        llm: bool,
    },
    /// 直接测试本地 LLM 纠错（不经过 ASR）
    Correct {
        /// 待纠错的 ASR 文本
        text: String,
        /// 上文（可选，多句用空格分隔）
        #[arg(long)]
        context: Option<String>,
    },
    /// 修改声纹阈值
    Threshold { value: f32 },
    /// 显示当前配置和数据路径
    Info,
}

fn new_engine(cfg: &Config) -> Result<SpeechEngine> {
    let t = Instant::now();
    let e = SpeechEngine::new(cfg)?;
    vlog!(
        "模型加载完成 (engine={} dim={}) 用时 {:.0}ms",
        e.engine_name(),
        e.speaker_dim(),
        t.elapsed().as_secs_f64() * 1000.0
    );
    Ok(e)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = Config::load().context("读取配置失败")?;
    cfg.validate()?;

    match cli.cmd {
        Cmd::Daemon => {
            write_default_config_if_missing(&cfg)?;
            daemon::run(cfg)?;
        }
        Cmd::Info => {
            println!("配置文件: {}", config::path_display(&config::config_path()));
            println!("数据目录: {}", config::path_display(&cfg.data_dir()));
            println!("模型目录: {}", config::path_display(&cfg.models_dir()));
            println!("声纹文件: {}", config::path_display(&cfg.voiceprint_path()));
            println!("注册音频: {}", config::path_display(&cfg.enroll_wav_path()));
            println!("热键: {}", cfg.hotkey);
            println!("ASR 引擎: {} (whisper_language={:?}, whisper_threads={})", cfg.engine, cfg.whisper_language, cfg.whisper_num_threads);
            println!("门控模式: {}  增强: {}", cfg.gate_mode, cfg.enhance);
            println!("门控: {} (阈值覆盖={:?})", cfg.gate_enabled, cfg.threshold);
            println!(
                "LLM: enabled={} endpoint={} health={} timeout={}ms model={}",
                cfg.llm_enabled,
                cfg.llm_endpoint,
                llm::health(&cfg, 500),
                cfg.llm_timeout_ms,
                cfg.llm_model().display()
            );
            println!("LLM热词文件: {}", cfg.llm_hotwords_path().display());
            if let Some(p) = load_profile(&cfg.voiceprint_path())? {
                println!(
                    "已注册声纹: dim={} samples={} speech={:.1}s threshold={:.2}",
                    p.dim, p.samples, p.speech_secs, p.threshold
                );
            } else {
                println!("尚未注册声纹");
            }
        }
        Cmd::Threshold { value } => {
            let mut p = load_profile(&cfg.voiceprint_path())?
                .ok_or_else(|| anyhow::anyhow!("尚未注册声纹"))?;
            p.threshold = value.clamp(0.30, 0.90);
            save_profile(&cfg.voiceprint_path(), &p)?;
            println!("声纹阈值已设为 {:.2}", p.threshold);
        }
        Cmd::Record {
            seconds,
            out,
            source,
        } => {
            eprintln!("录音 {} 秒…", seconds);
            let samples = record_for(source.as_deref(), seconds as f32)?;
            write_wav(&out, &samples)?;
            println!(
                "已保存 {} ({:.2}s, {} 采样)",
                out.display(),
                samples.len() as f32 / SR as f32,
                samples.len()
            );
        }
        Cmd::Enroll {
            seconds,
            from_file,
            threshold,
            source,
        } => {
            let samples = if let Some(f) = from_file {
                read_wav(&f)?
            } else {
                let src = source.or_else(|| cfg.source.clone());
                eprintln!(
                    "请用日常使用的麦克风连续朗读约 {} 秒（中英文皆可，正常语速）。",
                    seconds
                );
                eprintln!("建议内容：自报姓名、今天的工作安排、一段中英夹杂的句子、数字电话号码等。");
                eprintln!("现在开始朗读…");
                record_for(src.as_deref(), seconds as f32)?
            };
            let dur = samples.len() as f32 / SR as f32;
            eprintln!("录音完成 {:.2}s，提取声纹中…", dur);
            let engine = new_engine(&cfg)?;
            if engine.speaker_dim() == 0 {
                bail!("声纹模型维度异常");
            }
            let (prof, enroll_audio, rep) = enroll_from_samples(&engine, &samples, threshold)?;
            cfg.ensure_data_dir()?;
            save_profile(&cfg.voiceprint_path(), &prof)?;
            write_wav(&cfg.enroll_wav_path(), &enroll_audio)?;

            let (pair_min, pair_mean) = if rep.similarity_pairs.is_empty() {
                (1.0f32, 1.0f32)
            } else {
                let mn = rep
                    .similarity_pairs
                    .iter()
                    .cloned()
                    .fold(f32::INFINITY, f32::min);
                let mean = rep.similarity_pairs.iter().sum::<f32>()
                    / rep.similarity_pairs.len() as f32;
                (mn, mean)
            };
            println!("\n===== 声纹注册完成 =====");
            println!("VAD 语音段: {}  嵌入样本: {}/{}", rep.vad_segments, rep.embeddings_kept, rep.embeddings_total);
            println!("有效语音: {:.2}s", rep.speech_secs);
            println!(
                "内部一致性: 均值 {:.3}  两两相似度 min={:.3} mean={:.3}",
                rep.consistency_mean, pair_min, pair_mean
            );
            println!("声纹维度: {}  阈值: {:.2}", prof.dim, prof.threshold);
            println!("声纹文件: {}", cfg.voiceprint_path().display());
            println!("注册音频: {}", cfg.enroll_wav_path().display());
            if rep.speech_secs < 3.0 {
                println!(
                    "⚠ 有效语音不足 3 秒，已自动补静音；VoxLock 增强建议用 ≥3 秒的真实语音重新注册。"
                );
            }
            if rep.consistency_mean < 0.55 {
                println!("⚠ 内部一致性偏低，可能混入了其他说话人或噪声，建议在安静环境重录。");
            }
            println!("现在可以测试: voice-input test-file <某个wav>，或直接按 {} 说话。", cfg.hotkey);
        }
        Cmd::Transcribe {
            file,
            no_gate,
            threshold,
            engine: engine_override,
        } => {
            let cfg = Config { engine: engine_override.unwrap_or_else(|| cfg.engine.clone()), ..cfg.clone() };
            let samples = read_wav(&file)?;
            let mut engine = new_engine(&cfg)?;
            if no_gate {
                let text = engine.transcribe_only(&samples);
                println!("{}", text);
            } else {
                let prof = load_profile(&cfg.voiceprint_path())?;
                let th = threshold.or(cfg.threshold);
                let vs = cfg.enroll_wav_path();
                let vs_opt = if vs.exists() { Some(vs.as_path()) } else { None };
                let out = engine.process(
                    &samples,
                    prof.as_ref(),
                    cfg.gate_enabled,
                    th,
                    &cfg.enhance,
                    vs_opt,
                    cfg.min_segment_secs,
                    &cfg.gate_mode,
                )?;
                for rep in &out.segments {
                    println!(
                        "段{} [{:.2}-{:.2}s] {:.2}s whole={:?} median={:?} pass={:.2} accepted={} reason={}",
                        rep.index, rep.start_s, rep.end_s, rep.duration, rep.whole_score, rep.median_score,
                        rep.pass_ratio, rep.accepted, rep.reason
                    );
                }
                println!("TEXT: {}", out.text);
            }
        }
        Cmd::TestFile {
            file,
            no_gate,
            threshold,
            enhance,
            engine: engine_override,
            llm: use_llm,
        } => {
            let cfg = Config { engine: engine_override.unwrap_or_else(|| cfg.engine.clone()), ..cfg.clone() };
            let samples = read_wav(&file)?;
            let dur = samples.len() as f32 / SR as f32;
            let mut engine = new_engine(&cfg)?;
            let prof = load_profile(&cfg.voiceprint_path())?;
            if cfg.gate_enabled && !no_gate && prof.is_none() {
                bail!("尚未注册声纹，请先运行: voice-input enroll（或加 --no-gate）");
            }
            let enh = enhance.unwrap_or_else(|| cfg.enhance.clone());
            let th = threshold.or(cfg.threshold);
            let vs = cfg.enroll_wav_path();
            let vs_opt = if vs.exists() { Some(vs.as_path()) } else { None };
            let out = engine.process(
                &samples,
                prof.as_ref(),
                cfg.gate_enabled && !no_gate,
                th,
                &enh,
                vs_opt,
                cfg.min_segment_secs,
                &cfg.gate_mode,
            )?;
            println!("文件: {} ({:.2}s)  引擎: {}", file.display(), dur, engine.engine_name());
            println!(
                "阈值: {}  增强: {}  门控: {}",
                th.unwrap_or_else(|| prof.as_ref().map(|p| p.threshold).unwrap_or(0.55)),
                enh,
                cfg.gate_enabled && !no_gate
            );
            for rep in &out.segments {
                println!(
                    "  段{} [{:.2}-{:.2}s] {:.2}s whole={} median={} pass={:.2} maxw={} ambig={} accepted={} trim={} vox={} reason={}",
                    rep.index,
                    rep.start_s,
                    rep.end_s,
                    rep.duration,
                    rep.whole_score.map(|s| format!("{:.3}", s)).unwrap_or("-".into()),
                    rep.median_score.map(|s| format!("{:.3}", s)).unwrap_or("-".into()),
                    rep.pass_ratio,
                    rep.max_win.map(|s| format!("{:.3}", s)).unwrap_or("-".into()),
                    rep.ambig_ratio.map(|s| format!("{:.2}", s)).unwrap_or("-".into()),
                    rep.accepted,
                    rep.trimmed,
                    rep.voxlock,
                    rep.reason
                );
            }
            println!(
                "接受 {} 段 / 拒绝 {} 段 | VAD {:.0}ms 门控 {:.0}ms ASR {:.0}ms 增强 {:.0}ms",
                out.accepted, out.rejected, out.vad_ms, out.gate_ms, out.asr_ms, out.enhance_ms
            );
            if let Some(ms) = out.max_score {
                println!("最高声纹相似度: {:.3}", ms);
            }
            println!("TEXT: {}", if out.text.is_empty() { "(空)" } else { &out.text });
            if use_llm && !out.text.is_empty() {
                let r = llm::correct(&cfg, &out.text, &[]);
                println!(
                    "LLM: applied={} reason={} ratio={:.3} llm_ms={:.0}",
                    r.applied, r.reason, r.edit_ratio, r.llm_ms
                );
                println!("TEXT(LLM): {}", r.text);
            }
        }
        Cmd::Correct { text, context } => {
            let ctx: Vec<String> = context
                .map(|c| vec![c])
                .unwrap_or_default();
            let hot = llm::load_hotwords(&cfg.llm_hotwords_path());
            println!("热词数: {}", hot.len());
            let r = llm::correct(&cfg, &text, &ctx);
            println!("原始: {}", text);
            println!("结果: {}", r.text);
            println!(
                "applied={} reason={} edit_ratio={:.3} llm_ms={:.0}",
                r.applied, r.reason, r.edit_ratio, r.llm_ms
            );
        }
        Cmd::Compare {
            files,
            engines,
            no_gate,
            threshold,
            enhance,
            refs,
            llm: use_llm,
        } => {
            let mut ref_map: HashMap<String, String> = HashMap::new();
            if let Some(rp) = refs {
                for line in std::fs::read_to_string(&rp)
                    .with_context(|| format!("读取参考文本失败: {}", rp.display()))?
                    .lines()
                {
                    let line = line.trim_end_matches(['\r', '\n']);
                    if line.trim().is_empty() || line.starts_with('#') {
                        continue;
                    }
                    if let Some((k, v)) = line.split_once('\t') {
                        ref_map.insert(k.trim().to_string(), v.to_string());
                    }
                }
            }
            let prof = load_profile(&cfg.voiceprint_path())?;
            let gate = cfg.gate_enabled && !no_gate;
            if gate && prof.is_none() {
                bail!("尚未注册声纹，请先运行: voice-input enroll（或加 --no-gate）");
            }
            let enh = enhance.unwrap_or_else(|| cfg.enhance.clone());
            let th = threshold.or(cfg.threshold);
            let vs = cfg.enroll_wav_path();
            let vs_opt = if vs.exists() { Some(vs.as_path()) } else { None };
            let mut wav_cache: Vec<(PathBuf, Vec<f32>)> = Vec::new();
            for f in &files {
                let samples = read_wav(f).with_context(|| format!("读取 {}", f.display()))?;
                wav_cache.push((f.clone(), samples));
            }
            let warm = vec![0.0f32; SR as usize];
            for eng in engines.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                let cfg2 = Config { engine: eng.to_string(), ..cfg.clone() };
                let t_load = Instant::now();
                let mut engine = new_engine(&cfg2)?;
                let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                let tw = Instant::now();
                let _ = engine.transcribe_only(&warm);
                let warm_ms = tw.elapsed().as_secs_f64() * 1000.0;
                println!("=== engine={} load={:.0}ms warmup={:.0}ms ===", engine.engine_name(), load_ms, warm_ms);
                println!("file\tdur_s\tproc_ms\tvad_ms\tgate_ms\tasr_ms\tllm_ms\tacc\trej\tCER\ttext");
                for (f, samples) in &wav_cache {
                    let dur = samples.len() as f32 / SR as f32;
                    let t = Instant::now();
                    let out = engine.process(
                        samples,
                        prof.as_ref(),
                        gate,
                        th,
                        &enh,
                        vs_opt,
                        cfg.min_segment_secs,
                        &cfg.gate_mode,
                    )?;
                    let mut text = out.text.clone();
                    let mut llm_ms = 0.0f64;
                    if use_llm && !text.is_empty() {
                        let r = llm::correct(&cfg, &text, &[]);
                        llm_ms = r.llm_ms;
                        if r.applied {
                            text = r.text;
                        }
                    }
                    let proc_ms = t.elapsed().as_secs_f64() * 1000.0;
                    let base = f.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    let cer_s = match ref_map.get(&base) {
                        Some(r) => format!("{:.3}", cer(r, &text)),
                        None => "NA".into(),
                    };
                    println!(
                        "{}\t{:.2}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{}\t{}\t{}\t{}",
                        base,
                        dur,
                        proc_ms,
                        out.vad_ms,
                        out.gate_ms,
                        out.asr_ms,
                        llm_ms,
                        out.accepted,
                        out.rejected,
                        cer_s,
                        text.replace(['\r', '\n', '\t'], " ")
                    );
                }
            }
        }
    }
    Ok(())
}

fn normalize_for_cer(s: &str) -> Vec<char> {
    s.chars()
        .flat_map(|c| c.to_lowercase())
        .filter(|c| c.is_alphanumeric())
        .collect()
}

fn edit_distance(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn cer(reference: &str, hypothesis: &str) -> f32 {
    let r = normalize_for_cer(reference);
    let h = normalize_for_cer(hypothesis);
    if r.is_empty() {
        return 0.0;
    }
    edit_distance(&r, &h) as f32 / r.len() as f32
}
