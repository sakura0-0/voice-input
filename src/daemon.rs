use crate::audio::{copy_to_clipboard, notify, paste_text, Recorder, SR};
use crate::config::Config;
use crate::llm;
use crate::profile::load_profile;
use crate::speech::SpeechEngine;
use crate::vlog;
use anyhow::{bail, Context, Result};
use global_hotkey::hotkey::HotKey;
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct RecState {
    last_len: usize,
    last_speech: Instant,
    loud_secs: f32,
}

fn acquire_lock() -> Result<std::fs::File> {
    let mut f = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open("/tmp/voice-input-daemon.lock")
        .context("无法打开守护进程锁文件")?;
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        bail!("另一个 voice-input daemon 已在运行（/tmp/voice-input-daemon.lock 被占用）");
    }
    let _ = f.set_len(0);
    let _ = writeln!(f, "{}", std::process::id());
    Ok(f)
}

fn preview(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    let p: String = text.chars().take(max_chars).collect();
    if count > max_chars {
        format!("{}…", p)
    } else {
        p
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct InputEvent {
    tv_sec: i64,
    tv_usec: i64,
    type_: u16,
    code: u16,
    value: i32,
}

fn find_remote_evdev(name: &str) -> Option<String> {
    let entries = std::fs::read_dir("/sys/class/input").ok()?;
    for e in entries.flatten() {
        let fname = e.file_name().to_string_lossy().to_string();
        if !fname.starts_with("event") {
            continue;
        }
        let name_path = e.path().join("device/name");
        if let Ok(n) = std::fs::read_to_string(&name_path) {
            if n.trim() == name {
                return Some(format!("/dev/input/{}", fname));
            }
        }
    }
    None
}

fn spawn_remote_listener(cfg: &Config) -> Option<Arc<AtomicBool>> {
    let mode = cfg.remote_evdev.as_deref()?.trim();
    if mode.is_empty() || cfg.remote_key_codes.is_empty() {
        return None;
    }
    let auto = mode.eq_ignore_ascii_case("auto");
    let fixed_path = if auto { None } else { Some(mode.to_string()) };
    let device_name = cfg.remote_device_name.clone();
    let keys = cfg.remote_key_codes.clone();
    let trigger = Arc::new(AtomicBool::new(false));
    let trigger_thread = Arc::clone(&trigger);
    std::thread::spawn(move || {
        let mut last_err = String::new();
        let mut opened_logged = false;
        loop {
            let path = if auto {
                find_remote_evdev(&device_name)
            } else {
                fixed_path.clone()
            };
            let Some(path) = path else {
                if last_err != "not_found" {
                    vlog!("等待遥控器设备出现: 名称='{}'（连接后自动监听）", device_name);
                    last_err = "not_found".into();
                }
                std::thread::sleep(Duration::from_secs(2));
                continue;
            };
            match File::open(&path) {
                Ok(mut f) => {
                    if !opened_logged {
                        vlog!(
                            "遥控器按键监听已启动: {} (触发键码={:?})",
                            path,
                            keys
                        );
                        opened_logged = true;
                        last_err.clear();
                    }
                    let mut buf = [0u8; std::mem::size_of::<InputEvent>()];
                    loop {
                        match f.read_exact(&mut buf) {
                            Ok(()) => {
                                let ev: InputEvent = unsafe {
                                    std::ptr::read_unaligned(buf.as_ptr() as *const InputEvent)
                                };
                                if ev.type_ == 1 && ev.value == 1 {
                                    if keys.contains(&ev.code) {
                                        vlog!("遥控器触发键按下: code={}", ev.code);
                                        trigger_thread.store(true, Ordering::SeqCst);
                                    } else {
                                        vlog!("遥控器按键: code={}", ev.code);
                                    }
                                }
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                if msg != last_err {
                                    vlog!("遥控器按键读取中断({}): {}，等待重连", path, msg);
                                    last_err = msg;
                                }
                                opened_logged = false;
                                break;
                            }
                        }
                    }
                }
                Err(e) => {
                    let kind = e.kind();
                    let hint = if kind == std::io::ErrorKind::PermissionDenied {
                        "权限不足：请安装 /etc/udev/rules.d/99-voice-input-remote.rules 或让用户可读该设备"
                    } else {
                        "无法打开设备"
                    };
                    let msg = format!("{}: {}", hint, e);
                    if msg != last_err {
                        vlog!("遥控器设备 {} 打开失败: {}", path, msg);
                        last_err = msg;
                    }
                }
            }
            std::thread::sleep(Duration::from_secs(3));
        }
    });
    Some(trigger)
}

fn spawn_atvv_listener(cfg: &Config) -> Option<Receiver<Vec<f32>>> {
    if !cfg.remote_atvv {
        return None;
    }
    let Some(mac) = cfg.remote_atvv_mac.clone() else {
        vlog!("remote_atvv=true 但未配置 remote_atvv_mac，跳过 ATVV 遥控器麦克风");
        return None;
    };
    let script = cfg.remote_atvv_script();
    if !script.exists() {
        vlog!("ATVV 桥接脚本不存在: {}（请安装 scripts/atvv_bridge.py）", script.display());
        return None;
    }
    let out_dir = PathBuf::from("/dev/shm/voice-input-atvv");
    let _ = std::fs::create_dir_all(&out_dir);
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let script_s = script.to_string_lossy().to_string();
    let out_s = out_dir.to_string_lossy().to_string();
    let notify_enabled = cfg.notify;
    std::thread::spawn(move || loop {
        let mut cmd = Command::new("python3");
        cmd.args([
            "-u",
            &script_s,
            "--mac",
            &mac,
            "--out-dir",
            &out_s,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .stdin(Stdio::null());
        #[cfg(target_os = "linux")]
        unsafe {
            use std::os::unix::process::CommandExt;
            cmd.pre_exec(|| {
                // Ensure the bridge exits if the daemon is killed/restarted.
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }
        match cmd.spawn() {
            Ok(mut child) => {
                vlog!("ATVV 遥控器麦克风桥接已启动: mac={}", mac);
                if let Some(out) = child.stdout.take() {
                    let reader = BufReader::new(out);
                    for line in reader.lines() {
                        match line {
                            Ok(l) if l.starts_with("ATVV_START\t") => {
                                vlog!("ATVV 语音键按下，开始采集");
                                notify(notify_enabled, "🎙 录音中（遥控器）… 松开语音键结束");
                            }
                            Ok(l) if l.starts_with("UTTERANCE\t") => {
                                let parts: Vec<&str> = l.split('\t').collect();
                                if parts.len() >= 2 {
                                    let path = PathBuf::from(parts[1]);
                                    let dur_txt = parts.get(2).copied().unwrap_or("?");
                                    match crate::audio::read_wav(&path) {
                                        Ok(samples) => {
                                            let _ = std::fs::remove_file(&path);
                                            vlog!(
                                                "ATVV 收到语音: 时长={}s 采样={}",
                                                dur_txt,
                                                samples.len()
                                            );
                                            let _ = tx.send(samples);
                                        }
                                        Err(e) => {
                                            vlog!("ATVV WAV 读取失败({}): {}", path.display(), e);
                                            let _ = std::fs::remove_file(&path);
                                        }
                                    }
                                }
                            }
                            Ok(l) => {
                                let t = l.trim();
                                if !t.is_empty() {
                                    vlog!("[atvv] {}", t);
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
                let status = child.wait();
                vlog!("ATVV bridge 退出: {:?}，3 秒后重启", status);
            }
            Err(e) => vlog!("启动 ATVV bridge 失败: {}", e),
        }
        std::thread::sleep(Duration::from_secs(3));
    });
    Some(rx)
}

fn spawn_llm_server(cfg: &Config) -> Option<Child> {
    let bin = cfg.llm_bin();
    let model = cfg.llm_model();
    if !bin.exists() {
        vlog!("LLM 启动跳过：缺少 llama-server: {}", bin.display());
        return None;
    }
    if !model.exists() {
        vlog!("LLM 启动跳过：缺少模型: {}", model.display());
        return None;
    }
    let (host, port, _) = match llm::parse_endpoint(&cfg.llm_endpoint) {
        Ok(v) => v,
        Err(e) => {
            vlog!("LLM 端点解析失败: {}", e);
            return None;
        }
    };
    let state_dir = crate::config::home_dir().join(".local/state/voice-input");
    let _ = std::fs::create_dir_all(&state_dir);
    let log_path = state_dir.join("llm.log");
    let log_out = OpenOptions::new().create(true).append(true).open(&log_path).ok();
    let log_err = log_out.as_ref().and_then(|f| f.try_clone().ok());
    let mut cmd = Command::new(&bin);
    cmd.args([
        "-m",
        &model.to_string_lossy(),
        "--host",
        &host,
        "--port",
        &port.to_string(),
        "-t",
        &cfg.llm_threads.max(1).to_string(),
        "-c",
        &cfg.llm_ctx_size.max(512).to_string(),
        "-ngl",
        "0",
        "-np",
        "1",
    ])
    .stdin(Stdio::null());
    if let Some(f) = log_out {
        cmd.stdout(Stdio::from(f));
    } else {
        cmd.stdout(Stdio::null());
    }
    if let Some(f) = log_err {
        cmd.stderr(Stdio::from(f));
    } else {
        cmd.stderr(Stdio::null());
    }
    match cmd.spawn() {
        Ok(child) => {
            vlog!(
                "已后台启动 llama-server (pid={}) 模型={} 日志={}，首次纠错需等模型加载完成",
                child.id(),
                model.display(),
                log_path.display()
            );
            Some(child)
        }
        Err(e) => {
            vlog!("启动 llama-server 失败: {}", e);
            None
        }
    }
}

fn stop_and_process(
    rec: Recorder,
    reason: &str,
    cfg: &Config,
    engine: &mut SpeechEngine,
    recent: &mut VecDeque<String>,
) {
    let t0 = Instant::now();
    let samples = match rec.stop() {
        Ok(s) => s,
        Err(e) => {
            vlog!("停止录音失败: {}", e);
            notify(cfg.notify, &format!("录音失败：{}", e));
            return;
        }
    };
    let stop_ms = t0.elapsed().as_secs_f64() * 1000.0;
    process_samples(samples, reason, stop_ms, t0, cfg, engine, recent);
}

#[allow(clippy::too_many_arguments)]
fn process_samples(
    samples: Vec<f32>,
    reason: &str,
    stop_ms: f64,
    t0: Instant,
    cfg: &Config,
    engine: &mut SpeechEngine,
    recent: &mut VecDeque<String>,
) {
    let dur = samples.len() as f32 / SR as f32;
    vlog!(
        "录音结束({}) 时长 {:.2}s 停止耗时 {:.0}ms",
        reason,
        dur,
        stop_ms
    );
    if dur < cfg.min_record_secs {
        vlog!("录音太短，忽略");
        notify(cfg.notify, "录音太短，未识别");
        return;
    }

    // Remote ATVV audio uses the main profile (enrolled with the remote mic);
    // other capture paths (built-in mic hotkey) prefer a separate .builtin profile if present.
    let use_builtin = reason != "atvv"
        && cfg.data_dir().join("voiceprint.builtin.json").exists();
    let profile_path = if use_builtin {
        cfg.data_dir().join("voiceprint.builtin.json")
    } else {
        cfg.voiceprint_path()
    };
    let enroll_path = if use_builtin {
        cfg.data_dir().join("enroll.builtin.wav")
    } else {
        cfg.enroll_wav_path()
    };
    vlog!(
        "声纹配置: {} ({})",
        profile_path.display(),
        if use_builtin { "内置麦/默认麦克风" } else { "遥控器 ATVV 麦克风" }
    );
    let profile = match load_profile(&profile_path) {
        Ok(p) => p,
        Err(e) => {
            vlog!("声纹文件读取失败: {}", e);
            notify(cfg.notify, &format!("声纹文件异常：{}", e));
            return;
        }
    };
    if cfg.gate_enabled && profile.is_none() {
        vlog!("未注册声纹，拒绝识别（fail-closed）");
        notify(
            cfg.notify,
            "尚未注册声纹\n请先在终端运行: voice-input enroll",
        );
        return;
    }

    let voice_sample_opt = if enroll_path.exists() {
        Some(enroll_path.as_path())
    } else {
        None
    };

    let t_proc = Instant::now();
    let outcome = match engine.process(
        &samples,
        profile.as_ref(),
        cfg.gate_enabled,
        cfg.threshold,
        &cfg.enhance,
        voice_sample_opt,
        cfg.min_segment_secs,
        &cfg.gate_mode,
    ) {
        Ok(o) => o,
        Err(e) => {
            vlog!("识别出错: {}", e);
            notify(cfg.notify, &format!("识别出错：{}", e));
            return;
        }
    };
    let proc_ms = t_proc.elapsed().as_secs_f64() * 1000.0;

    for rep in &outcome.segments {
        let whole = rep
            .whole_score
            .map(|s| format!("{:.3}", s))
            .unwrap_or_else(|| "-".into());
        let med = rep
            .median_score
            .map(|s| format!("{:.3}", s))
            .unwrap_or_else(|| "-".into());
        let maxw = rep
            .max_win
            .map(|s| format!("{:.3}", s))
            .unwrap_or_else(|| "-".into());
        let ambg = rep
            .ambig_ratio
            .map(|s| format!("{:.2}", s))
            .unwrap_or_else(|| "-".into());
        vlog!(
            "  段{} [{:.2}-{:.2}s] {:.2}s 声纹 whole={} median={} pass={:.2} maxw={} ambig={} accepted={} trim={} vox={} reason={}",
            rep.index,
            rep.start_s,
            rep.end_s,
            rep.duration,
            whole,
            med,
            rep.pass_ratio,
            maxw,
            ambg,
            rep.accepted,
            rep.trimmed,
            rep.voxlock,
            rep.reason
        );
    }
    vlog!(
        "处理完成 段={} 接受={} 拒绝={} | VAD {:.0}ms 门控 {:.0}ms ASR {:.0}ms 增强 {:.0}ms 总 {:.0}ms | 文本长度={}",
        outcome.segments.len(),
        outcome.accepted,
        outcome.rejected,
        outcome.vad_ms,
        outcome.gate_ms,
        outcome.asr_ms,
        outcome.enhance_ms,
        proc_ms,
        outcome.text.chars().count()
    );
    if cfg.debug_log_text {
        vlog!("识别文本: {:?}", outcome.text);
    }

    let mut final_text = outcome.text.clone();
    let mut llm_ms = 0.0f64;
    if cfg.llm_enabled && !final_text.is_empty() {
        let ctx: Vec<String> = if cfg.llm_context_sentences > 0 {
            recent
                .iter()
                .rev()
                .take(cfg.llm_context_sentences)
                .rev()
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        let r = llm::correct(cfg, &final_text, &ctx);
        llm_ms = r.llm_ms;
        vlog!(
            "LLM 纠错: applied={} reason={} ratio={:.3} 耗时={:.0}ms raw_chars={} final_chars={}",
            r.applied,
            r.reason,
            r.edit_ratio,
            r.llm_ms,
            outcome.text.chars().count(),
            r.text.chars().count()
        );
        if cfg.debug_log_text {
            vlog!("ASR原文: {:?}", outcome.text);
            vlog!("LLM输出: {:?}", r.text);
        }
        if r.applied {
            final_text = r.text;
        } else {
            final_text = outcome.text.clone();
        }
    }

    if !final_text.is_empty() {
        if cfg.llm_context_sentences > 0 {
            recent.push_back(final_text.clone());
            while recent.len() > cfg.llm_context_sentences {
                recent.pop_front();
            }
        }
        let t_paste = Instant::now();
        let res = if cfg.paste {
            paste_text(&final_text)
        } else {
            copy_to_clipboard(&final_text)
        };
        let paste_ms = t_paste.elapsed().as_secs_f64() * 1000.0;
        match res {
            Ok(()) => {
                let total = t0.elapsed().as_secs_f64() * 1000.0;
                vlog!(
                    "上屏成功 paste={:.0}ms llm={:.0}ms stop->上屏={:.0}ms 文本={:?}",
                    paste_ms,
                    llm_ms,
                    total,
                    if cfg.debug_log_text { final_text.as_str() } else { "<hidden>" }
                );
                notify(
                    cfg.notify,
                    &format!("✅ 已上屏：{}", preview(&final_text, 25)),
                );
            }
            Err(e) => {
                vlog!("上屏失败: {}", e);
                if cfg.paste {
                    match copy_to_clipboard(&final_text) {
                        Ok(()) => notify(cfg.notify, "已复制到剪贴板，请手动按 Ctrl+V"),
                        Err(e2) => notify(cfg.notify, &format!("上屏失败：{} / {}", e, e2)),
                    }
                } else {
                    notify(cfg.notify, &format!("复制失败：{}", e));
                }
            }
        }
    } else if outcome.rejected > 0 {
        let mut msg = format!("未检测到你的语音（已拒绝 {} 段：未通过声纹或过短", outcome.rejected);
        if let Some(ms) = outcome.max_score {
            msg.push_str(&format!("，最高相似度 {:.2}", ms));
        }
        msg.push('）');
        vlog!("{}", msg);
        notify(cfg.notify, &msg);
    } else {
        vlog!("未检测到语音或识别为空");
        notify(cfg.notify, "未检测到语音");
    }
}

pub fn run(cfg: Config) -> Result<()> {
    let _lock = acquire_lock()?;
    vlog!(
        "voice-input daemon 启动 (hotkey={} engine={} source={} gate={} gate_mode={} enhance={} llm={} threshold={:?})",
        cfg.hotkey,
        cfg.engine,
        cfg.source.as_deref().unwrap_or("<default>"),
        cfg.gate_enabled,
        cfg.gate_mode,
        cfg.enhance,
        cfg.llm_enabled,
        cfg.threshold
    );
    if cfg.gate_enabled && !cfg.voiceprint_path().exists() {
        vlog!(
            "警告: 尚未注册声纹 {}，录音将 fail-closed。请运行 voice-input enroll",
            cfg.voiceprint_path().display()
        );
    }

    let t_models = Instant::now();
    let mut engine = SpeechEngine::new(&cfg).context("初始化语音模型失败")?;
    vlog!(
        "模型加载完成: engine={} SenseVoice/Whisper + Silero VAD + CAM++ (dim={}) 用时 {:.0}ms",
        engine.engine_name(),
        engine.speaker_dim(),
        t_models.elapsed().as_secs_f64() * 1000.0
    );

    if cfg.enhance.eq_ignore_ascii_case("auto") || cfg.enhance.eq_ignore_ascii_case("voxlock") {
        let vs = cfg.enroll_wav_path();
        if vs.exists() {
            let tv = Instant::now();
            match engine.prewarm_voxlock(&vs) {
                Ok(()) => vlog!(
                    "VoxLock 模型预加载完成 用时 {:.0}ms",
                    tv.elapsed().as_secs_f64() * 1000.0
                ),
                Err(e) => vlog!("VoxLock 预加载失败（不影响常规识别，按需提取时不可用）: {}", e),
            }
        }
    }

    let _llm_child: Option<Child> = if cfg.llm_enabled {
        if llm::health(&cfg, 300) {
            vlog!("本地 LLM 服务已就绪: {}", cfg.llm_endpoint);
            None
        } else if cfg.llm_autostart {
            spawn_llm_server(&cfg)
        } else {
            vlog!("本地 LLM 未就绪且 llm_autostart=false，纠错将回退原始 ASR 文本");
            None
        }
    } else {
        vlog!("LLM 纠错已关闭 (llm_enabled=false)");
        None
    };

    let manager = GlobalHotKeyManager::new().context("初始化 X11 全局热键失败")?;
    let hotkey: HotKey = cfg
        .hotkey
        .parse()
        .map_err(|e| anyhow::anyhow!("热键格式错误 '{}': {}", cfg.hotkey, e))?;
    manager
        .register(hotkey)
        .with_context(|| format!("注册全局热键失败: {}", cfg.hotkey))?;
    vlog!("全局热键已注册: {}", cfg.hotkey);
    let remote_trigger = spawn_remote_listener(&cfg);
    let atvv_rx = spawn_atvv_listener(&cfg);

    let rx = GlobalHotKeyEvent::receiver();
    let mut recording: Option<Recorder> = None;
    let mut rec_state: Option<RecState> = None;
    let mut recent: VecDeque<String> = VecDeque::new();
    let mut last_press = Instant::now() - Duration::from_secs(5);

    loop {
        // Check active recording for auto-stop / max duration / unexpected exit.
        let mut stop_reason: Option<&'static str> = None;
        if let Some(rec) = recording.as_mut() {
            let st = rec_state.as_mut().unwrap();
            let cur_len = rec.len();
            if cur_len > st.last_len {
                let rms = rec.rms_between(st.last_len, cur_len);
                let dt = (cur_len - st.last_len) as f32 / SR as f32;
                if rms >= cfg.auto_stop_rms {
                    st.last_speech = Instant::now();
                    st.loud_secs += dt;
                }
                st.last_len = cur_len;
            }
            let elapsed = rec.started_at.elapsed().as_secs_f32();
            if !rec.is_running() {
                stop_reason = Some("capture_exit");
            } else if elapsed >= cfg.max_record_secs {
                stop_reason = Some("max_duration");
            } else if cfg.auto_stop_ms > 0
                && st.loud_secs >= 0.25
                && st.last_speech.elapsed().as_millis() as u64 >= cfg.auto_stop_ms
                && elapsed >= 0.8
            {
                stop_reason = Some("auto_silence");
            }
        }
        if let Some(reason) = stop_reason {
            let rec = recording.take().unwrap();
            rec_state = None;
            stop_and_process(rec, reason, &cfg, &mut engine, &mut recent);
            continue;
        }

        if let Some(arx) = &atvv_rx {
            while let Ok(samples) = arx.try_recv() {
                if recording.is_some() {
                    vlog!("收到 ATVV 语音时正在热键录音，忽略本次 ATVV 音频");
                    continue;
                }
                let t0 = Instant::now();
                process_samples(samples, "atvv", 0.0, t0, &cfg, &mut engine, &mut recent);
            }
        }

        let mut triggered = false;
        if let Ok(ev) = rx.recv_timeout(Duration::from_millis(20)) {
            if ev.state() == HotKeyState::Pressed {
                triggered = true;
            }
        }
        if let Some(flag) = &remote_trigger {
            if flag.swap(false, Ordering::SeqCst) {
                triggered = true;
            }
        }
        if triggered {
            let now = Instant::now();
            if now.duration_since(last_press) < Duration::from_millis(300) {
                continue;
            }
            last_press = now;
            if recording.is_some() {
                let rec = recording.take().unwrap();
                rec_state = None;
                stop_and_process(rec, "hotkey", &cfg, &mut engine, &mut recent);
            } else {
                match Recorder::start(cfg.source.as_deref()) {
                    Ok(rec) => {
                        vlog!("热键/遥控器触发，开始录音");
                        notify(cfg.notify, "🎙 录音中（内置麦）… 说完再按一次结束");
                        rec_state = Some(RecState {
                            last_len: 0,
                            last_speech: Instant::now(),
                            loud_secs: 0.0,
                        });
                        recording = Some(rec);
                    }
                    Err(e) => {
                        vlog!("启动录音失败: {}", e);
                        notify(cfg.notify, &format!("录音启动失败：{}", e));
                    }
                }
            }
        }
    }
}
