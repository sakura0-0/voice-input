use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Config {
    /// Global hotkey in global-hotkey syntax, e.g. "ctrl+shift+m".
    pub hotkey: String,
    /// ASR engine: "sensevoice" (fast default) or "whisper" (large-v3-turbo int8, better context).
    pub engine: String,
    /// Whisper language: "" / "auto" = auto-detect, or "zh", "en", ...
    pub whisper_language: String,
    /// Threads used by the Whisper encoder/decoder.
    pub whisper_num_threads: i32,
    /// Optional PipeWire/Pulse source name passed to `parecord -d`.
    /// Empty / null means follow the current default source.
    pub source: Option<String>,
    /// SenseVoice language: "auto", "zh", "en", "ja", "ko", "yue".
    pub language: String,
    pub use_itn: bool,
    pub num_threads: i32,
    /// Auto-stop after this much trailing silence (ms). 0 disables auto-stop.
    pub auto_stop_ms: u64,
    /// RMS threshold (0..1) above which a 20ms chunk counts as speech for auto-stop.
    pub auto_stop_rms: f32,
    /// Max recording duration before forced stop.
    pub max_record_secs: f32,
    /// Ignore recordings shorter than this.
    pub min_record_secs: f32,
    /// Enable voiceprint gating ("only recognize my voice").
    pub gate_enabled: bool,
    /// Gating mode: "adaptive" (layered windows + trim + VoxLock fallback) or "legacy".
    pub gate_mode: String,
    /// Override the threshold stored in voiceprint.json. null = use profile value.
    pub threshold: Option<f32>,
    /// Speech segments shorter than this are rejected by the voiceprint gate.
    pub min_segment_secs: f32,
    /// Enhancement: "off", "auto" (VoxLock fallback for mixed segments), "voxlock" (always).
    pub enhance: String,
    /// Paste automatically with xdotool ctrl+v. If false, only copy to clipboard.
    pub paste: bool,
    /// Desktop notifications.
    pub notify: bool,
    /// Log recognized text (off by default for office privacy).
    pub debug_log_text: bool,
    /// Enable local LLM post-correction (context + hotwords).
    pub llm_enabled: bool,
    /// Let the daemon spawn llama-server automatically if it is not already running.
    pub llm_autostart: bool,
    /// OpenAI-compatible chat completions endpoint of llama-server.
    pub llm_endpoint: String,
    /// Path to llama-server binary (null => ~/.local/bin/llama-server).
    pub llm_bin: Option<String>,
    /// Path to Qwen GGUF model (null => <data_dir>/models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).
    pub llm_model_path: Option<String>,
    /// llama-server threads.
    pub llm_threads: i32,
    /// llama-server context size.
    pub llm_ctx_size: i32,
    /// HTTP timeout for LLM correction in milliseconds.
    pub llm_timeout_ms: u64,
    /// Hotwords file, one term per line (null => ~/.config/voice-input/hotwords.txt).
    pub llm_hotwords_file: Option<String>,
    /// How many previous corrected sentences to provide as context.
    pub llm_context_sentences: usize,
    /// Optional Linux evdev device path, or "auto" to find the remote by name below.
    pub remote_evdev: Option<String>,
    /// Input device name used when remote_evdev = "auto".
    pub remote_device_name: String,
    /// Linux key codes (KEY_*) that toggle recording when pressed on the remote.
    pub remote_key_codes: Vec<u16>,
    /// Enable Chromecast/Google TV remote ATVV BLE microphone (via atvv_bridge.py).
    pub remote_atvv: bool,
    /// Bluetooth MAC of the ATVV voice remote.
    pub remote_atvv_mac: Option<String>,
    /// Path to atvv_bridge.py (null => ~/.local/bin/voice-input-atvv-bridge.py).
    pub remote_atvv_script: Option<String>,
    /// Model directory override.
    pub models_dir: Option<String>,
    /// Data directory override (voiceprint.json, enroll.wav).
    pub data_dir: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hotkey: "ctrl+shift+m".into(),
            engine: "sensevoice".into(),
            whisper_language: "".into(),
            whisper_num_threads: 8,
            source: None,
            language: "auto".into(),
            use_itn: true,
            num_threads: 4,
            auto_stop_ms: 2500,
            auto_stop_rms: 0.012,
            max_record_secs: 120.0,
            min_record_secs: 0.35,
            gate_enabled: true,
            gate_mode: "adaptive".into(),
            threshold: None,
            min_segment_secs: 0.25,
            enhance: "auto".into(),
            paste: true,
            notify: true,
            debug_log_text: false,
            llm_enabled: true,
            llm_autostart: true,
            llm_endpoint: "http://127.0.0.1:8080".into(),
            llm_bin: None,
            llm_model_path: None,
            llm_threads: 16,
            llm_ctx_size: 4096,
            llm_timeout_ms: 4000,
            llm_hotwords_file: None,
            llm_context_sentences: 2,
            remote_evdev: None,
            remote_device_name: "Chromecast Remote Keyboard".into(),
            remote_key_codes: Vec::new(),
            remote_atvv: false,
            remote_atvv_mac: None,
            remote_atvv_script: None,
            models_dir: None,
            data_dir: None,
        }
    }
}

pub fn home_dir() -> PathBuf {
    if let Some(h) = std::env::var_os("HOME") {
        return PathBuf::from(h);
    }
    if let Some(user) = std::env::var_os("USER") {
        return PathBuf::from("/home").join(user);
    }
    PathBuf::from("/")
}

pub fn config_path() -> PathBuf {
    std::env::var_os("VOICE_INPUT_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".config/voice-input/config.toml"))
}

impl Config {
    pub fn validate(&self) -> anyhow::Result<()> {
        let engine = self.engine.trim().to_ascii_lowercase();
        if !matches!(
            engine.as_str(),
            "" | "sensevoice" | "sense_voice" | "whisper" | "funasr_nano" | "funasr-nano" | "funasr" | "qwen3_asr" | "qwen3-asr" | "qwen3"
        ) {
            anyhow::bail!(
                "配置错误 engine='{}'（可选 sensevoice / whisper / funasr_nano / qwen3_asr）",
                self.engine
            );
        }
        let gm = self.gate_mode.trim().to_ascii_lowercase();
        if !matches!(gm.as_str(), "adaptive" | "legacy") {
            anyhow::bail!("配置错误 gate_mode='{}'（可选 adaptive / legacy）", self.gate_mode);
        }
        let enh = self.enhance.trim().to_ascii_lowercase();
        if !matches!(enh.as_str(), "off" | "auto" | "voxlock") {
            anyhow::bail!("配置错误 enhance='{}'（可选 off / auto / voxlock）", self.enhance);
        }
        if let Some(t) = self.threshold {
            if !(0.30..=0.90).contains(&t) {
                anyhow::bail!("配置错误 threshold={}（应在 0.30–0.90）", t);
            }
        }
        Ok(())
    }
}

impl Config {
    pub fn load() -> anyhow::Result<Config> {
        let path = config_path();
        if !path.exists() {
            return Ok(Config::default());
        }
        let s = std::fs::read_to_string(&path)?;
        Ok(toml::from_str(&s)?)
    }

    pub fn data_dir(&self) -> PathBuf {
        if let Some(d) = &self.data_dir {
            if !d.is_empty() {
                return PathBuf::from(d);
            }
        }
        home_dir().join(".local/share/voice-input")
    }

    pub fn models_dir(&self) -> PathBuf {
        if let Some(d) = &self.models_dir {
            if !d.is_empty() {
                return PathBuf::from(d);
            }
        }
        self.data_dir().join("models")
    }

    pub fn voiceprint_path(&self) -> PathBuf {
        self.data_dir().join("voiceprint.json")
    }

    pub fn enroll_wav_path(&self) -> PathBuf {
        self.data_dir().join("enroll.wav")
    }

    pub fn remote_atvv_script(&self) -> PathBuf {
        if let Some(p) = &self.remote_atvv_script {
            if !p.is_empty() {
                return expand_home(p);
            }
        }
        home_dir().join(".local/bin/voice-input-atvv-bridge.py")
    }

    pub fn llm_bin(&self) -> PathBuf {
        if let Some(p) = &self.llm_bin {
            if !p.is_empty() {
                return expand_home(p);
            }
        }
        home_dir().join(".local/bin/llama-server")
    }

    pub fn llm_model(&self) -> PathBuf {
        if let Some(p) = &self.llm_model_path {
            if !p.is_empty() {
                return expand_home(p);
            }
        }
        self.data_dir()
            .join("models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    }

    pub fn llm_hotwords_path(&self) -> PathBuf {
        if let Some(p) = &self.llm_hotwords_file {
            if !p.is_empty() {
                return expand_home(p);
            }
        }
        home_dir().join(".config/voice-input/hotwords.txt")
    }

    pub fn ensure_data_dir(&self) -> anyhow::Result<PathBuf> {
        let d = self.data_dir();
        std::fs::create_dir_all(&d)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o700));
        }
        Ok(d)
    }
}

pub fn write_default_config_if_missing(cfg: &Config) -> anyhow::Result<()> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if !path.exists() {
        let s = toml::to_string_pretty(cfg)?;
        std::fs::write(&path, s)?;
    }
    Ok(())
}

pub fn expand_home(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        home_dir().join(rest)
    } else if p == "~" {
        home_dir()
    } else {
        PathBuf::from(p)
    }
}

pub fn path_display(p: &Path) -> String {
    p.to_string_lossy().to_string()
}
