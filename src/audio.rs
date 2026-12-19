use anyhow::{anyhow, bail, Context, Result};
use sherpa_onnx::LinearResampler;
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

pub const SR: i32 = 16000;

/// Read a WAV file (any common PCM/float format) into mono 16 kHz f32 samples.
pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("无法打开 WAV: {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let mut interleaved: Vec<f32> = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                interleaved.push(s?);
            }
        }
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            let scale = if bits <= 16 {
                1.0 / (1i32 << (bits - 1)) as f32
            } else {
                1.0 / 2147483648.0f32
            };
            for s in reader.samples::<i32>() {
                interleaved.push(s? as f32 * scale);
            }
        }
    }
    if interleaved.is_empty() {
        return Ok(Vec::new());
    }
    // Downmix to mono.
    let mono: Vec<f32> = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks(channels)
            .map(|c| c.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    if spec.sample_rate as i32 == SR {
        return Ok(mono);
    }
    let resampler = LinearResampler::create(spec.sample_rate as i32, SR)
        .ok_or_else(|| anyhow!("无法创建重采样器 {} -> {}", spec.sample_rate, SR))?;
    Ok(resampler.resample(&mono, true))
}

pub fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SR as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        writer.write_sample(v)?;
    }
    writer.finalize()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

struct Shared {
    buf: Mutex<Vec<f32>>,
    cv: Condvar,
}

/// In-process recording front-end using `parecord` (PipeWire/Pulse native, 16k mono).
/// The child streams raw s16le PCM over stdout into a shared f32 buffer with no temp files.
pub struct Recorder {
    child: Child,
    pid: i32,
    shared: Arc<Shared>,
    reader: Option<JoinHandle<()>>,
    pub started_at: Instant,
    stderr_handle: Option<thread::JoinHandle<String>>,
}

impl Recorder {
    pub fn start(source: Option<&str>) -> Result<Recorder> {
        let mut cmd = Command::new("parecord");
        cmd.args([
            "--raw",
            "--format=s16le",
            "--rate=16000",
            "--channels=1",
            "--latency-msec=20",
        ]);
        if let Some(s) = source {
            if !s.is_empty() {
                cmd.arg("--device").arg(s);
            }
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().context("无法启动 parecord（请确认已安装 pulseaudio-utils）")?;
        let pid = child.id() as i32;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("parecord stdout 不可用"))?;
        if let Some(err) = child.stderr.take() {
            let handle = thread::spawn(move || {
                let mut s = String::new();
                let mut f = err;
                let _ = f.read_to_string(&mut s);
                s
            });
            let stderr_handle = Some(handle);
            return Ok(Self::build(child, pid, stdout, stderr_handle));
        }
        Ok(Self::build(child, pid, stdout, None))
    }

    fn build(
        child: Child,
        pid: i32,
        mut stdout: std::process::ChildStdout,
        stderr_handle: Option<thread::JoinHandle<String>>,
    ) -> Recorder {
        let shared = Arc::new(Shared {
            buf: Mutex::new(Vec::new()),
            cv: Condvar::new(),
        });
        let sh = Arc::clone(&shared);
        let reader = thread::spawn(move || {
            let mut raw = [0u8; 8192];
            let mut carry: Option<u8> = None;
            loop {
                match stdout.read(&mut raw) {
                    Ok(0) => break,
                    Ok(n) => {
                        let mut samples: Vec<f32> = Vec::with_capacity(n / 2 + 1);
                        let mut i = 0;
                        if let Some(c) = carry.take() {
                            let s = i16::from_le_bytes([c, raw[0]]) as f32 / 32768.0;
                            samples.push(s);
                            i = 1;
                        }
                        while i + 1 < n {
                            let s = i16::from_le_bytes([raw[i], raw[i + 1]]) as f32 / 32768.0;
                            samples.push(s);
                            i += 2;
                        }
                        if i < n {
                            carry = Some(raw[i]);
                        }
                        if !samples.is_empty() {
                            if let Ok(mut b) = sh.buf.lock() {
                                b.extend_from_slice(&samples);
                                sh.cv.notify_all();
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Recorder {
            child,
            pid,
            shared,
            reader: Some(reader),
            started_at: Instant::now(),
            stderr_handle,
        }
    }

    pub fn len(&self) -> usize {
        self.shared.buf.lock().map(|b| b.len()).unwrap_or(0)
    }


    /// RMS of samples in [start, end). Returns 0 if range invalid.
    pub fn rms_between(&self, start: usize, end: usize) -> f32 {
        let b = match self.shared.buf.lock() {
            Ok(b) => b,
            Err(_) => return 0.0,
        };
        let end = end.min(b.len());
        if start >= end {
            return 0.0;
        }
        let slice = &b[start..end];
        let sum: f32 = slice.iter().map(|x| x * x).sum();
        (sum / slice.len() as f32).sqrt()
    }

    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Stop recording and return captured samples. Safe to call once.
    pub fn stop(mut self) -> Result<Vec<f32>> {
        self.stop_inner();
        let samples = self
            .shared
            .buf
            .lock()
            .map(|b| b.clone())
            .unwrap_or_default();
        Ok(samples)
    }

    fn stop_inner(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            unsafe {
                libc::kill(self.pid, libc::SIGTERM);
            }
        }
        let _ = self.child.wait();
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
        if let Some(h) = self.stderr_handle.take() {
            if let Ok(err) = h.join() {
                let t = err.trim();
                if !t.is_empty() {
                    crate::vlog!("parecord stderr: {}", t);
                }
            }
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Bring up the microphone with the configured source and record for a fixed duration.
pub fn record_for(source: Option<&str>, secs: f32) -> Result<Vec<f32>> {
    let rec = Recorder::start(source)?;
    let deadline = Instant::now() + std::time::Duration::from_secs_f32(secs);
    loop {
        if Instant::now() >= deadline {
            break;
        }
        thread::sleep(std::time::Duration::from_millis(30));
    }
    rec.stop()
}

pub fn copy_to_clipboard(text: &str) -> Result<()> {
    use std::io::Write;
    let mut child = Command::new("xclip")
        .args(["-selection", "clipboard"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("无法启动 xclip")?;
    {
        let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("xclip stdin 不可用"))?;
        stdin.write_all(text.as_bytes())?;
    }
    let status = child.wait()?;
    if !status.success() {
        bail!("xclip 写入剪贴板失败: {}", status);
    }
    Ok(())
}

pub fn paste_text(text: &str) -> Result<()> {
    copy_to_clipboard(text)?;
    // Give xclip's forked selection owner a moment to claim CLIPBOARD.
    thread::sleep(std::time::Duration::from_millis(30));
    let status = Command::new("xdotool")
        .args(["key", "--clearmodifiers", "ctrl+v"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("无法启动 xdotool")?;
    if !status.success() {
        bail!("xdotool ctrl+v 失败: {}", status);
    }
    Ok(())
}

pub fn notify(enabled: bool, body: &str) {
    if !enabled {
        return;
    }
    let body = body.to_string();
    thread::spawn(move || {
        let _ = Command::new("notify-send")
            .args(["-t", "2000", "-a", "voice-input", "语音输入", &body])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    });
}
