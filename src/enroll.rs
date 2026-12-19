use crate::profile::{l2_normalize, cosine, VoiceProfile};
use crate::speech::{SpeechEngine, SR};
use anyhow::{anyhow, Result};
use std::time::UNIX_EPOCH;

pub struct EnrollReport {
    pub vad_segments: usize,
    pub embeddings_total: usize,
    pub embeddings_kept: usize,
    pub speech_secs: f32,
    pub consistency_mean: f32,
    pub similarity_pairs: Vec<f32>,
}

/// Build a voiceprint from enrollment audio:
/// VAD -> per-segment CAM++ embeddings -> outlier rejection -> normalized centroid.
pub fn enroll_from_samples(
    engine: &SpeechEngine,
    samples: &[f32],
    threshold: f32,
) -> Result<(VoiceProfile, Vec<f32>, EnrollReport)> {
    let vad_segments = engine.vad_segments(samples)?;
    let segments: Vec<Vec<f32>> = vad_segments.into_iter().map(|v| v.samples).collect();
    let speech_secs: f32 = segments.iter().map(|s| s.len() as f32 / SR as f32).sum();
    if speech_secs < 1.0 {
        return Err(anyhow!(
            "有效语音仅 {:.1}s，太短。请按提示朗读 10-15 秒后再注册。",
            speech_secs
        ));
    }

    let mut embs: Vec<Vec<f32>> = Vec::new();
    let mut speech_parts: Vec<Vec<f32>> = Vec::new();

    for seg in &segments {
        let dur = seg.len() as f32 / SR as f32;
        if dur < 0.5 {
            continue;
        }
        speech_parts.push(seg.clone());
        if dur <= 6.0 {
            if let Some(e) = engine.embed(seg) {
                embs.push(e);
            }
        } else {
            // Split long monologues into ~3s chunks to obtain several embeddings.
            let chunk = (3.0 * SR as f32) as usize;
            let mut pos = 0usize;
            while pos + (0.8 * SR as f32) as usize <= seg.len() {
                let end = (pos + chunk).min(seg.len());
                if let Some(e) = engine.embed(&seg[pos..end]) {
                    embs.push(e);
                }
                if end == seg.len() {
                    break;
                }
                pos = end;
            }
        }
    }

    if embs.is_empty() {
        return Err(anyhow!(
            "没有提取到有效声纹（有效语音 {:.1}s 偏短或未检测到说话）。请离麦克风近一些、持续说 10 秒以上。",
            speech_secs
        ));
    }
    let total = embs.len();

    // Drop inconsistent outliers (e.g. a colleague or noise sneaking in).
    let mut kept = embs;
    while kept.len() > 1 {
        let mut centroid = mean_embedding(&kept);
        l2_normalize(&mut centroid);
        let sims: Vec<f32> = kept.iter().map(|e| cosine(&centroid, e)).collect();
        let (worst_idx, worst) = sims
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, s)| (i, *s))
            .unwrap();
        if worst < 0.45 {
            kept.remove(worst_idx);
        } else {
            break;
        }
    }

    let mut centroid = mean_embedding(&kept);
    l2_normalize(&mut centroid);
    let consistency_mean = kept.iter().map(|e| cosine(&centroid, e)).sum::<f32>() / kept.len() as f32;

    let mut pairs = Vec::new();
    for i in 0..kept.len() {
        for j in (i + 1)..kept.len() {
            pairs.push(cosine(&kept[i], &kept[j]));
        }
    }

    let profile = VoiceProfile {
        version: 1,
        model: "campplus".into(),
        dim: centroid.len(),
        centroid,
        embeddings: kept.clone(),
        threshold: threshold.clamp(0.30, 0.90),
        samples: kept.len(),
        speech_secs,
        created_at: std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    };

    // Build enrollment audio for VoxLock (speech only, 0.25s gaps, cap 30s, pad to >=3.2s).
    let mut enroll_audio: Vec<f32> = Vec::new();
    let gap = vec![0.0f32; (0.25 * SR as f32) as usize];
    let cap = (30.0 * SR as f32) as usize;
    for part in speech_parts {
        if enroll_audio.len() >= cap {
            break;
        }
        let remain = cap - enroll_audio.len();
        let take = part.len().min(remain);
        enroll_audio.extend_from_slice(&part[..take]);
        if enroll_audio.len() + gap.len() <= cap {
            enroll_audio.extend_from_slice(&gap);
        }
    }
    let min_len = (3.2 * SR as f32) as usize;
    if enroll_audio.len() < min_len {
        enroll_audio.resize(min_len, 0.0);
    }

    let report = EnrollReport {
        vad_segments: segments.len(),
        embeddings_total: total,
        embeddings_kept: kept.len(),
        speech_secs,
        consistency_mean,
        similarity_pairs: pairs,
    };
    Ok((profile, enroll_audio, report))
}

fn mean_embedding(embs: &[Vec<f32>]) -> Vec<f32> {
    let dim = embs[0].len();
    let mut sum = vec![0.0f32; dim];
    for e in embs {
        for (i, v) in e.iter().enumerate() {
            sum[i] += v;
        }
    }
    let n = embs.len() as f32;
    for v in sum.iter_mut() {
        *v /= n;
    }
    sum
}
