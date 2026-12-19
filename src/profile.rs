use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct VoiceProfile {
    pub version: u32,
    pub model: String,
    pub dim: usize,
    /// L2-normalized centroid of enrolled embeddings.
    pub centroid: Vec<f32>,
    /// L2-normalized embeddings of individual enrollment segments.
    pub embeddings: Vec<Vec<f32>>,
    /// Cosine similarity threshold for accepting a speech segment.
    pub threshold: f32,
    pub samples: usize,
    pub speech_secs: f32,
    pub created_at: u64,
}

pub fn l2_normalize(v: &mut [f32]) -> f32 {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
    norm
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na > 1e-8 && nb > 1e-8 {
        dot / (na * nb)
    } else {
        0.0
    }
}

impl VoiceProfile {
    pub fn score(&self, embedding: &[f32]) -> f32 {
        cosine(&self.centroid, embedding)
    }

}

pub fn load_profile(path: &Path) -> Result<Option<VoiceProfile>> {
    if !path.exists() {
        return Ok(None);
    }
    let s = std::fs::read_to_string(path)
        .with_context(|| format!("读取声纹文件失败: {}", path.display()))?;
    let p: VoiceProfile = serde_json::from_str(&s)
        .with_context(|| format!("解析声纹文件失败: {}", path.display()))?;
    if p.centroid.is_empty() || p.dim != p.centroid.len() {
        return Err(anyhow!("声纹文件损坏（维度不一致）"));
    }
    Ok(Some(p))
}

pub fn save_profile(path: &Path, profile: &VoiceProfile) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let s = serde_json::to_string_pretty(profile)?;
    std::fs::write(path, s)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}
