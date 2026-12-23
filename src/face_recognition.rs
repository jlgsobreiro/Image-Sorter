//! Comparação facial biométrica local conservadora usando SFace + YuNet via ONNX Runtime (`ort`).
//! Suporta embeddings persistidos em SQLite (`known_people.embedding` e `face_detections.embedding`)
//! com múltiplas referências por pessoa, além de cache em memória por assinatura de arquivo.

use crate::db::KnownPerson;
use crate::face_cropper::{resolve_model_path, verify_file_sha256, FaceDetection, YuNetDetector};
use crate::image_utils::blob_to_embedding;
use anyhow::{anyhow, bail, Context, Result};
use image::imageops::FilterType;
use image::{DynamicImage, Rgb, RgbImage};
use log::warn;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

pub const SFACE_FILENAME: &str = "face_recognition_sface_2021dec.onnx";
pub const SFACE_SHA256: &str = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79";
const SFACE_INPUT_SIZE: usize = 112;

/// Coordenadas canônicas de 5 pontos do template ArcFace/SFace (112x112).
const SFACE_REF_LANDMARKS: [(f64, f64); 5] = [
    (38.2946, 51.6963), // olho direito da pessoa (esquerda do observador)
    (73.5318, 51.5014), // olho esquerdo da pessoa (direita do observador)
    (56.0252, 71.7366), // ponta do nariz
    (41.5493, 92.3655), // canto direito da boca (esquerda do observador)
    (70.7299, 92.2041), // canto esquerdo da boca (direita do observador)
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileSignature {
    len: u64,
    mtime_nanos: u128,
    #[cfg(unix)]
    ino: u64,
}

impl FileSignature {
    fn from_path(path: &Path) -> Option<Self> {
        let meta = fs::metadata(path).ok()?;
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Some(Self {
            len: meta.len(),
            mtime_nanos,
            #[cfg(unix)]
            ino: std::os::unix::fs::MetadataExt::ino(&meta),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchResult {
    pub person_label: Option<String>,
    /// `"matched"`, `"new"`, `"ambiguous"` ou `"low_quality"`.
    pub status: String,
    pub score: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct MatchWithEmbedding {
    pub match_result: MatchResult,
    pub embedding: Option<[f64; 128]>,
}

struct MatcherInner {
    recognizer: Option<Session>,
    cache: HashMap<PathBuf, (Option<FileSignature>, Option<[f64; 128]>)>,
}

/// Comparador facial local baseado em vetores SFace de 128 dimensões (similaridade cosseno).
pub struct FaceIdentityMatcher {
    pub threshold: f64,
    pub margin: f64,
    inner: Mutex<MatcherInner>,
}

impl FaceIdentityMatcher {
    pub fn new(threshold: f64, margin: f64) -> Result<Self> {
        if !threshold.is_finite() || !(-1.0..=1.0).contains(&threshold) {
            bail!("threshold deve estar entre -1 e 1.");
        }
        if !margin.is_finite() || !(0.0..=2.0).contains(&margin) {
            bail!("margin deve estar entre 0 e 2.");
        }
        Ok(Self {
            threshold,
            margin,
            inner: Mutex::new(MatcherInner {
                recognizer: None,
                cache: HashMap::new(),
            }),
        })
    }

    pub fn default_conservative() -> Result<Self> {
        Self::new(0.5, 0.1)
    }

    fn ensure_loaded(inner: &mut MatcherInner) -> Result<()> {
        if inner.recognizer.is_some() {
            return Ok(());
        }
        let _ = YuNetDetector::global()?;
        let sface_path = resolve_model_path(SFACE_FILENAME);
        verify_file_sha256(&sface_path, SFACE_SHA256, "SFace")?;
        let env = crate::face_cropper::ort_environment()?;
        let session = Session::builder(env)
            .context("Falha ao criar SessionBuilder do ONNX Runtime para SFace")?
            .commit_from_file(&sface_path)
            .with_context(|| format!("Falha ao carregar modelo SFace: {}", sface_path.display()))?;
        inner.recognizer = Some(session);
        Ok(())
    }

    fn validate_face_geometry(face: &FaceDetection, width: u32, height: u32, scale: f32) -> bool {
        let vals_finite = face.x.is_finite()
            && face.y.is_finite()
            && face.w.is_finite()
            && face.h.is_finite()
            && face.score.is_finite()
            && face
                .landmarks
                .iter()
                .all(|(lx, ly)| lx.is_finite() && ly.is_finite());
        if !vals_finite {
            return false;
        }
        let wf = width as f32;
        let hf = height as f32;
        if face.score < 0.80 || face.w.min(face.h) < 32.0 * scale {
            return false;
        }
        if (face.x + face.w).min(wf) - face.x.max(0.0) < 32.0 * scale {
            return false;
        }
        if (face.y + face.h).min(hf) - face.y.max(0.0) < 32.0 * scale {
            return false;
        }
        let x_min = face.x.max(0.0);
        let y_min = face.y.max(0.0);
        let x_max = (face.x + face.w).min(wf);
        let y_max = (face.y + face.h).min(hf);
        for &(lx, ly) in &face.landmarks {
            if lx < x_min || lx >= x_max || ly < y_min || ly >= y_max {
                return false;
            }
        }
        let l = &face.landmarks;
        let eye_dx = l[1].0 - l[0].0;
        let eye_dy = l[1].1 - l[0].1;
        let mouth_dx = l[4].0 - l[3].0;
        let mouth_dy = l[4].1 - l[3].1;
        if (eye_dx * eye_dx + eye_dy * eye_dy).sqrt() < 0.08 * face.w {
            return false;
        }
        if (mouth_dx * mouth_dx + mouth_dy * mouth_dy).sqrt() < 0.08 * face.w {
            return false;
        }
        let eyes_y = (l[0].1 + l[1].1) * 0.5;
        let mouth_y = (l[3].1 + l[4].1) * 0.5;
        mouth_y - eyes_y >= 0.08 * face.h && eyes_y < l[2].1 && l[2].1 < mouth_y
    }

    fn compute_embedding(recognizer: &mut Session, crop: &DynamicImage) -> Result<Option<[f64; 128]>> {
        if crop.width().min(crop.height()) < 32 {
            return Ok(None);
        }
        let mut rgb = crop.to_rgb8();
        let (orig_w, orig_h) = rgb.dimensions();
        let scale = (1280.0 / orig_w.max(orig_h) as f32).min(1.0);
        if scale < 1.0 {
            let nw = (orig_w as f32 * scale).round() as u32;
            let nh = (orig_h as f32 * scale).round() as u32;
            rgb = DynamicImage::ImageRgb8(rgb)
                .resize_exact(nw, nh, FilterType::Triangle)
                .to_rgb8();
        }
        let (w, h) = rgb.dimensions();
        if w.min(h) < 24 {
            return Ok(None);
        }

        let detector = YuNetDetector::global()?;
        let mut chosen: Option<(FaceDetection, RgbImage)> = None;

        let dets = detector.detect_faces(&DynamicImage::ImageRgb8(rgb.clone()), 0.85, 0.3, (16, 16))?;
        if dets.len() == 1 && Self::validate_face_geometry(&dets[0], w, h, scale) {
            chosen = Some((dets.into_iter().next().unwrap(), rgb.clone()));
        }

        if chosen.is_none() && w.min(h) >= 32 {
            let pad_x = ((w as f32 * 0.25) as u32).max(16);
            let pad_y = ((h as f32 * 0.25) as u32).max(16);
            let padded = pad_reflect_101(&rgb, pad_x, pad_y);
            let (pw, ph) = padded.dimensions();
            let pdets =
                detector.detect_faces(&DynamicImage::ImageRgb8(padded.clone()), 0.85, 0.3, (16, 16))?;
            if pdets.len() == 1 && Self::validate_face_geometry(&pdets[0], pw, ph, scale) {
                chosen = Some((pdets.into_iter().next().unwrap(), padded));
            }
        }

        let Some((face, source_rgb)) = chosen else {
            return Ok(None);
        };

        let Some(aligned) = align_face_112(&source_rgb, &face.landmarks) else {
            return Ok(None);
        };

        let plane = SFACE_INPUT_SIZE * SFACE_INPUT_SIZE;
        let mut input = vec![0.0f32; 3 * plane];
        for y in 0..SFACE_INPUT_SIZE {
            for x in 0..SFACE_INPUT_SIZE {
                let p = aligned.get_pixel(x as u32, y as u32);
                let idx = y * SFACE_INPUT_SIZE + x;
                input[idx] = p[0] as f32;
                input[plane + idx] = p[1] as f32;
                input[2 * plane + idx] = p[2] as f32;
            }
        }

        let input_tensor = Tensor::from_array(([1usize, 3, SFACE_INPUT_SIZE, SFACE_INPUT_SIZE], input))
            .context("Falha ao criar tensor de entrada do SFace")?;
        let outputs = recognizer
            .run(ort::inputs!["data" => input_tensor])
            .context("Falha na inferência local SFace via ONNX Runtime")?;
        let (_, feat_data) = outputs["fc1"].try_extract_tensor::<f32>()?;
        if feat_data.len() != 128 || !feat_data.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }

        let mut vec = [0.0f64; 128];
        let mut norm_sq = 0.0f64;
        for (i, &v) in feat_data.iter().enumerate() {
            let f = v as f64;
            vec[i] = f;
            norm_sq += f * f;
        }
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            return Ok(None);
        }
        for v in &mut vec {
            *v /= norm;
        }
        Ok(Some(vec))
    }

    fn reference_embedding_from_file(
        inner: &mut MatcherInner,
        face_crop_path: Option<&str>,
    ) -> Result<Option<[f64; 128]>> {
        let Some(raw) = face_crop_path.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        let path = Path::new(raw)
            .canonicalize()
            .unwrap_or_else(|_| PathBuf::from(raw));
        let sig = FileSignature::from_path(&path);
        if let Some((cached_sig, cached_emb)) = inner.cache.get(&path) {
            if cached_sig == &sig {
                return Ok(*cached_emb);
            }
        }

        let mut embedding = None;
        if sig.is_some() {
            match crate::image_utils::open_image_oriented(&path) {
                Ok(img) => {
                    if let Some(ref mut rec) = inner.recognizer {
                        embedding = Self::compute_embedding(rec, &img)?;
                    }
                }
                Err(e) => {
                    warn!("Referência facial ilegível '{}': {e}", path.display());
                }
            }
        }
        if embedding.is_none() {
            warn!(
                "Referência facial ignorada (ausente, ilegível ou sem um rosto bom): {}",
                path.display()
            );
        }
        inner.cache.insert(path, (sig, embedding));
        Ok(embedding)
    }

    /// Calcula e retorna o embedding 128-D L2-normalizado de um recorte facial.
    pub fn compute_crop_embedding(&self, crop: &DynamicImage) -> Result<Option<[f64; 128]>> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("Lock do FaceIdentityMatcher envenenado"))?;
        Self::ensure_loaded(&mut inner)?;
        match inner.recognizer.as_mut() {
            Some(rec) => Self::compute_embedding(rec, crop),
            None => bail!("Modelo SFace não carregado"),
        }
    }

    /// Compara um recorte facial contra pessoas conhecidas (priorizando embeddings persistidos
    /// no SQLite e suportando múltiplas referências por pessoa).
    pub fn match_crop_with_refs(
        &self,
        crop: &DynamicImage,
        known_people: &[KnownPerson],
        persisted_refs: &HashMap<String, Vec<[f64; 128]>>,
        excluded_labels: &[String],
    ) -> Result<MatchWithEmbedding> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("Lock do FaceIdentityMatcher envenenado"))?;
        Self::ensure_loaded(&mut inner)?;

        let emb = match inner.recognizer.as_mut() {
            Some(rec) => Self::compute_embedding(rec, crop)?,
            None => bail!("Modelo SFace não carregado"),
        };

        let Some(embedding) = emb else {
            return Ok(MatchWithEmbedding {
                match_result: MatchResult {
                    person_label: None,
                    status: "low_quality".to_string(),
                    score: None,
                },
                embedding: None,
            });
        };

        let mut scores: HashMap<String, f64> = HashMap::new();

        // 1. Embeddings persistidos (múltiplos ângulos/recortes por pessoa)
        for (label, emb_list) in persisted_refs {
            for ref_emb in emb_list {
                let s = cosine_dot(&embedding, ref_emb);
                let entry = scores.entry(label.clone()).or_insert(-1.0);
                if s > *entry {
                    *entry = s;
                }
            }
        }

        // 2. Complementa com pessoas conhecidas (BLOB em `known_people` ou arquivo `face_crop_path`)
        for person in known_people {
            let label = person.person_label.trim();
            if label.is_empty() {
                continue;
            }
            if let Some(ref blob) = person.embedding {
                if let Some(ref_emb) = blob_to_embedding(blob) {
                    let s = cosine_dot(&embedding, &ref_emb);
                    let entry = scores.entry(label.to_string()).or_insert(-1.0);
                    if s > *entry {
                        *entry = s;
                    }
                    continue;
                }
            }
            if persisted_refs.contains_key(label) {
                continue;
            }
            if let Some(ref_emb) =
                Self::reference_embedding_from_file(&mut inner, person.face_crop_path.as_deref())?
            {
                let s = cosine_dot(&embedding, &ref_emb);
                let entry = scores.entry(label.to_string()).or_insert(-1.0);
                if s > *entry {
                    *entry = s;
                }
            }
        }

        let match_result = if scores.is_empty() {
            MatchResult {
                person_label: None,
                status: "new".to_string(),
                score: None,
            }
        } else {
            let mut ranked: Vec<(String, f64)> = scores.into_iter().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

            let excluded: HashSet<&str> = excluded_labels.iter().map(|s| s.as_str()).collect();
            let (best_label, best_score) = &ranked[0];

            let status = if excluded.contains(best_label.as_str()) {
                "ambiguous"
            } else if *best_score < self.threshold {
                "new"
            } else if ranked.len() > 1
                && (*best_score == ranked[1].1 || *best_score - ranked[1].1 < self.margin)
            {
                "ambiguous"
            } else {
                "matched"
            };

            MatchResult {
                person_label: if status == "matched" {
                    Some(best_label.clone())
                } else {
                    None
                },
                status: status.to_string(),
                score: Some(*best_score),
            }
        };

        Ok(MatchWithEmbedding {
            match_result,
            embedding: Some(embedding),
        })
    }

    /// Compatibilidade direta: compara um recorte usando `known_people` (embedding BLOB ou `face_crop_path`).
    pub fn match_crop(
        &self,
        crop: &DynamicImage,
        known_people: &[KnownPerson],
        excluded_labels: &[String],
    ) -> Result<MatchResult> {
        let empty = HashMap::new();
        Ok(self
            .match_crop_with_refs(crop, known_people, &empty, excluded_labels)?
            .match_result)
    }

    /// Retorna a similaridade cosseno entre duas pessoas (usando BLOB persistido quando disponível).
    pub fn compare_people(&self, first: &KnownPerson, second: &KnownPerson) -> Result<Option<f64>> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("Lock do FaceIdentityMatcher envenenado"))?;

        let mut get_emb = |p: &KnownPerson| -> Result<Option<[f64; 128]>> {
            if let Some(ref blob) = p.embedding {
                if let Some(e) = blob_to_embedding(blob) {
                    return Ok(Some(e));
                }
            }
            Self::ensure_loaded(&mut inner)?;
            Self::reference_embedding_from_file(&mut inner, p.face_crop_path.as_deref())
        };

        let e1 = get_emb(first)?;
        let e2 = get_emb(second)?;
        Ok(match (e1, e2) {
            (Some(a), Some(b)) => Some(cosine_dot(&a, &b)),
            _ => None,
        })
    }
}

pub fn cosine_dot(a: &[f64; 128], b: &[f64; 128]) -> f64 {
    let mut dot = 0.0f64;
    for i in 0..128 {
        dot += a[i] * b[i];
    }
    dot.clamp(-1.0, 1.0)
}

fn reflect_101(idx: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let mut m = idx.rem_euclid(period);
    if m >= len {
        m = period - m;
    }
    m as usize
}

fn pad_reflect_101(src: &RgbImage, pad_x: u32, pad_y: u32) -> RgbImage {
    let (w, h) = src.dimensions();
    let nw = w + 2 * pad_x;
    let nh = h + 2 * pad_y;
    let mut dst = RgbImage::new(nw, nh);
    for y in 0..nh {
        let sy = reflect_101(y as isize - pad_y as isize, h as isize) as u32;
        for x in 0..nw {
            let sx = reflect_101(x as isize - pad_x as isize, w as isize) as u32;
            dst.put_pixel(x, y, *src.get_pixel(sx, sy));
        }
    }
    dst
}

/// Alinhamento facial 112x112 por transformação de similaridade 2D fechada (Umeyama sem reflexão).
pub fn align_face_112(src: &RgbImage, landmarks: &[(f32, f32); 5]) -> Option<RgbImage> {
    let mut px = 0.0f64;
    let mut py = 0.0f64;
    let mut qx = 0.0f64;
    let mut qy = 0.0f64;
    for i in 0..5 {
        px += landmarks[i].0 as f64;
        py += landmarks[i].1 as f64;
        qx += SFACE_REF_LANDMARKS[i].0;
        qy += SFACE_REF_LANDMARKS[i].1;
    }
    px /= 5.0;
    py /= 5.0;
    qx /= 5.0;
    qy /= 5.0;

    let mut denom = 0.0f64;
    let mut num_a = 0.0f64;
    let mut num_b = 0.0f64;
    for i in 0..5 {
        let dx = landmarks[i].0 as f64 - px;
        let dy = landmarks[i].1 as f64 - py;
        let rx = SFACE_REF_LANDMARKS[i].0 - qx;
        let ry = SFACE_REF_LANDMARKS[i].1 - qy;
        denom += dx * dx + dy * dy;
        num_a += dx * rx + dy * ry;
        num_b += dx * ry - dy * rx;
    }
    if denom <= 1e-9 {
        return None;
    }
    let a = num_a / denom;
    let b = num_b / denom;
    let tx = qx - (a * px - b * py);
    let ty = qy - (b * px + a * py);
    let s2 = a * a + b * b;
    if !s2.is_finite() || s2 <= 1e-9 {
        return None;
    }

    let (sw, sh) = (src.width() as i32, src.height() as i32);
    let mut dst = RgbImage::new(SFACE_INPUT_SIZE as u32, SFACE_INPUT_SIZE as u32);
    for v in 0..SFACE_INPUT_SIZE {
        let dv = v as f64 - ty;
        for u in 0..SFACE_INPUT_SIZE {
            let du = u as f64 - tx;
            let sx = (a * du + b * dv) / s2;
            let sy = (-b * du + a * dv) / s2;

            if sx < -0.5 || sy < -0.5 || sx > (sw - 1) as f64 + 0.5 || sy > (sh - 1) as f64 + 0.5 {
                dst.put_pixel(u as u32, v as u32, Rgb([0, 0, 0]));
                continue;
            }
            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let fx = (sx - x0 as f64).clamp(0.0, 1.0);
            let fy = (sy - y0 as f64).clamp(0.0, 1.0);

            let sample = |cx: i32, cy: i32| -> [f64; 3] {
                let cx = cx.clamp(0, sw - 1) as u32;
                let cy = cy.clamp(0, sh - 1) as u32;
                let p = src.get_pixel(cx, cy);
                [p[0] as f64, p[1] as f64, p[2] as f64]
            };

            let p00 = sample(x0, y0);
            let p10 = sample(x0 + 1, y0);
            let p01 = sample(x0, y0 + 1);
            let p11 = sample(x0 + 1, y0 + 1);

            let mut out = [0u8; 3];
            for c in 0..3 {
                let top = p00[c] * (1.0 - fx) + p10[c] * fx;
                let bot = p01[c] * (1.0 - fx) + p11[c] * fx;
                out[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
            dst.put_pixel(u as u32, v as u32, Rgb(out));
        }
    }
    Some(dst)
}
