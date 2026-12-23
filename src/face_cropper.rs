//! Detecção e recorte facial local via ONNX Runtime (`ort`) usando o modelo YuNet.
//! Substitui o OpenCV `FaceDetectorYN` sem depender de bibliotecas C++ do OpenCV.

use crate::db::{get_known_people, get_person_images, search_images, update_person_face_crop};
use crate::image_classifier::encode_dynamic_image_jpeg_base64;
use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, Rgb, RgbImage};
use log::{debug, error, info, warn};
use ort::session::Session;
use ort::value::Tensor;
use regex::Regex;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub const DEFAULT_CROPS_DIR: &str = "face_crops";
pub const YUNET_FILENAME: &str = "face_detection_yunet_2023mar.onnx";
pub const YUNET_SHA256: &str = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4";
const YUNET_INPUT_SIZE: usize = 640;

#[derive(Debug, Clone)]
pub struct FaceDetection {
    /// Bounding box em pixels `(left, top, right, bottom)` (float para alinhamento preciso).
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    /// 5 pontos fiduciais: olho direito da pessoa, olho esquerdo, nariz, canto direito e esquerdo da boca.
    pub landmarks: [(f32, f32); 5],
    pub score: f32,
}

impl FaceDetection {
    pub fn as_pixel_box(&self, img_w: u32, img_h: u32) -> (u32, u32, u32, u32) {
        let left = self.x.max(0.0).floor() as u32;
        let top = self.y.max(0.0).floor() as u32;
        let right = ((self.x + self.w).ceil() as u32).min(img_w);
        let bottom = ((self.y + self.h).ceil() as u32).min(img_h);
        (left.min(img_w), top.min(img_h), right, bottom)
    }
}

#[derive(Debug, Clone)]
pub struct FaceCrop {
    /// Bounding box expandida com padding `(left, top, right, bottom)`.
    pub bbox: (u32, u32, u32, u32),
    /// Bounding box original do rosto `(left, top, right, bottom)`.
    pub original_face_bbox: (u32, u32, u32, u32),
    pub image: DynamicImage,
    pub base64: String,
    pub image_bytes: Vec<u8>,
    /// Coordenadas `[ymin, xmin, ymax, xmax]` normalizadas entre 0 e 1000.
    pub box_2d_norm: [i32; 4],
    pub person_label: Option<String>,
}

/// Resolve o caminho de um arquivo de modelo em `models/`.
pub fn resolve_model_path(filename: &str) -> PathBuf {
    if let Ok(dir) = std::env::var("IMAGESORTER_MODELS_DIR") {
        let p = PathBuf::from(dir).join(filename);
        if p.is_file() {
            return p;
        }
    }
    let rel = PathBuf::from("models").join(filename);
    if rel.is_file() {
        return rel;
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(dir) = cur {
                let cand = dir.join("models").join(filename);
                if cand.is_file() {
                    return cand;
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    rel
}

/// Verifica a integridade SHA-256 de um arquivo `.onnx`.
pub fn verify_file_sha256(path: &Path, expected_hex: &str, name: &str) -> Result<()> {
    let mut file =
        File::open(path).with_context(|| format!("Modelo {name} ausente ou ilegível: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("Falha ao ler modelo {name}: {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hex::encode(hasher.finalize());
    if digest != expected_hex {
        bail!(
            "Modelo {name} corrompido (SHA-256 inválido em {}): esperado {expected_hex}, obtido {digest}",
            path.display()
        );
    }
    Ok(())
}

/// Motor YuNet singleton thread-safe encapsulando uma sessão `ort::Session`.
pub struct YuNetDetector {
    session: Mutex<Session>,
}

struct PatchTransform {
    scale_x: f32,
    scale_y: f32,
    offset_x: f32,
    offset_y: f32,
}

static GLOBAL_YUNET: OnceLock<Result<YuNetDetector, String>> = OnceLock::new();

static GLOBAL_ORT_ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

/// Retorna o ambiente compartilhado do ONNX Runtime.
pub fn ort_environment() -> Result<&'static ort::environment::Environment> {
    GLOBAL_ORT_ENV
        .get_or_init(|| {
            ort::init()
                .with_name("imagesorter")
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| anyhow!("Falha ao inicializar ambiente ONNX Runtime: {e}"))
}

impl YuNetDetector {
    pub fn load_default() -> Result<Self> {
        let path = resolve_model_path(YUNET_FILENAME);
        Self::load_from_path(&path, Some(YUNET_SHA256))
    }

    pub fn load_from_path(path: &Path, expected_sha256: Option<&str>) -> Result<Self> {
        if let Some(expected) = expected_sha256 {
            verify_file_sha256(path, expected, "YuNet")?;
        }
        let env = ort_environment()?;
        let session = Session::builder(env)
            .context("Falha ao inicializar SessionBuilder do ONNX Runtime")?
            .commit_from_file(path)
            .with_context(|| format!("Falha ao carregar modelo YuNet: {}", path.display()))?;
        info!("Detector facial YuNet carregado via ONNX Runtime (CPU, processamento local).");
        Ok(Self {
            session: Mutex::new(session),
        })
    }

    pub fn global() -> Result<&'static YuNetDetector> {
        GLOBAL_YUNET
            .get_or_init(|| Self::load_default().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }

    /// Executa inferência YuNet sobre um tile já em RGB e mapeia detecções para a imagem de referência.
    fn detect_in_patch(
        &self,
        rgb: &RgbImage,
        score_threshold: f32,
        nms_threshold: f32,
        tf: PatchTransform,
    ) -> Result<Vec<FaceDetection>> {
        let (scale_back_x, scale_back_y, offset_x, offset_y) =
            (tf.scale_x, tf.scale_y, tf.offset_x, tf.offset_y);
        let src_w = rgb.width();
        let src_h = rgb.height();
        let max_side = src_w.max(src_h).max(1) as f32;
        let fit_scale = (YUNET_INPUT_SIZE as f32 / max_side).min(1.0);
        let draw_w = ((src_w as f32 * fit_scale).round() as u32).clamp(1, YUNET_INPUT_SIZE as u32);
        let draw_h = ((src_h as f32 * fit_scale).round() as u32).clamp(1, YUNET_INPUT_SIZE as u32);

        let resized = if draw_w != src_w || draw_h != src_h {
            DynamicImage::ImageRgb8(rgb.clone())
                .resize_exact(draw_w, draw_h, FilterType::Triangle)
                .to_rgb8()
        } else {
            rgb.clone()
        };

        // Tensor BGR planar NCHW [1, 3, 640, 640] com valores float32 em 0..255 e zero-padding à direita/abaixo.
        let plane = YUNET_INPUT_SIZE * YUNET_INPUT_SIZE;
        let mut input = vec![0.0f32; 3 * plane];
        for y in 0..draw_h as usize {
            for x in 0..draw_w as usize {
                let p = resized.get_pixel(x as u32, y as u32);
                let idx = y * YUNET_INPUT_SIZE + x;
                input[idx] = p[2] as f32; // B
                input[plane + idx] = p[1] as f32; // G
                input[2 * plane + idx] = p[0] as f32; // R
            }
        }

        let input_tensor = Tensor::from_array(([1usize, 3, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE], input))
            .context("Falha ao criar tensor de entrada do YuNet")?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow!("Lock da sessão YuNet envenenado"))?;
        let outputs = session
            .run(ort::inputs!["input" => input_tensor])
            .context("Falha na inferência YuNet via ONNX Runtime")?;

        let eff_sx = (src_w as f32 / draw_w as f32) * scale_back_x;
        let eff_sy = (src_h as f32 / draw_h as f32) * scale_back_y;

        let mut candidates = Vec::new();
        for stride in [8usize, 16, 32] {
            let cols = YUNET_INPUT_SIZE / stride;
            let rows = YUNET_INPUT_SIZE / stride;
            let cls_name = format!("cls_{stride}");
            let obj_name = format!("obj_{stride}");
            let bbox_name = format!("bbox_{stride}");
            let kps_name = format!("kps_{stride}");

            let (_, cls_data) = outputs[cls_name.as_str()].try_extract_tensor::<f32>()?;
            let (_, obj_data) = outputs[obj_name.as_str()].try_extract_tensor::<f32>()?;
            let (_, bbox_data) = outputs[bbox_name.as_str()].try_extract_tensor::<f32>()?;
            let (_, kps_data) = outputs[kps_name.as_str()].try_extract_tensor::<f32>()?;

            let stride_f = stride as f32;
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let cls_s = cls_data[idx].clamp(0.0, 1.0);
                    let obj_s = obj_data[idx].clamp(0.0, 1.0);
                    let score = (cls_s * obj_s).sqrt();
                    if !score.is_finite() || score < score_threshold {
                        continue;
                    }

                    let b = idx * 4;
                    let cx = (c as f32 + bbox_data[b]) * stride_f;
                    let cy = (r as f32 + bbox_data[b + 1]) * stride_f;
                    let bw = bbox_data[b + 2].exp() * stride_f;
                    let bh = bbox_data[b + 3].exp() * stride_f;
                    let x = (cx - bw * 0.5) * eff_sx + offset_x;
                    let y = (cy - bh * 0.5) * eff_sy + offset_y;
                    let w = bw * eff_sx;
                    let h = bh * eff_sy;

                    if !(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite())
                        || w <= 0.0
                        || h <= 0.0
                    {
                        continue;
                    }

                    let k = idx * 10;
                    let mut landmarks = [(0.0f32, 0.0f32); 5];
                    for i in 0..5 {
                        let lx = (c as f32 + kps_data[k + i * 2]) * stride_f * eff_sx + offset_x;
                        let ly =
                            (r as f32 + kps_data[k + i * 2 + 1]) * stride_f * eff_sy + offset_y;
                        landmarks[i] = (lx, ly);
                    }

                    candidates.push(FaceDetection {
                        x,
                        y,
                        w,
                        h,
                        landmarks,
                        score,
                    });
                }
            }
        }

        drop(outputs);
        drop(session);

        Ok(nms_detections(candidates, nms_threshold, 5000))
    }

    /// Detecta rostos (com landmarks) em múltiplas escalas / tiles sobrepostos para imagens grandes.
    pub fn detect_faces(
        &self,
        img: &DynamicImage,
        score_threshold: f32,
        nms_threshold: f32,
        min_size: (u32, u32),
    ) -> Result<Vec<FaceDetection>> {
        let rgb = img.to_rgb8();
        let (orig_w, orig_h) = rgb.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Ok(Vec::new());
        }

        // 1. Passagem global (redimensiona se maior que 640px)
        let mut all = self.detect_in_patch(
            &rgb,
            score_threshold,
            nms_threshold,
            PatchTransform {
                scale_x: 1.0,
                scale_y: 1.0,
                offset_x: 0.0,
                offset_y: 0.0,
            },
        )?;

        // 2. Para imagens grandes (>640px), executa tiles sobrepostos (em base máx 1280px)
        // para preservar rostos pequenos com alta precisão.
        if orig_w.max(orig_h) > YUNET_INPUT_SIZE as u32 {
            let max_dim = orig_w.max(orig_h) as f32;
            let work_scale = (1280.0 / max_dim).min(1.0);
            let work_w = ((orig_w as f32 * work_scale).round() as u32).max(1);
            let work_h = ((orig_h as f32 * work_scale).round() as u32).max(1);
            let work_img = if work_scale < 1.0 {
                DynamicImage::ImageRgb8(rgb.clone())
                    .resize_exact(work_w, work_h, FilterType::Triangle)
                    .to_rgb8()
            } else {
                rgb
            };

            let tile = YUNET_INPUT_SIZE as u32;
            let step = 480u32;
            let xs = tile_starts(work_w, tile, step);
            let ys = tile_starts(work_h, tile, step);
            let inv_scale_x = orig_w as f32 / work_w as f32;
            let inv_scale_y = orig_h as f32 / work_h as f32;

            for ty in &ys {
                for tx in &xs {
                    let tw = tile.min(work_w - tx);
                    let th = tile.min(work_h - ty);
                    let patch = image::imageops::crop_imm(&work_img, *tx, *ty, tw, th).to_image();
                    let found = self.detect_in_patch(
                        &patch,
                        score_threshold,
                        nms_threshold,
                        PatchTransform {
                            scale_x: inv_scale_x,
                            scale_y: inv_scale_y,
                            offset_x: *tx as f32 * inv_scale_x,
                            offset_y: *ty as f32 * inv_scale_y,
                        },
                    )?;
                    all.extend(found);
                }
            }
        }

        // Clampa e filtra por tamanho mínimo
        let filtered: Vec<FaceDetection> = all
            .into_iter()
            .filter(|d| {
                let (l, t, r, b) = d.as_pixel_box(orig_w, orig_h);
                r.saturating_sub(l) >= min_size.0 && b.saturating_sub(t) >= min_size.1
            })
            .collect();

        let mut kept = nms_detections(filtered, nms_threshold, 5000);
        kept.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
        Ok(kept)
    }
}

fn tile_starts(total: u32, tile: u32, step: u32) -> Vec<u32> {
    if total <= tile {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut pos = 0u32;
    loop {
        if pos + tile >= total {
            starts.push(total - tile);
            break;
        }
        starts.push(pos);
        pos += step;
    }
    starts
}

pub fn nms_detections(
    mut dets: Vec<FaceDetection>,
    iou_thresh: f32,
    top_k: usize,
) -> Vec<FaceDetection> {
    if dets.is_empty() {
        return dets;
    }
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    dets.truncate(top_k);

    let mut kept: Vec<FaceDetection> = Vec::new();
    for cand in dets {
        let area_c = (cand.w * cand.h).max(0.0);
        let suppressed = kept.iter().any(|k| {
            let x1 = cand.x.max(k.x);
            let y1 = cand.y.max(k.y);
            let x2 = (cand.x + cand.w).min(k.x + k.w);
            let y2 = (cand.y + cand.h).min(k.y + k.h);
            let iw = (x2 - x1).max(0.0);
            let ih = (y2 - y1).max(0.0);
            let inter = iw * ih;
            if inter <= 0.0 {
                return false;
            }
            let union = area_c + (k.w * k.h).max(0.0) - inter;
            let iou = if union > 0.0 { inter / union } else { 0.0 };
            iou > iou_thresh
        });
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

/// Detecta rostos localmente em uma imagem em memória.
pub fn detect_faces_in_image(
    img: &DynamicImage,
    min_size: (u32, u32),
) -> Result<Vec<(u32, u32, u32, u32)>> {
    let detector = YuNetDetector::global()?;
    let dets = detector.detect_faces(img, 0.85, 0.3, min_size)?;
    let (w, h) = (img.width(), img.height());
    let boxes: Vec<(u32, u32, u32, u32)> = dets.into_iter().map(|d| d.as_pixel_box(w, h)).collect();
    info!("YuNet: {} rosto(s) detectado(s).", boxes.len());
    Ok(boxes)
}

/// Detecta rostos localmente a partir do caminho no disco (já aplicando orientação EXIF).
pub fn detect_faces_local(
    path: &Path,
    min_size: (u32, u32),
) -> Result<Vec<(u32, u32, u32, u32)>> {
    if !path.is_file() {
        bail!("Arquivo não encontrado: {}", path.display());
    }
    let img = crate::image_utils::open_image_oriented(path)?;
    detect_faces_in_image(&img, min_size)
}

/// Codifica `DynamicImage` para JPEG Base64 em memória.
pub fn encode_image_to_base64(img: &DynamicImage, quality: u8) -> Result<String> {
    encode_dynamic_image_jpeg_base64(img, u32::MAX, quality, false)
        .ok_or_else(|| anyhow!("Falha ao codificar recorte facial em JPEG Base64."))
}

/// Extrai recortes faciais em memória sem gravar arquivos em disco.
pub fn extract_face_crops_from_image(
    img: &DynamicImage,
    bboxes: Option<&[(u32, u32, u32, u32)]>,
    padding_pct: f32,
    max_dim: u32,
) -> Result<Vec<FaceCrop>> {
    let rgb = img.to_rgb8();
    let (width, height) = rgb.dimensions();
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }

    let boxes = match bboxes {
        Some(b) => b.to_vec(),
        None => detect_faces_in_image(img, (20, 20))?,
    };

    let mut crops = Vec::with_capacity(boxes.len());
    for (left, top, right, bottom) in boxes {
        let box_w = right.saturating_sub(left) as f32;
        let box_h = bottom.saturating_sub(top) as f32;
        let pad_x = (box_w * padding_pct) as u32;
        let pad_y = (box_h * padding_pct) as u32;

        let c_left = left.saturating_sub(pad_x);
        let c_top = top.saturating_sub(pad_y);
        let c_right = (right + pad_x).min(width);
        let c_bottom = (bottom + pad_y).min(height);

        let cw = c_right.saturating_sub(c_left).max(1);
        let ch = c_bottom.saturating_sub(c_top).max(1);
        let sub = image::imageops::crop_imm(&rgb, c_left, c_top, cw, ch).to_image();
        let mut cropped = DynamicImage::ImageRgb8(sub);
        if cropped.width().max(cropped.height()) > max_dim {
            cropped = cropped.resize(max_dim, max_dim, FilterType::Lanczos3);
        }

        let mut buf = Cursor::new(Vec::new());
        let mut enc = JpegEncoder::new_with_quality(&mut buf, 90);
        enc.encode_image(&cropped)?;
        let raw_bytes = buf.into_inner();
        let b64 = BASE64.encode(&raw_bytes);

        let box_2d_norm = [
            ((top as f32 / height as f32) * 1000.0) as i32,
            ((left as f32 / width as f32) * 1000.0) as i32,
            ((bottom as f32 / height as f32) * 1000.0) as i32,
            ((right as f32 / width as f32) * 1000.0) as i32,
        ];

        crops.push(FaceCrop {
            bbox: (c_left, c_top, c_right, c_bottom),
            original_face_bbox: (left, top, right, bottom),
            image: cropped,
            base64: b64,
            image_bytes: raw_bytes,
            box_2d_norm,
            person_label: None,
        });
    }

    Ok(crops)
}

pub fn extract_face_crops_in_memory(
    path: &Path,
    bboxes: Option<&[(u32, u32, u32, u32)]>,
    padding_pct: f32,
    max_dim: u32,
) -> Result<Vec<FaceCrop>> {
    if !path.is_file() {
        bail!("Arquivo não encontrado: {}", path.display());
    }
    let img = crate::image_utils::open_image_oriented(path)?;
    extract_face_crops_from_image(&img, bboxes, padding_pct, max_dim)
}

pub fn extract_face_crops_from_bytes(
    bytes: &[u8],
    bboxes: Option<&[(u32, u32, u32, u32)]>,
    padding_pct: f32,
    max_dim: u32,
) -> Result<Vec<FaceCrop>> {
    let img = image::load_from_memory(bytes)
        .context("Falha ao decodificar bytes de imagem para recorte facial")?;
    extract_face_crops_from_image(&img, bboxes, padding_pct, max_dim)
}

/// Normaliza bounding box de diferentes formatos JSON (`[ymin,xmin,ymax,xmax]` 0..1000, 0..1 ou pixels).
pub fn parse_bounding_box(raw_bbox: &str, img_width: u32, img_height: u32) -> Option<(u32, u32, u32, u32)> {
    let trimmed = raw_bbox.trim();
    if trimmed.is_empty() || img_width == 0 || img_height == 0 {
        return None;
    }

    let coords: [f64; 4] = if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(arr) = val.as_array() {
            if arr.len() < 4 {
                return None;
            }
            [
                arr[0].as_f64()?,
                arr[1].as_f64()?,
                arr[2].as_f64()?,
                arr[3].as_f64()?,
            ]
        } else {
            let obj = val.as_object()?;
            if let Some(arr) = obj.get("box_2d").and_then(|v| v.as_array()) {
                if arr.len() < 4 {
                    return None;
                }
                [
                    arr[0].as_f64()?,
                    arr[1].as_f64()?,
                    arr[2].as_f64()?,
                    arr[3].as_f64()?,
                ]
            } else {
                [
                    obj.get("ymin")?.as_f64()?,
                    obj.get("xmin")?.as_f64()?,
                    obj.get("ymax")?.as_f64()?,
                    obj.get("xmax")?.as_f64()?,
                ]
            }
        }
    } else {
        let re = Regex::new(r"[-+]?\d*\.?\d+").ok()?;
        let nums: Vec<f64> = re
            .find_iter(trimmed)
            .take(4)
            .filter_map(|m| m.as_str().parse::<f64>().ok())
            .collect();
        if nums.len() < 4 {
            return None;
        }
        [nums[0], nums[1], nums[2], nums[3]]
    };

    let [y1, x1, y2, x2] = coords;
    let max_v = y1.max(x1).max(y2).max(x2);
    let (mut top, mut left, mut bottom, mut right) = if max_v > 1.0 && max_v <= 1000.0 {
        (
            ((y1 / 1000.0) * img_height as f64) as i64,
            ((x1 / 1000.0) * img_width as f64) as i64,
            ((y2 / 1000.0) * img_height as f64) as i64,
            ((x2 / 1000.0) * img_width as f64) as i64,
        )
    } else if max_v <= 1.0 {
        (
            (y1 * img_height as f64) as i64,
            (x1 * img_width as f64) as i64,
            (y2 * img_height as f64) as i64,
            (x2 * img_width as f64) as i64,
        )
    } else {
        (y1 as i64, x1 as i64, y2 as i64, x2 as i64)
    };

    if left > right {
        std::mem::swap(&mut left, &mut right);
    }
    if top > bottom {
        std::mem::swap(&mut top, &mut bottom);
    }

    let left = left.clamp(0, (img_width - 1) as i64) as u32;
    let top = top.clamp(0, (img_height - 1) as i64) as u32;
    let right = right.clamp((left + 1) as i64, img_width as i64) as u32;
    let bottom = bottom.clamp((top + 1) as i64, img_height as i64) as u32;
    Some((left, top, right, bottom))
}

pub fn sanitize_person_filename(label: &str) -> String {
    label
        .to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Recorta a região do rosto a partir de uma imagem no disco e salva em `output_path`.
pub fn crop_face(
    image_path: &Path,
    bbox_raw: Option<&str>,
    output_path: Option<&Path>,
    padding_pct: f32,
    fallback_to_center_portrait: bool,
) -> Option<String> {
    if !image_path.is_file() {
        warn!("Imagem não encontrada para recorte: {}", image_path.display());
        return None;
    }
    let img = match crate::image_utils::open_image_oriented(image_path) {
        Ok(i) => i,
        Err(e) => {
            error!(
                "Erro ao gerar recorte facial para {}: {e}",
                image_path.display()
            );
            return None;
        }
    };
    let rgb = img.to_rgb8();
    let (width, height) = rgb.dimensions();

    let mut pixel_box = bbox_raw.and_then(|b| parse_bounding_box(b, width, height));
    if pixel_box.is_none() {
        if let Ok(faces) = detect_faces_in_image(&img, (20, 20)) {
            pixel_box = faces.into_iter().next();
        }
    }
    if pixel_box.is_none() && fallback_to_center_portrait {
        let mut left = (width as f32 * 0.20) as u32;
        let top = (height as f32 * 0.05) as u32;
        let mut right = (width as f32 * 0.80) as u32;
        let bottom = (height as f32 * 0.65) as u32;
        let box_w = right.saturating_sub(left);
        let box_h = bottom.saturating_sub(top);
        if box_w > box_h {
            let mid_x = (left + right) / 2;
            left = mid_x.saturating_sub(box_h / 2);
            right = (mid_x + box_h / 2).min(width);
        }
        pixel_box = Some((left, top, right, bottom));
    }

    let (left, top, right, bottom) = pixel_box?;
    let box_w = right.saturating_sub(left) as f32;
    let box_h = bottom.saturating_sub(top) as f32;
    let pad_x = (box_w * padding_pct) as u32;
    let pad_y = (box_h * padding_pct) as u32;

    let c_left = left.saturating_sub(pad_x);
    let c_top = top.saturating_sub(pad_y);
    let c_right = (right + pad_x).min(width);
    let c_bottom = (bottom + pad_y).min(height);

    let sub = image::imageops::crop_imm(
        &rgb,
        c_left,
        c_top,
        c_right.saturating_sub(c_left).max(1),
        c_bottom.saturating_sub(c_top).max(1),
    )
    .to_image();
    let mut cropped = DynamicImage::ImageRgb8(sub);
    if cropped.width().max(cropped.height()) > 400 {
        cropped = cropped.resize(400, 400, FilterType::Lanczos3);
    }

    let out_path = match output_path {
        Some(p) => p.to_path_buf(),
        None => {
            let _ = fs::create_dir_all(DEFAULT_CROPS_DIR);
            let stem = image_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("img");
            PathBuf::from(DEFAULT_CROPS_DIR).join(format!("face_{stem}_{c_left}_{c_top}.jpg"))
        }
    };

    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let mut file = match File::create(&out_path) {
        Ok(f) => f,
        Err(e) => {
            error!("Erro ao criar arquivo de recorte {}: {e}", out_path.display());
            return None;
        }
    };
    let mut enc = JpegEncoder::new_with_quality(&mut file, 90);
    if let Err(e) = enc.encode_image(&cropped) {
        error!("Erro ao salvar recorte JPEG {}: {e}", out_path.display());
        return None;
    }
    debug!("Recorte facial salvo em: {}", out_path.display());
    Some(out_path.to_string_lossy().to_string())
}

/// Garante que a pessoa indicada possua um recorte facial salvo no disco e registrado no SQLite.
pub fn ensure_face_crop_for_person(
    db_path: &str,
    person_label: &str,
    crops_dir: &str,
) -> Option<String> {
    let people = get_known_people(db_path).ok()?;
    let person = people.iter().find(|p| p.person_label == person_label);
    let db_dir = Path::new(db_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf());

    // 1. Já existe recorte registrado válido
    if let Some(p) = person {
        if let Some(ref crop_path) = p.face_crop_path {
            if Path::new(crop_path).is_file() {
                return Some(crop_path.clone());
            }
            if let Some(ref dir) = db_dir {
                let rel = dir.join(crop_path);
                if rel.is_file() {
                    let s = rel.to_string_lossy().to_string();
                    let _ = update_person_face_crop(db_path, person_label, &s, None);
                    return Some(s);
                }
            }
        }
    }

    // 2. Verifica caminho padrão em face_crops/
    let target_dir = db_dir
        .as_ref()
        .map(|d| d.join("face_crops"))
        .unwrap_or_else(|| PathBuf::from(crops_dir));
    let _ = fs::create_dir_all(&target_dir);
    let safe_label = sanitize_person_filename(person_label);
    let output_crop = target_dir.join(format!("crop_{safe_label}.jpg"));
    let output_crop_abs = std::path::absolute(&output_crop)
        .unwrap_or_else(|_| output_crop.clone())
        .to_string_lossy()
        .to_string();

    if output_crop.is_file() {
        let _ = update_person_face_crop(db_path, person_label, &output_crop_abs, None);
        return Some(output_crop_abs);
    }

    // 3. Localiza imagem de origem
    let mut source_img: Option<PathBuf> = None;
    let resolve_candidate = |cand: &str| -> Option<PathBuf> {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Some(p);
        }
        if let Some(ref dir) = db_dir {
            let rel = dir.join(cand);
            if rel.is_file() {
                return Some(rel);
            }
        }
        None
    };

    if let Some(p) = person {
        if let Some(ref first_path) = p.first_seen_file_path {
            source_img = resolve_candidate(first_path);
        }
    }
    if source_img.is_none() {
        if let Ok(imgs) = get_person_images(db_path, person_label) {
            for img in imgs {
                if let Some(found) = resolve_candidate(&img.file_path) {
                    source_img = Some(found);
                    break;
                }
            }
        }
    }
    if source_img.is_none() {
        if let Ok(res) = search_images(db_path, Some(person_label), None, None, 10) {
            for img in res {
                if let Some(found) = resolve_candidate(&img.file_path) {
                    source_img = Some(found);
                    break;
                }
            }
        }
    }

    let Some(src) = source_img else {
        warn!("Não foi possível encontrar arquivo de imagem para gerar recorte de '{person_label}'.");
        return None;
    };

    let bbox_raw = person.and_then(|p| p.face_bbox.as_deref());
    let saved = crop_face(&src, bbox_raw, Some(&output_crop), 0.25, true)?;
    let _ = update_person_face_crop(db_path, person_label, &saved, bbox_raw);
    Some(saved)
}

/// Desenha retângulos delimitadores verdes ao redor dos rostos detectados.
pub fn draw_face_boxes_on_image(img: &DynamicImage, face_crops: &[FaceCrop]) -> DynamicImage {
    if face_crops.is_empty() {
        return img.clone();
    }
    let mut rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let line_w = (w.min(h) as f32 * 0.006).max(2.0) as u32;
    let color = Rgb([0u8, 255u8, 102u8]);

    for crop in face_crops {
        let (l, t, r, b) = crop.original_face_bbox;
        let l = l.min(w.saturating_sub(1));
        let t = t.min(h.saturating_sub(1));
        let r = r.min(w.saturating_sub(1));
        let b = b.min(h.saturating_sub(1));
        if r <= l || b <= t {
            continue;
        }
        for k in 0..line_w {
            let yt = (t + k).min(h - 1);
            let yb = b.saturating_sub(k);
            for x in l..=r {
                rgb.put_pixel(x, yt, color);
                rgb.put_pixel(x, yb, color);
            }
            let xl = (l + k).min(w - 1);
            let xr = r.saturating_sub(k);
            for y in t..=b {
                rgb.put_pixel(xl, y, color);
                rgb.put_pixel(xr, y, color);
            }
        }
    }
    DynamicImage::ImageRgb8(rgb)
}
