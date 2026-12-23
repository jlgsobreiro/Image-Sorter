//! Classificador rápido local (heurísticas EXIF, transparência, Sobel, Laplaciano,
//! quantização de cores e densidade de texto) e suporte opcional a VLMs via Ollama,
//! além de exportação exclusiva de fotos reais.

use crate::db::{
    get_image_type_statistics, get_images_for_classification, get_real_photos, init_db,
    update_image_type, update_image_types_batch,
};
use crate::duplicate_finder::unique_target_name;
use crate::image_utils::{open_image_oriented, read_exif_metadata};
use crate::prompt::{open_in_system, prompt_line, select_directory};
use anyhow::Result;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, Rgb, RgbImage};
use log::{debug, error, info, warn};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434";
pub const DEFAULT_MODEL: &str = "llava";
pub const DEFAULT_ENGINE: &str = "fast_local";

pub fn default_ollama_url() -> String {
    std::env::var("OLLAMA_HOST").unwrap_or_else(|_| DEFAULT_OLLAMA_URL.to_string())
}

pub const CLASSIFICATION_PROMPT: &str = r#"Analise minuciosamente a imagem fornecida e classifique-a em EXATAMENTE UMA das 4 categorias a seguir:
1. "photo" -> Fotografia real do mundo real tirada com câmera ou smartphone (ex: pessoas, retratos, viagens, paisagens naturais/urbanas, eventos, animais, comida, objetos reais do cotidiano).
2. "screenshot" -> Captura ou print de tela (ex: tela de computador/celular, conversas de WhatsApp/Telegram, páginas de navegador web, interfaces de aplicativos/janelas de software, código no terminal, jogos).
3. "icon_or_graphic" -> Ícone de aplicativo/software, asset gráfico de interface (botões de UI, setas, badges), logotipo, clipart, ilustração vetorial, avatar, diagrama, banner ou elemento gráfico de programa.
4. "other" -> Documentos escaneados de texto/PDF, memes com texto predominante, papéis de parede abstratos gerados digitalmente ou texturas.

Responda OBRIGATORIAMENTE em formato JSON válido:
{
  "image_type": "photo",
  "confidence": 0.95,
  "reason": "Fotografia real de pessoas ao ar livre."
}
"#;

const SCREEN_RESOLUTIONS: &[(u32, u32)] = &[
    (1920, 1080),
    (1080, 1920),
    (1366, 768),
    (768, 1366),
    (2560, 1440),
    (1440, 2560),
    (3840, 2160),
    (2160, 3840),
    (1280, 720),
    (720, 1280),
    (1440, 900),
    (900, 1440),
    (1600, 900),
    (900, 1600),
    (1080, 2400),
    (2400, 1080),
    (1080, 2340),
    (2340, 1080),
    (1170, 2532),
    (2532, 1170),
    (1284, 2778),
    (2778, 1284),
    (1290, 2796),
    (2796, 1290),
    (750, 1334),
    (1334, 750),
    (1242, 2688),
    (2688, 1242),
    (828, 1792),
    (1792, 828),
    (1080, 2160),
    (2160, 1080),
];

pub fn image_type_label(image_type: &str) -> &'static str {
    match image_type {
        "photo" => "Foto Real",
        "screenshot" => "Print de Tela",
        "icon_or_graphic" => "Ícone / Asset Gráfico",
        "other" => "Outro / Documento",
        _ => "Não Classificada",
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageFeatures {
    pub width: u32,
    pub height: u32,
    pub max_dim: u32,
    pub aspect_ratio: f64,
    pub is_square: bool,
    pub has_camera_exif: bool,
    pub exif_photo_score: f64,
    pub exif_software_screenshot: bool,
    pub camera_details: String,
    pub has_alpha: bool,
    pub trans_pct: f64,
    pub is_icon_dim: bool,
    pub is_exact_screen_res: bool,
    pub is_screen_aspect_ratio: bool,
    pub flat_area_ratio: f64,
    pub edge_axis_alignment: f64,
    pub lap_var_norm: f64,
    pub unique_colors_norm: f64,
    pub text_strip_density: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationResult {
    pub image_type: String,
    pub label: String,
    pub confidence: f64,
    pub reason: String,
    pub engine: String,
    pub model: Option<String>,
    pub features: Option<ImageFeatures>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationBatchSummary {
    pub status: String,
    pub total: usize,
    pub classified_count: usize,
    pub photos_found: usize,
    pub screenshots_found: usize,
    pub icons_found: usize,
    pub others_found: usize,
    pub total_time_seconds: f64,
    pub avg_ms_per_image: f64,
    pub interrupted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotoExportSummary {
    pub status: String,
    pub exported_count: usize,
    pub total_photos: usize,
    pub missing_count: usize,
    pub total_bytes: u64,
    pub total_mb: f64,
    pub destination_dir: Option<String>,
    pub interrupted: bool,
}

/// Conversão RGB -> escala de cinza compatível com OpenCV (`0.299 R + 0.587 G + 0.114 B`).
pub fn rgb_to_gray(rgb: &RgbImage) -> Vec<u8> {
    rgb.pixels()
        .map(|p| {
            let v = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            v.round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

fn read_exif_hints(path: &Path) -> (bool, f64, bool, String) {
    let meta = read_exif_metadata(path);
    let score = if meta.has_camera_exif { 1.0 } else { 0.0 };
    (
        meta.has_camera_exif,
        score,
        meta.exif_software_screenshot,
        meta.camera_details(),
    )
}

fn clamp_idx(i: isize, len: usize) -> usize {
    if i < 0 {
        0
    } else if i as usize >= len {
        len - 1
    } else {
        i as usize
    }
}

fn sample_gray(gray: &[u8], w: usize, h: usize, x: isize, y: isize) -> f32 {
    let cx = clamp_idx(x, w);
    let cy = clamp_idx(y, h);
    gray[cy * w + cx] as f32
}

fn compute_features(img: &DynamicImage, source_path: Option<&Path>) -> Option<ImageFeatures> {
    let width = img.width();
    let height = img.height();
    if width == 0 || height == 0 {
        return None;
    }

    let max_dim = width.max(height);
    let min_dim = width.min(height).max(1);
    let aspect_ratio = max_dim as f64 / min_dim as f64;
    let is_square = ((width as f64 - height as f64).abs() / max_dim as f64) < 0.05;

    let (has_camera_exif, exif_photo_score, exif_software_screenshot, camera_details) =
        match source_path {
            Some(p) => read_exif_hints(p),
            None => (false, 0.0, false, String::new()),
        };

    // Transparência do canal alfa
    let mut has_alpha = false;
    let mut trans_pct = 0.0;
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let total = (width as u64) * (height as u64);
        let transparent = rgba.pixels().filter(|p| p[3] < 245).count() as u64;
        trans_pct = transparent as f64 / total as f64;
        if trans_pct > 0.005 {
            has_alpha = true;
        }
    }

    let is_icon_dim = max_dim <= 128 || (max_dim <= 256 && (is_square || has_alpha));
    let is_exact_screen_res = SCREEN_RESOLUTIONS.contains(&(width, height));
    let is_screen_aspect_ratio = (1.70..=2.35).contains(&aspect_ratio);

    // Downscale rápido para até 384px (bilinear)
    let scale = (384.0 / max_dim as f64).min(1.0);
    let small = if scale < 1.0 {
        let cv_w = ((width as f64 * scale) as u32).max(16);
        let cv_h = ((height as f64 * scale) as u32).max(16);
        img.resize_exact(cv_w, cv_h, FilterType::Triangle).to_rgb8()
    } else {
        img.to_rgb8()
    };

    let w = small.width() as usize;
    let h = small.height() as usize;
    let gray = rgb_to_gray(&small);

    // Blocos 8x8 planos
    let h_blocks = h / 8;
    let w_blocks = w / 8;
    let flat_area_ratio = if h_blocks > 0 && w_blocks > 0 {
        let mut flat_count = 0usize;
        for by in 0..h_blocks {
            for bx in 0..w_blocks {
                let mut sum = 0.0f64;
                let mut sum_sq = 0.0f64;
                for dy in 0..8 {
                    let row = (by * 8 + dy) * w + bx * 8;
                    for dx in 0..8 {
                        let v = gray[row + dx] as f64;
                        sum += v;
                        sum_sq += v * v;
                    }
                }
                let mean = sum / 64.0;
                let var = (sum_sq / 64.0 - mean * mean).max(0.0);
                if var.sqrt() < 2.0 {
                    flat_count += 1;
                }
            }
        }
        flat_count as f64 / (h_blocks * w_blocks) as f64
    } else {
        0.0
    };

    // Sobel 3x3 e alinhamento ortogonal das bordas
    let mut strong_edges = 0usize;
    let mut aligned_edges = 0usize;
    for y in 0..h as isize {
        for x in 0..w as isize {
            let p00 = sample_gray(&gray, w, h, x - 1, y - 1);
            let p01 = sample_gray(&gray, w, h, x, y - 1);
            let p02 = sample_gray(&gray, w, h, x + 1, y - 1);
            let p10 = sample_gray(&gray, w, h, x - 1, y);
            let p12 = sample_gray(&gray, w, h, x + 1, y);
            let p20 = sample_gray(&gray, w, h, x - 1, y + 1);
            let p21 = sample_gray(&gray, w, h, x, y + 1);
            let p22 = sample_gray(&gray, w, h, x + 1, y + 1);

            let gx = -p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22;
            let gy = -p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22;
            let mag = (gx * gx + gy * gy).sqrt();
            if mag > 25.0 {
                strong_edges += 1;
                let angle = gy.atan2(gx).to_degrees().abs();
                if angle < 6.0 || (angle - 90.0).abs() < 6.0 || (angle - 180.0).abs() < 6.0 {
                    aligned_edges += 1;
                }
            }
        }
    }
    let edge_axis_alignment = if strong_edges > 50 {
        aligned_edges as f64 / strong_edges as f64
    } else {
        0.0
    };

    // Variância do Laplaciano 3x3 (kernel 4-vizinhos padrão do OpenCV)
    let mut lap_sum = 0.0f64;
    let mut lap_sum_sq = 0.0f64;
    let n_pix = (w * h) as f64;
    for y in 0..h as isize {
        for x in 0..w as isize {
            let center = sample_gray(&gray, w, h, x, y);
            let val = (sample_gray(&gray, w, h, x, y - 1)
                + sample_gray(&gray, w, h, x - 1, y)
                + sample_gray(&gray, w, h, x + 1, y)
                + sample_gray(&gray, w, h, x, y + 1)
                - 4.0 * center) as f64;
            lap_sum += val;
            lap_sum_sq += val * val;
        }
    }
    let lap_mean = lap_sum / n_pix;
    let lap_var = (lap_sum_sq / n_pix - lap_mean * lap_mean).max(0.0);
    let lap_var_norm = (lap_var / 500.0).clamp(0.0, 1.0);

    // Quantização de cores 12-bit RGB
    let mut unique_colors = HashSet::with_capacity(512);
    for p in small.pixels() {
        let key = ((p[0] as u16 >> 4) << 8) | ((p[1] as u16 >> 4) << 4) | (p[2] as u16 >> 4);
        unique_colors.insert(key);
    }
    let unique_colors_norm = (unique_colors.len() as f64 / 300.0).clamp(0.0, 1.0);

    // Densidade de tiras horizontais de texto
    let text_strip_density = if h > 11 {
        let mut row_diffs = Vec::with_capacity(h - 1);
        for y in 0..(h - 1) {
            let mut sum = 0.0f64;
            for x in 0..w {
                let d = (gray[(y + 1) * w + x] as f64 - gray[y * w + x] as f64).abs();
                sum += d;
            }
            row_diffs.push(sum / w as f64);
        }
        let mean = row_diffs.iter().sum::<f64>() / row_diffs.len() as f64;
        let var = row_diffs
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f64>()
            / row_diffs.len() as f64;
        (var.sqrt() / 15.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Some(ImageFeatures {
        width,
        height,
        max_dim,
        aspect_ratio,
        is_square,
        has_camera_exif,
        exif_photo_score,
        exif_software_screenshot,
        camera_details,
        has_alpha,
        trans_pct,
        is_icon_dim,
        is_exact_screen_res,
        is_screen_aspect_ratio,
        flat_area_ratio,
        edge_axis_alignment,
        lap_var_norm,
        unique_colors_norm,
        text_strip_density,
    })
}

pub struct FastImageClassifier;

impl FastImageClassifier {
    pub fn extract_features_from_path(path: &Path) -> Option<ImageFeatures> {
        if !path.is_file() {
            error!("Arquivo não encontrado: {}", path.display());
            return None;
        }
        let img = match open_image_oriented(path) {
            Ok(i) => i,
            Err(e) => {
                error!("Erro ao abrir imagem '{}': {e}", path.display());
                return None;
            }
        };
        compute_features(&img, Some(path))
    }

    pub fn extract_features_from_image(img: &DynamicImage) -> Option<ImageFeatures> {
        compute_features(img, None)
    }

    pub fn classify_image(img: &DynamicImage, source_path: Option<&Path>) -> ClassificationResult {
        let Some(feats) = compute_features(img, source_path) else {
            return ClassificationResult {
                image_type: "other".to_string(),
                label: image_type_label("other").to_string(),
                confidence: 0.0,
                reason: "Falha na leitura ou decodificação dos dados da imagem.".to_string(),
                engine: "fast_local".to_string(),
                model: None,
                features: None,
            };
        };
        Self::classify_from_features(feats)
    }

    pub fn classify_path(path: &Path) -> ClassificationResult {
        if !path.is_file() {
            return ClassificationResult {
                image_type: "other".to_string(),
                label: image_type_label("other").to_string(),
                confidence: 0.0,
                reason: "Falha na leitura ou decodificação dos dados da imagem.".to_string(),
                engine: "fast_local".to_string(),
                model: None,
                features: None,
            };
        }
        match open_image_oriented(path) {
            Ok(img) => Self::classify_image(&img, Some(path)),
            Err(e) => {
                error!("Erro ao decodificar '{}': {e}", path.display());
                ClassificationResult {
                    image_type: "other".to_string(),
                    label: image_type_label("other").to_string(),
                    confidence: 0.0,
                    reason: "Falha na leitura ou decodificação dos dados da imagem.".to_string(),
                    engine: "fast_local".to_string(),
                    model: None,
                    features: None,
                }
            }
        }
    }

    pub fn classify_bytes(bytes: &[u8]) -> ClassificationResult {
        match image::load_from_memory(bytes) {
            Ok(img) => Self::classify_image(&img, None),
            Err(_) => ClassificationResult {
                image_type: "other".to_string(),
                label: image_type_label("other").to_string(),
                confidence: 0.0,
                reason: "Falha na leitura ou decodificação dos dados da imagem.".to_string(),
                engine: "fast_local".to_string(),
                model: None,
                features: None,
            },
        }
    }

    fn classify_from_features(feats: ImageFeatures) -> ClassificationResult {
        // 1. Caminho rápido de ícone (transparência ou dimensão compacta com paleta reduzida)
        if feats.has_alpha && feats.trans_pct > 0.05 {
            let conf = ((0.85 + feats.trans_pct * 0.15).min(0.99) * 100.0).round() / 100.0;
            let reason = format!(
                "Asset gráfico com canal alfa de transparência ({:.1}% transparente).",
                feats.trans_pct * 100.0
            );
            return ClassificationResult {
                image_type: "icon_or_graphic".to_string(),
                label: image_type_label("icon_or_graphic").to_string(),
                confidence: conf,
                reason,
                engine: "fast_local".to_string(),
                model: None,
                features: Some(feats),
            };
        }

        if feats.is_icon_dim && feats.unique_colors_norm < 0.40 {
            let reason = format!(
                "Dimensões reduzidas ({}x{}) e paleta de cores compacta de ícone.",
                feats.width, feats.height
            );
            return ClassificationResult {
                image_type: "icon_or_graphic".to_string(),
                label: image_type_label("icon_or_graphic").to_string(),
                confidence: 0.95,
                reason,
                engine: "fast_local".to_string(),
                model: None,
                features: Some(feats),
            };
        }

        // 2. EXIF de câmera real
        if feats.has_camera_exif && !feats.exif_software_screenshot {
            let cam = if feats.camera_details.is_empty() {
                "Câmera/Smartphone".to_string()
            } else {
                feats.camera_details.clone()
            };
            return ClassificationResult {
                image_type: "photo".to_string(),
                label: image_type_label("photo").to_string(),
                confidence: 0.98,
                reason: format!("Metadados EXIF originais de captura fotográfica ({cam})."),
                engine: "fast_local".to_string(),
                model: None,
                features: Some(feats),
            };
        }

        // 3. Assinatura de captura de tela
        if feats.exif_software_screenshot {
            return ClassificationResult {
                image_type: "screenshot".to_string(),
                label: image_type_label("screenshot").to_string(),
                confidence: 0.96,
                reason: "Identificado por aplicativo ou assinatura de captura de tela.".to_string(),
                engine: "fast_local".to_string(),
                model: None,
                features: Some(feats),
            };
        }

        // 4. Avaliação ponderada multidimensional + softmax
        let mut score_photo = 0.0f64;
        let mut score_screenshot = 0.0f64;
        let mut score_icon = 0.0f64;
        let mut score_other = 0.0f64;

        score_photo += feats.unique_colors_norm * 4.5;
        score_photo += (1.0 - feats.edge_axis_alignment) * 3.5;
        if feats.flat_area_ratio < 0.35 {
            score_photo += 2.0;
        }

        if feats.is_exact_screen_res {
            score_screenshot += 4.5;
        } else if feats.is_screen_aspect_ratio {
            score_screenshot += 2.0;
        }
        score_screenshot += feats.edge_axis_alignment * 4.5;
        score_screenshot += feats.flat_area_ratio * 3.0;
        score_screenshot += feats.text_strip_density * 2.5;

        if feats.is_icon_dim {
            score_icon += 4.0;
        }
        if feats.unique_colors_norm < 0.20 {
            score_icon += 3.0;
            score_screenshot += 1.5;
        }

        if feats.flat_area_ratio > 0.70 && feats.unique_colors_norm < 0.15 {
            score_other += 3.5;
        }

        let scores = [score_photo, score_screenshot, score_icon, score_other];
        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp_s: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
        let sum_e: f64 = exp_s.iter().sum();

        let classes = ["photo", "screenshot", "icon_or_graphic", "other"];
        let mut best_idx = 0usize;
        let mut best_prob = -1.0f64;
        for (i, &e) in exp_s.iter().enumerate() {
            let p = e / sum_e;
            if p > best_prob {
                best_prob = p;
                best_idx = i;
            }
        }
        let best_type = classes[best_idx];
        let confidence = (best_prob.clamp(0.50, 0.99) * 100.0).round() / 100.0;

        let reason = match best_type {
            "photo" => format!(
                "Gradientes contínuos de cores ({:.0}%) e curvas naturais do mundo real.",
                feats.unique_colors_norm * 100.0
            ),
            "screenshot" => format!(
                "Padrão ortogonal de interface ({:.0}% bordas alinhadas) e aspecto de tela ({}x{}).",
                feats.edge_axis_alignment * 100.0,
                feats.width,
                feats.height
            ),
            "icon_or_graphic" => {
                "Paleta reduzida e formato geométrico característico de elemento visual/gráfico."
                    .to_string()
            }
            _ => "Distribuição monocromática predominante de documento ou textura sintética."
                .to_string(),
        };

        ClassificationResult {
            image_type: best_type.to_string(),
            label: image_type_label(best_type).to_string(),
            confidence,
            reason,
            engine: "fast_local".to_string(),
            model: None,
            features: Some(feats),
        }
    }
}

pub fn encode_image_for_classification(path: &Path, max_dimension: u32) -> Option<String> {
    if !path.is_file() {
        error!("Arquivo de imagem não encontrado: {}", path.display());
        return None;
    }
    let img = image::open(path).ok()?;
    encode_dynamic_image_jpeg_base64(&img, max_dimension, 85, true)
}

pub fn encode_dynamic_image_jpeg_base64(
    img: &DynamicImage,
    max_dimension: u32,
    quality: u8,
    composite_white_bg: bool,
) -> Option<String> {
    let mut rgb = if composite_white_bg && img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut bg = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        for (x, y, px) in rgba.enumerate_pixels() {
            let a = px[3] as f32 / 255.0;
            let inv = 1.0 - a;
            bg.put_pixel(
                x,
                y,
                Rgb([
                    (px[0] as f32 * a + 255.0 * inv).round() as u8,
                    (px[1] as f32 * a + 255.0 * inv).round() as u8,
                    (px[2] as f32 * a + 255.0 * inv).round() as u8,
                ]),
            );
        }
        bg
    } else {
        img.to_rgb8()
    };

    let (w, h) = rgb.dimensions();
    if w.max(h) > max_dimension {
        let scale = max_dimension as f64 / w.max(h) as f64;
        let nw = ((w as f64 * scale) as u32).max(1);
        let nh = ((h as f64 * scale) as u32).max(1);
        rgb = DynamicImage::ImageRgb8(rgb)
            .resize_exact(nw, nh, FilterType::Lanczos3)
            .to_rgb8();
    }

    let mut buf = Cursor::new(Vec::new());
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality);
    enc.encode_image(&DynamicImage::ImageRgb8(rgb)).ok()?;
    Some(BASE64.encode(buf.into_inner()))
}

/// Interpreta de forma tolerante a resposta JSON ou textual de um VLM do Ollama.
pub fn parse_classification_response(raw_text: &str) -> ClassificationResult {
    let fallback = ClassificationResult {
        image_type: "other".to_string(),
        label: image_type_label("other").to_string(),
        confidence: 0.5,
        reason: "Classificação padrão por fallback.".to_string(),
        engine: "ollama".to_string(),
        model: None,
        features: None,
    };
    let text = raw_text.trim();
    if text.is_empty() {
        return fallback;
    }

    let re_md = Regex::new(r"(?is)```(?:json)?\s*(\{.*?\})\s*```").expect("regex");
    let re_brace = Regex::new(r"(?s)(\{[\s\S]*\})").expect("regex");

    let candidate = re_md
        .captures(text)
        .and_then(|c| c.get(1).map(|m| m.as_str()))
        .or_else(|| {
            re_brace
                .captures(text)
                .and_then(|c| c.get(1).map(|m| m.as_str()))
        });

    let type_map: &[(&str, &str)] = &[
        ("photo", "photo"),
        ("fotografia", "photo"),
        ("foto", "photo"),
        ("real_photo", "photo"),
        ("screenshot", "screenshot"),
        ("print", "screenshot"),
        ("tela", "screenshot"),
        ("captura", "screenshot"),
        ("icon_or_graphic", "icon_or_graphic"),
        ("icon", "icon_or_graphic"),
        ("graphic", "icon_or_graphic"),
        ("icone", "icon_or_graphic"),
        ("ícone", "icon_or_graphic"),
        ("logo", "icon_or_graphic"),
        ("asset", "icon_or_graphic"),
        ("clipart", "icon_or_graphic"),
        ("other", "other"),
        ("outro", "other"),
        ("document", "other"),
        ("documento", "other"),
    ];

    if let Some(json_str) = candidate {
        if let Ok(data) = serde_json::from_str::<Value>(json_str) {
            let raw_type = data
                .get("image_type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_lowercase();
            let conf = data
                .get("confidence")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.9)
                .clamp(0.0, 1.0);
            let reason = data
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();

            let matched = type_map
                .iter()
                .find(|(k, _)| *k == raw_type)
                .or_else(|| type_map.iter().find(|(k, _)| raw_type.contains(*k)))
                .map(|(_, v)| *v);

            if let Some(t) = matched {
                return ClassificationResult {
                    image_type: t.to_string(),
                    label: image_type_label(t).to_string(),
                    confidence: conf,
                    reason: if reason.is_empty() {
                        format!("Classificado como {}.", image_type_label(t))
                    } else {
                        reason
                    },
                    engine: "ollama".to_string(),
                    model: None,
                    features: None,
                };
            }
        } else {
            debug!("Falha no parse do candidato JSON em parse_classification_response");
        }
    }

    let lower = text.to_lowercase();
    let re_icon = Regex::new(
        r"\b(icon|ícone|icone|asset|logotipo|logo|clipart|botão|vetor|ilustração|diagrama)\b",
    )
    .expect("regex");
    let re_photo =
        Regex::new(r"\b(photo|foto|fotografia|paisagem|retrato|pessoas|viagem|camera|câmera)\b")
            .expect("regex");
    let re_ss = Regex::new(
        r"\b(screenshot|print|captura de tela|whatsapp|navegador|interface de software|janela de aplicativo|janela)\b",
    )
    .expect("regex");

    if re_icon.is_match(&lower) {
        ClassificationResult {
            image_type: "icon_or_graphic".to_string(),
            label: image_type_label("icon_or_graphic").to_string(),
            confidence: 0.85,
            reason: "Identificado como ícone/asset gráfico por análise textual.".to_string(),
            engine: "ollama".to_string(),
            model: None,
            features: None,
        }
    } else if re_photo.is_match(&lower) {
        ClassificationResult {
            image_type: "photo".to_string(),
            label: image_type_label("photo").to_string(),
            confidence: 0.85,
            reason: "Identificado como foto real por análise textual.".to_string(),
            engine: "ollama".to_string(),
            model: None,
            features: None,
        }
    } else if re_ss.is_match(&lower) {
        ClassificationResult {
            image_type: "screenshot".to_string(),
            label: image_type_label("screenshot").to_string(),
            confidence: 0.85,
            reason: "Identificado como print de tela por análise textual.".to_string(),
            engine: "ollama".to_string(),
            model: None,
            features: None,
        }
    } else {
        fallback
    }
}

pub fn classify_image_with_ai(
    path: &Path,
    engine: &str,
    model: &str,
    base_url: &str,
    timeout_secs: u64,
) -> ClassificationResult {
    let is_local = matches!(engine, "fast_local" | "local" | "fast")
        || (engine == "auto"
            && matches!(
                model,
                "fast" | "local" | "fast_local" | "local-fast-v1" | "auto" | "default"
            ));

    if is_local {
        return FastImageClassifier::classify_path(path);
    }

    let Some(b64) = encode_image_for_classification(path, 1024) else {
        return ClassificationResult {
            image_type: "other".to_string(),
            label: image_type_label("other").to_string(),
            confidence: 0.0,
            reason: "Falha na leitura ou codificação da imagem.".to_string(),
            engine: "ollama".to_string(),
            model: Some(model.to_string()),
            features: None,
        };
    };

    let url = format!("{}/api/generate", base_url.trim_end_matches('/'));
    let payload = json!({
        "model": model,
        "prompt": CLASSIFICATION_PROMPT,
        "images": [b64],
        "stream": false,
        "options": {
            "temperature": 0.1,
            "num_predict": 256
        }
    });

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .build()
        .into();

    match agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send_json(&payload)
    {
        Ok(mut resp) => match resp.body_mut().read_json::<Value>() {
            Ok(body) => {
                let txt = body.get("response").and_then(|v| v.as_str()).unwrap_or("");
                let mut res = parse_classification_response(txt);
                res.engine = "ollama".to_string();
                res.model = Some(model.to_string());
                res
            }
            Err(e) => {
                error!("Erro ao ler resposta JSON do Ollama em {url}: {e}");
                ClassificationResult {
                    image_type: "other".to_string(),
                    label: image_type_label("other").to_string(),
                    confidence: 0.0,
                    reason: format!("Erro inesperado: {e}"),
                    engine: "ollama".to_string(),
                    model: Some(model.to_string()),
                    features: None,
                }
            }
        },
        Err(e) => {
            error!("Erro de conexão com Ollama em {url}: {e}");
            ClassificationResult {
                image_type: "other".to_string(),
                label: image_type_label("other").to_string(),
                confidence: 0.0,
                reason: format!("Erro de conexão com Ollama: {e}"),
                engine: "ollama".to_string(),
                model: Some(model.to_string()),
                features: None,
            }
        }
    }
}

pub fn classify_images_batch(
    db_path: &str,
    engine: &str,
    model: &str,
    base_url: &str,
    limit: Option<usize>,
    force: bool,
    stop_flag: Option<&AtomicBool>,
) -> Result<ClassificationBatchSummary> {
    init_db(db_path)?;
    let images = get_images_for_classification(db_path, force, limit)?;
    let total = images.len();

    if total == 0 {
        info!("Nenhuma imagem pendente de classificação no banco de dados.");
        return Ok(ClassificationBatchSummary {
            status: "completed".to_string(),
            total: 0,
            classified_count: 0,
            photos_found: 0,
            screenshots_found: 0,
            icons_found: 0,
            others_found: 0,
            total_time_seconds: 0.0,
            avg_ms_per_image: 0.0,
            interrupted: false,
        });
    }

    let is_local = matches!(engine, "fast_local" | "local" | "fast")
        || matches!(model, "local-fast-v1" | "fast" | "local");
    let engine_desc = if is_local {
        "IA Local Ultrarrápida (Integrada)".to_string()
    } else {
        format!("Ollama ({model})")
    };

    info!("{}", "=".repeat(60));
    info!("INICIANDO CLASSIFICAÇÃO DE IMAGENS");
    info!("Motor: {engine_desc} | Total de imagens a classificar: {total}");
    info!("{}", "=".repeat(60));

    let mut classified_count = 0usize;
    let mut photos_found = 0usize;
    let mut screenshots_found = 0usize;
    let mut icons_found = 0usize;
    let mut others_found = 0usize;
    let mut interrupted = false;
    let t_start = Instant::now();

    if is_local {
        let done_counter = AtomicUsize::new(0);
        let interrupted_flag = AtomicBool::new(false);
        let results: Vec<Option<crate::db::ImageTypeUpdate>> = images
            .par_iter()
            .map(|row| {
                if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    interrupted_flag.store(true, Ordering::Relaxed);
                    return None;
                }
                let t0 = Instant::now();
                let path = Path::new(&row.file_path);
                let res = FastImageClassifier::classify_path(path);
                let exif_meta = read_exif_metadata(path);
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let (w, h) = res
                    .features
                    .as_ref()
                    .map(|f| (Some(f.width as i64), Some(f.height as i64)))
                    .unwrap_or((None, None));
                let cam = exif_meta.camera_details();
                let cam_opt = if cam.is_empty() { None } else { Some(cam) };
                let idx = done_counter.fetch_add(1, Ordering::Relaxed) + 1;
                info!(
                    "[{idx}/{total}] {} -> {} ({:.2}) em {:.1}ms — {}",
                    row.file_name, res.label, res.confidence, elapsed_ms, res.reason
                );
                Some(crate::db::ImageTypeUpdate {
                    image_id: row.id,
                    image_type: res.image_type,
                    width: w,
                    height: h,
                    taken_at: exif_meta.taken_at,
                    camera_model: cam_opt,
                })
            })
            .collect();

        interrupted = interrupted_flag.load(Ordering::Relaxed);
        let batch_updates: Vec<crate::db::ImageTypeUpdate> = results.into_iter().flatten().collect();
        for item in &batch_updates {
            classified_count += 1;
            match item.image_type.as_str() {
                "photo" => photos_found += 1,
                "screenshot" => screenshots_found += 1,
                "icon_or_graphic" => icons_found += 1,
                _ => others_found += 1,
            }
        }
        update_image_types_batch(db_path, &batch_updates)?;
    } else {
        for (i, row) in images.iter().enumerate() {
            if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                info!("Classificação interrompida pelo usuário.");
                interrupted = true;
                break;
            }
            let t0 = Instant::now();
            let res = classify_image_with_ai(Path::new(&row.file_path), "ollama", model, base_url, 45);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            update_image_type(db_path, row.id, &res.image_type)?;
            classified_count += 1;
            match res.image_type.as_str() {
                "photo" => photos_found += 1,
                "screenshot" => screenshots_found += 1,
                "icon_or_graphic" => icons_found += 1,
                _ => others_found += 1,
            }
            info!(
                "[{}/{}] {} -> {} ({:.2}) em {:.1}ms — {}",
                i + 1,
                total,
                row.file_name,
                res.label,
                res.confidence,
                elapsed_ms,
                res.reason
            );
        }
    }

    let total_secs = t_start.elapsed().as_secs_f64();
    let avg_ms = (total_secs / classified_count.max(1) as f64) * 1000.0;
    info!("{}", "=".repeat(60));
    info!(
        "CLASSIFICAÇÃO CONCLUÍDA ({classified_count}/{total}) em {total_secs:.2}s ({avg_ms:.1} ms/img)"
    );
    info!("- Fotos Reais: {photos_found}");
    info!("- Prints de Tela: {screenshots_found}");
    info!("- Ícones / Assets: {icons_found}");
    info!("- Outros: {others_found}");
    info!("{}", "=".repeat(60));

    Ok(ClassificationBatchSummary {
        status: if interrupted { "cancelled" } else { "completed" }.to_string(),
        total,
        classified_count,
        photos_found,
        screenshots_found,
        icons_found,
        others_found,
        total_time_seconds: (total_secs * 100.0).round() / 100.0,
        avg_ms_per_image: (avg_ms * 100.0).round() / 100.0,
        interrupted,
    })
}

pub fn export_real_photos(
    db_path: &str,
    destination_dir: Option<&Path>,
    only_unique: bool,
    open_explorer_on_complete: bool,
    stop_flag: Option<&AtomicBool>,
) -> Result<PhotoExportSummary> {
    init_db(db_path)?;
    let real_photos = get_real_photos(db_path, only_unique)?;
    let total_photos = real_photos.len();

    if total_photos == 0 {
        let stats = get_image_type_statistics(db_path)?;
        warn!(
            "Nenhuma foto real encontrada no banco para exportar (Não classificadas: {}).",
            stats.unclassified
        );
        return Ok(PhotoExportSummary {
            status: "empty".to_string(),
            exported_count: 0,
            total_photos: 0,
            missing_count: 0,
            total_bytes: 0,
            total_mb: 0.0,
            destination_dir: None,
            interrupted: false,
        });
    }

    let dest_buf: PathBuf = match destination_dir {
        Some(p) => p.to_path_buf(),
        None => match select_directory(
            None,
            "Selecione a pasta onde salvar exclusivamente as Fotos Reais",
        ) {
            Some(sel) => PathBuf::from(sel),
            None => {
                info!("Exportação de fotos cancelada pelo usuário.");
                return Ok(PhotoExportSummary {
                    status: "cancelled".to_string(),
                    exported_count: 0,
                    total_photos,
                    missing_count: 0,
                    total_bytes: 0,
                    total_mb: 0.0,
                    destination_dir: None,
                    interrupted: false,
                });
            }
        },
    };

    fs::create_dir_all(&dest_buf)?;
    let dest_path = dest_buf.canonicalize().unwrap_or(dest_buf);

    info!("{}", "=".repeat(60));
    info!("EXPORTAÇÃO DE FOTOS REAIS");
    info!("Destino: {}", dest_path.display());
    info!("Total de Fotos Reais a exportar: {total_photos} (Apenas únicas: {only_unique})");
    info!("{}", "=".repeat(60));

    let mut exported_count = 0usize;
    let mut missing_count = 0usize;
    let mut total_bytes = 0u64;
    let mut used_names = HashMap::new();
    let mut interrupted = false;

    for img in &real_photos {
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            info!("Exportação de fotos interrompida pelo usuário.");
            interrupted = true;
            break;
        }
        let src = Path::new(&img.file_path);
        if !src.is_file() {
            warn!("Arquivo fonte não encontrado no disco: {}", img.file_path);
            missing_count += 1;
            continue;
        }
        let orig_name = if img.file_name.is_empty() {
            src.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "foto.jpg".to_string())
        } else {
            img.file_name.clone()
        };
        let target_name = unique_target_name(&orig_name, &mut used_names);
        let dest_file = dest_path.join(&target_name);
        match fs::copy(src, &dest_file) {
            Ok(bytes) => {
                total_bytes += bytes;
                exported_count += 1;
            }
            Err(e) => {
                error!(
                    "Erro ao copiar {} -> {}: {e}",
                    src.display(),
                    dest_file.display()
                );
            }
        }
    }

    let total_mb = ((total_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0;
    info!("{}", "=".repeat(60));
    info!("EXPORTAÇÃO DE FOTOS CONCLUÍDA");
    info!("- Fotos exportadas com sucesso: {exported_count}/{total_photos}");
    info!("- Volume total: {total_mb} MB");
    info!("- Pasta de destino: {}", dest_path.display());
    info!("{}", "=".repeat(60));

    if open_explorer_on_complete && !interrupted && exported_count > 0 {
        open_in_system(&dest_path);
    }

    Ok(PhotoExportSummary {
        status: if interrupted { "cancelled" } else { "completed" }.to_string(),
        exported_count,
        total_photos,
        missing_count,
        total_bytes,
        total_mb,
        destination_dir: Some(dest_path.to_string_lossy().to_string()),
        interrupted,
    })
}

/// Submenu interativo no terminal para classificar imagens e exportar fotos reais.
pub fn run_interactive_classification_cli(db_path: &str) -> Result<()> {
    let ollama_url = default_ollama_url();
    loop {
        let stats = get_image_type_statistics(db_path)?;
        println!("\n{}", "=".repeat(60));
        println!(" [*] CLASSIFICAÇÃO DE TIPOS DE IMAGEM & EXPORTAÇÃO DE FOTOS");
        println!("{}", "=".repeat(60));
        println!(
            " Banco de dados: {}",
            std::path::absolute(Path::new(db_path))
                .unwrap_or_else(|_| PathBuf::from(db_path))
                .display()
        );
        println!(" - Fotos Reais: {}", stats.photo);
        println!(" - Prints de Tela: {}", stats.screenshot);
        println!(" - Ícones / Assets: {}", stats.icon_or_graphic);
        println!(" - Outros: {}", stats.other);
        println!(" - Não Classificadas: {}", stats.unclassified);
        println!("{}", "=".repeat(60));
        println!(" [1] Classificar com IA Local Integrada (~1ms/img - Recomendado)");
        println!(" [2] Classificar com IA VLM (Ollama / LLaVA)");
        println!(" [3] Re-classificar TODAS as Imagens (Forçar substituição)");
        println!(" [4] Exportar Apenas Fotos Reais para Pasta");
        println!(" [5] Ver Resumo das Fotos Reais");
        println!(" [0] Voltar ao Menu Principal");
        println!("{}", "-".repeat(60));

        let Some(choice) = prompt_line("Escolha uma opção [0-5]: ") else {
            break;
        };
        match choice.as_str() {
            "0" => break,
            "1" => {
                let limit = prompt_line("Limite de imagens (Enter para todas pendentes): ")
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0);
                classify_images_batch(
                    db_path,
                    "fast_local",
                    "local-fast-v1",
                    &ollama_url,
                    limit,
                    false,
                    None,
                )?;
            }
            "2" => {
                let model = prompt_line(&format!("Modelo Ollama [{DEFAULT_MODEL}]: "))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| DEFAULT_MODEL.to_string());
                let limit = prompt_line("Limite de imagens (Enter para todas): ")
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0);
                classify_images_batch(db_path, "ollama", &model, &ollama_url, limit, false, None)?;
            }
            "3" => {
                let eng = prompt_line(
                    "Escolha o motor [1 = IA Local Integrada (Padrão), 2 = Ollama]: ",
                )
                .unwrap_or_default();
                if eng == "2" {
                    let model = prompt_line(&format!("Modelo Ollama [{DEFAULT_MODEL}]: "))
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| DEFAULT_MODEL.to_string());
                    classify_images_batch(
                        db_path,
                        "ollama",
                        &model,
                        &ollama_url,
                        None,
                        true,
                        None,
                    )?;
                } else {
                    classify_images_batch(
                        db_path,
                        "fast_local",
                        "local-fast-v1",
                        &ollama_url,
                        None,
                        true,
                        None,
                    )?;
                }
            }
            "4" => {
                let unique_in = prompt_line(
                    "Exportar apenas fotos únicas (descartar duplicatas)? [S/n]: ",
                )
                .unwrap_or_default()
                .to_lowercase();
                let only_unique = !matches!(unique_in.as_str(), "n" | "nao" | "não" | "no");
                export_real_photos(db_path, None, only_unique, true, None)?;
            }
            "5" => {
                let photos = get_real_photos(db_path, true)?;
                println!(
                    "\n[+] Total de Fotos Reais únicas cadastradas: {}",
                    photos.len()
                );
                for (i, p) in photos.iter().take(15).enumerate() {
                    let people = p.people_present.as_deref().unwrap_or("[]");
                    println!(
                        " [{}] ID: {} | {} | Pessoas: {people}",
                        i + 1,
                        p.id,
                        p.file_name
                    );
                }
                if photos.len() > 15 {
                    println!(" ... e mais {} foto(s).", photos.len() - 15);
                }
            }
            _ => println!("Opção inválida."),
        }
    }
    Ok(())
}
