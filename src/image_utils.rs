//! Utilitários compartilhados de carregamento de imagens com orientação EXIF,
//! extração de metadados de câmera/data e preview JPEG embutido para formatos RAW/HEIC.

use anyhow::{Context, Result};
use image::{DynamicImage, ImageFormat};
use log::debug;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const SCREENSHOT_TOOL_KEYWORDS: &[&str] = &[
    "snipping",
    "lightshot",
    "sharex",
    "flameshot",
    "screenshot",
    "greenshot",
    "gyazo",
    "screencap",
    "screen-capture",
    "snagit",
    "captura",
    "print",
];

pub const RAW_OR_UNSUPPORTED_EXTS: &[&str] = &[
    "heic", "heif", "raw", "cr2", "nef", "arw", "dng",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImageExifMetadata {
    pub orientation: u32,
    pub make: String,
    pub model: String,
    pub software: String,
    pub taken_at: Option<String>,
    pub has_camera_exif: bool,
    pub exif_software_screenshot: bool,
}

impl ImageExifMetadata {
    pub fn camera_details(&self) -> String {
        format!("{} {}", self.make, self.model).trim().to_string()
    }
}

/// Retorna `true` se a extensão corresponder a formato RAW/HEIC que pode não ser decodificado
/// nativamente pela crate `image`.
pub fn is_raw_or_heif_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| RAW_OR_UNSUPPORTED_EXTS.contains(&e.to_lowercase().as_str()))
        .unwrap_or(false)
}

/// Normaliza datas EXIF (`"2024:07:15 14:32:10"`) para ISO (`"2024-07-15 14:32:10"`).
fn normalize_exif_datetime(raw: &str) -> Option<String> {
    let clean = raw.trim().trim_matches('"');
    if clean.len() < 10 {
        return None;
    }
    let bytes = clean.as_bytes();
    if bytes.get(4) == Some(&b':') && bytes.get(7) == Some(&b':') {
        let mut s = clean.to_string();
        s.replace_range(4..5, "-");
        s.replace_range(7..8, "-");
        Some(s)
    } else {
        Some(clean.to_string())
    }
}

/// Extrai metadados EXIF relevantes (orientação, câmera, software e data de captura).
pub fn read_exif_metadata(path: &Path) -> ImageExifMetadata {
    let mut meta = ImageExifMetadata {
        orientation: 1,
        ..Default::default()
    };

    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let lower = name.to_lowercase();
        if ["screenshot", "print", "captura de tela", "captura_de_tela", "screencap"]
            .iter()
            .any(|k| lower.contains(k))
        {
            meta.exif_software_screenshot = true;
        }
    }

    let Ok(file) = File::open(path) else {
        return meta;
    };
    let mut reader = BufReader::new(file);
    let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) else {
        return meta;
    };

    if let Some(f) = exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY) {
        if let Some(val) = f.value.get_uint(0) {
            meta.orientation = val;
        }
    }
    if let Some(f) = exif.get_field(exif::Tag::Make, exif::In::PRIMARY) {
        meta.make = f.display_value().to_string().trim().trim_matches('"').to_string();
    }
    if let Some(f) = exif.get_field(exif::Tag::Model, exif::In::PRIMARY) {
        meta.model = f.display_value().to_string().trim().trim_matches('"').to_string();
    }
    if let Some(f) = exif.get_field(exif::Tag::Software, exif::In::PRIMARY) {
        meta.software = f.display_value().to_string().trim().trim_matches('"').to_string();
        let sw = meta.software.to_lowercase();
        if SCREENSHOT_TOOL_KEYWORDS.iter().any(|k| sw.contains(k)) {
            meta.exif_software_screenshot = true;
        }
    }
    if !meta.make.is_empty() || !meta.model.is_empty() {
        meta.has_camera_exif = true;
    }
    for tag in [
        exif::Tag::FNumber,
        exif::Tag::PhotographicSensitivity,
        exif::Tag::ExposureTime,
        exif::Tag::FocalLength,
    ] {
        if exif.get_field(tag, exif::In::PRIMARY).is_some() {
            meta.has_camera_exif = true;
        }
    }
    for tag in [
        exif::Tag::DateTimeOriginal,
        exif::Tag::DateTimeDigitized,
        exif::Tag::DateTime,
    ] {
        if let Some(f) = exif.get_field(tag, exif::In::PRIMARY) {
            if let Some(norm) = normalize_exif_datetime(&f.display_value().to_string()) {
                meta.taken_at = Some(norm);
                break;
            }
        }
    }

    meta
}

/// Aplica a transformação de orientação EXIF (1..=8) à imagem carregada.
pub fn apply_exif_orientation(img: DynamicImage, orientation: u32) -> DynamicImage {
    match orientation {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

/// Procura o maior stream JPEG embutido (`FF D8 FF ... FF D9`) em arquivos RAW/HEIC
/// para permitir classificação, hash perceptual e detecção facial sem libraw/libheif.
pub fn extract_embedded_jpeg_preview(path: &Path) -> Option<DynamicImage> {
    let meta = std::fs::metadata(path).ok()?;
    // Limita leitura de segurança a 80 MB
    if meta.len() == 0 || meta.len() > 80 * 1024 * 1024 {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let mut data = Vec::with_capacity(meta.len() as usize);
    file.read_to_end(&mut data).ok()?;

    let mut best_slice: Option<&[u8]> = None;
    let mut pos = 0usize;
    while pos + 4 < data.len() {
        // Procura SOI + APP/DQT/SOF marker (FF D8 FF)
        let Some(rel) = data[pos..].windows(3).position(|w| w == [0xFF, 0xD8, 0xFF]) else {
            break;
        };
        let start = pos + rel;
        // Procura EOI correspondente (FF D9) a partir do fim da janela
        let search_from = start + 16;
        if search_from >= data.len() {
            break;
        }
        // Usa o primeiro EOI plausível após pelo menos 8 KB se houver múltiplos
        let mut found_end = None;
        let mut cursor = search_from;
        while cursor + 1 < data.len() {
            if let Some(erel) = data[cursor..].windows(2).position(|w| w == [0xFF, 0xD9]) {
                let end = cursor + erel + 2;
                if end - start >= 8 * 1024 {
                    found_end = Some(end);
                    break;
                }
                cursor = end;
            } else {
                break;
            }
        }
        if let Some(end) = found_end {
            let slice = &data[start..end];
            if best_slice.is_none_or(|b| slice.len() > b.len()) {
                best_slice = Some(slice);
            }
            pos = end;
        } else {
            pos = start + 3;
        }
    }

    let jpeg_bytes = best_slice?;
    image::load_from_memory_with_format(jpeg_bytes, ImageFormat::Jpeg).ok()
}

/// Erro específico quando um arquivo RAW/HEIC não possui decoder nem preview JPEG embutido.
#[derive(Debug, Clone)]
pub struct UnsupportedFormatError(pub String);

impl std::fmt::Display for UnsupportedFormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for UnsupportedFormatError {}

/// Carrega uma imagem do disco já rotacionada conforme EXIF.
/// Para RAW/HEIC sem decoder nativo, tenta extrair preview JPEG embutido; se não houver,
/// retorna `UnsupportedFormatError` para que o pipeline marque como `skipped`.
pub fn open_image_oriented(path: &Path) -> Result<DynamicImage> {
    let exif_meta = read_exif_metadata(path);
    match image::open(path) {
        Ok(img) => Ok(apply_exif_orientation(img, exif_meta.orientation)),
        Err(orig_err) => {
            if is_raw_or_heif_ext(path) {
                debug!(
                    "Formato RAW/HEIC sem decoder nativo ({}); tentando preview JPEG embutido...",
                    path.display()
                );
                if let Some(preview) = extract_embedded_jpeg_preview(path) {
                    return Ok(apply_exif_orientation(preview, exif_meta.orientation));
                }
                return Err(anyhow::Error::new(UnsupportedFormatError(format!(
                    "Formato sem decodificador nativo e sem preview JPEG embutido: {}",
                    path.display()
                ))));
            }
            Err(orig_err).with_context(|| format!("Falha ao abrir imagem '{}'", path.display()))
        }
    }
}

/// Lê dimensões (já orientadas por EXIF) de forma rápida quando possível.
pub fn read_image_dimensions_oriented(path: &Path) -> Option<(u32, u32)> {
    let exif_meta = read_exif_metadata(path);
    let (w, h) = match image::image_dimensions(path) {
        Ok(d) => d,
        Err(_) if is_raw_or_heif_ext(path) => {
            let p = extract_embedded_jpeg_preview(path)?;
            (p.width(), p.height())
        }
        Err(_) => return None,
    };
    if matches!(exif_meta.orientation, 5..=8) {
        Some((h, w))
    } else {
        Some((w, h))
    }
}

/// Serializa um vetor de embedding `f64` (128-D) em bytes `f32` little-endian (512 bytes) para SQLite BLOB.
pub fn embedding_to_blob(emb: &[f64; 128]) -> Vec<u8> {
    let mut out = Vec::with_capacity(128 * 4);
    for &v in emb {
        out.extend_from_slice(&(v as f32).to_le_bytes());
    }
    out
}

/// Desserializa um BLOB SQLite (`512` bytes `f32` LE) em embedding `f64` (128-D).
pub fn blob_to_embedding(blob: &[u8]) -> Option<[f64; 128]> {
    if blob.len() != 128 * 4 {
        return None;
    }
    let mut emb = [0.0f64; 128];
    let mut norm_sq = 0.0f64;
    #[allow(clippy::chunks_exact_to_as_chunks)]
    for (i, chunk) in blob.chunks_exact(4).enumerate() {
        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
        if !val.is_finite() {
            return None;
        }
        emb[i] = val;
        norm_sq += val * val;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    for v in &mut emb {
        *v /= norm;
    }
    Some(emb)
}
