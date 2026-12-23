//! Detecção de duplicatas exatas (SHA-256) e quase-idênticas (distância de Hamming em dHash),
//! cálculo paralelo com `rayon`, recomendação automática da melhor cópia e exportação segura.

use crate::db::{
    get_all_images, get_duplicate_groups, get_images_for_hashing, get_statistics,
    get_unique_images, init_db, recommend_keeper_id, update_image_duplicate_status,
    update_image_hashes_batch, DuplicateGroup, HashMetadataUpdate, ImageRecord,
};
use crate::image_utils::{open_image_oriented, read_exif_metadata};
use crate::prompt::{open_in_system, prompt_line, select_directory};
use anyhow::Result;
use image::imageops::FilterType;
use log::{debug, error, info, warn};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Debug, Clone)]
pub struct HashBatchResult {
    pub total: usize,
    pub processed: usize,
    pub errors: usize,
    pub duplicate_groups: i64,
    pub duplicate_images_total: i64,
    pub interrupted: bool,
}

#[derive(Debug, Clone)]
pub struct ExportResult {
    pub status: String,
    pub exported_count: usize,
    pub duplicates_avoided: usize,
    pub missing_count: usize,
    pub total_bytes: u64,
    pub destination_dir: Option<String>,
    pub interrupted: bool,
}

/// Calcula o hash SHA-256 exato dos bytes de um arquivo em blocos de 64 KB.
pub fn compute_file_hash(file_path: &Path) -> Option<String> {
    if !file_path.is_file() {
        return None;
    }
    let mut file = match File::open(file_path) {
        Ok(f) => f,
        Err(e) => {
            error!("Erro ao calcular SHA-256 de '{}': {e}", file_path.display());
            return None;
        }
    };
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(e) => {
                error!("Erro ao ler '{}': {e}", file_path.display());
                return None;
            }
        }
    }
    Some(hex::encode(hasher.finalize()))
}

/// Calcula o hash perceptual dHash (64 bits em hexadecimal) da imagem já orientada por EXIF.
/// Em caso de erro de decodificação, retorna `None` (para não misturar SHA-256 com dHash).
pub fn compute_dhash_only(file_path: &Path, hash_size: u32) -> Option<(String, u32, u32)> {
    if !file_path.is_file() {
        return None;
    }
    let img = match open_image_oriented(file_path) {
        Ok(i) => i,
        Err(e) => {
            debug!("Falha ao calcular dHash para '{}': {e}", file_path.display());
            return None;
        }
    };
    let (w, h) = (img.width(), img.height());
    let gray = img
        .grayscale()
        .resize_exact(hash_size + 1, hash_size, FilterType::Lanczos3)
        .to_luma8();

    let mut hex_bits = Vec::with_capacity((hash_size * hash_size) as usize);
    for y in 0..hash_size {
        for x in 0..hash_size {
            let left = gray.get_pixel(x, y)[0];
            let right = gray.get_pixel(x + 1, y)[0];
            hex_bits.push(left > right);
        }
    }

    let hex_len = (hash_size * hash_size / 4) as usize;
    let mut out = String::with_capacity(hex_len);
    for chunk in hex_bits.chunks(4) {
        let mut nibble = 0u8;
        for &b in chunk {
            nibble = (nibble << 1) | u8::from(b);
        }
        out.push(std::char::from_digit(nibble as u32, 16).unwrap_or('0'));
    }
    Some((out, w, h))
}

/// Calcula o hash perceptual dHash (com fallback para SHA-256 para compatibilidade legada).
pub fn compute_perceptual_hash(file_path: &Path, hash_size: u32) -> Option<String> {
    compute_dhash_only(file_path, hash_size)
        .map(|(h, _, _)| h)
        .or_else(|| compute_file_hash(file_path))
}

pub fn compute_image_fingerprint(file_path: &Path, method: &str) -> Option<String> {
    match method.to_lowercase().as_str() {
        "dhash" | "perceptual" => compute_perceptual_hash(file_path, 8),
        _ => compute_file_hash(file_path),
    }
}

/// Calcula a distância de Hamming entre dois dHash hexadecimais de 64 bits.
pub fn dhash_hamming_distance(a: &str, b: &str) -> Option<u32> {
    if a.len() != 16 || b.len() != 16 {
        return None;
    }
    let va = u64::from_str_radix(a, 16).ok()?;
    let vb = u64::from_str_radix(b, 16).ok()?;
    Some((va ^ vb).count_ones())
}

/// Calcula SHA-256, dHash e metadados EXIF em paralelo (`rayon`) e grava em transação única no SQLite.
pub fn calculate_and_store_hashes(
    db_path: &str,
    method: &str,
    force: bool,
    stop_flag: Option<&AtomicBool>,
) -> Result<HashBatchResult> {
    init_db(db_path)?;
    let pending = get_images_for_hashing(db_path, force)?;
    let total = pending.len();

    info!(
        "Iniciando cálculo paralelo de hashes (SHA-256 + dHash + EXIF, modo primário: {}) para {total} imagem(ns)...",
        method.to_uppercase()
    );

    let processed = AtomicUsize::new(0);
    let errors = AtomicUsize::new(0);
    let interrupted = AtomicBool::new(false);
    let use_dhash_primary = matches!(method.to_lowercase().as_str(), "dhash" | "perceptual");

    let updates: Vec<Option<HashMetadataUpdate>> = pending
        .par_iter()
        .map(|row| {
            if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                interrupted.store(true, Ordering::Relaxed);
                return None;
            }
            let path = Path::new(&row.file_path);
            let sha = compute_file_hash(path);
            let dhash_info = compute_dhash_only(path, 8);
            let exif_meta = read_exif_metadata(path);

            let primary_hash = if use_dhash_primary {
                dhash_info.as_ref().map(|(h, _, _)| h.clone()).or_else(|| sha.clone())
            } else {
                sha.clone()
            };

            if primary_hash.is_none() && dhash_info.is_none() {
                errors.fetch_add(1, Ordering::Relaxed);
                warn!(
                    "[ID {}] Não foi possível calcular hash para: {}",
                    row.id, row.file_path
                );
                return None;
            }

            processed.fetch_add(1, Ordering::Relaxed);
            let (dhash, width, height) = match dhash_info {
                Some((dh, w, h)) => (Some(dh), Some(w as i64), Some(h as i64)),
                None => (None, None, None),
            };
            let cam = exif_meta.camera_details();
            Some(HashMetadataUpdate {
                image_id: row.id,
                sha256: primary_hash,
                dhash,
                width,
                height,
                taken_at: exif_meta.taken_at,
                camera_model: if cam.is_empty() { None } else { Some(cam) },
            })
        })
        .collect();

    let concrete_updates: Vec<HashMetadataUpdate> = updates.into_iter().flatten().collect();
    update_image_hashes_batch(db_path, &concrete_updates)?;

    let stats = get_statistics(db_path)?;
    let proc_count = processed.load(Ordering::Relaxed);
    let err_count = errors.load(Ordering::Relaxed);
    let was_interrupted = interrupted.load(Ordering::Relaxed);
    let status_label = if was_interrupted {
        "Cálculo de hashes interrompido"
    } else {
        "Cálculo de hashes concluído"
    };
    info!(
        "{status_label}: {proc_count} processados, {err_count} erros. Duplicatas exatas: {} grupo(s) com {} fotos repetidas.",
        stats.duplicate_groups, stats.duplicate_images_total
    );

    Ok(HashBatchResult {
        total,
        processed: proc_count,
        errors: err_count,
        duplicate_groups: stats.duplicate_groups,
        duplicate_images_total: stats.duplicate_images_total,
        interrupted: was_interrupted,
    })
}

pub fn find_duplicates(db_path: &str) -> Result<Vec<DuplicateGroup>> {
    get_duplicate_groups(db_path)
}

/// Agrupa duplicatas quase idênticas usando distância de Hamming sobre o `dhash` de 64 bits (Union-Find).
pub fn find_near_duplicates(db_path: &str, max_distance: u32) -> Result<Vec<DuplicateGroup>> {
    let all = get_all_images(db_path, None, None, None, None)?;
    let items: Vec<(u64, ImageRecord)> = all
        .into_iter()
        .filter_map(|img| {
            let dh = img.dhash.as_deref()?;
            if dh.len() != 16 {
                return None;
            }
            let val = u64::from_str_radix(dh, 16).ok()?;
            Some((val, img))
        })
        .collect();

    let n = items.len();
    if n < 2 {
        return Ok(Vec::new());
    }

    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for i in 0..n {
        let hi = items[i].0;
        for (j, item_j) in items.iter().enumerate().skip(i + 1) {
            if (hi ^ item_j.0).count_ones() <= max_distance {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }

    let mut clusters: HashMap<usize, Vec<(u64, ImageRecord)>> = HashMap::new();
    for (idx, item) in items.into_iter().enumerate() {
        let r = find(&mut parent, idx);
        clusters.entry(r).or_default().push(item);
    }

    let mut groups: Vec<DuplicateGroup> = clusters
        .into_values()
        .filter(|v| v.len() > 1)
        .map(|mut members| {
            members.sort_by_key(|(_, img)| (img.is_duplicate, img.id));
            let first_hash = format!("{:016x}", members[0].0);
            let images: Vec<ImageRecord> = members.into_iter().map(|(_, i)| i).collect();
            let rec = recommend_keeper_id(&images);
            DuplicateGroup {
                hash: format!("dhash:{first_hash}"),
                count: images.len(),
                recommended_keeper_id: rec,
                images,
            }
        })
        .collect();

    groups.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.hash.cmp(&b.hash)));
    Ok(groups)
}

pub fn set_keeper_in_duplicate_group(
    db_path: &str,
    keeper_id: i64,
    group_images: &[ImageRecord],
) -> Result<()> {
    for img in group_images {
        let is_dup = if img.id == keeper_id { 0 } else { 1 };
        update_image_duplicate_status(db_path, img.id, is_dup)?;
    }
    info!("Grupo de duplicatas atualizado: imagem ID {keeper_id} marcada como principal.");
    Ok(())
}

/// Resolve colisões de nome de arquivo em `dest_dir` preservando a extensão (`foto.jpg`, `foto_2.jpg`, ...).
pub fn unique_target_name(orig_name: &str, used_names: &mut HashMap<String, usize>) -> String {
    let key = orig_name.to_lowercase();
    let count = used_names.entry(key).or_insert(0);
    *count += 1;
    if *count == 1 {
        orig_name.to_string()
    } else {
        let p = Path::new(orig_name);
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or(orig_name);
        match p.extension().and_then(|e| e.to_str()) {
            Some(ext) if !ext.is_empty() => format!("{stem}_{count}.{ext}"),
            _ => format!("{stem}_{count}"),
        }
    }
}

/// Exporta apenas imagens únicas (uma cópia por grupo de duplicatas) para `destination_dir`.
pub fn export_unique_images(
    db_path: &str,
    destination_dir: Option<&Path>,
    open_explorer_on_complete: bool,
    stop_flag: Option<&AtomicBool>,
) -> Result<ExportResult> {
    init_db(db_path)?;

    let unhashed_count = get_images_for_hashing(db_path, false)?.len();
    if unhashed_count > 0 {
        info!("Calculando hashes para {unhashed_count} imagem(ns) antes da exportação...");
        calculate_and_store_hashes(db_path, "sha256", false, stop_flag)?;
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(ExportResult {
                status: "cancelled".to_string(),
                exported_count: 0,
                duplicates_avoided: 0,
                missing_count: 0,
                total_bytes: 0,
                destination_dir: None,
                interrupted: true,
            });
        }
    }

    let unique_images = get_unique_images(db_path)?;
    let total_unique = unique_images.len();
    let total_all = get_statistics(db_path)?.total as usize;
    let duplicates_avoided = total_all.saturating_sub(total_unique);

    if total_unique == 0 {
        warn!("Nenhuma imagem cadastrada no banco para exportar.");
        return Ok(ExportResult {
            status: "empty".to_string(),
            exported_count: 0,
            duplicates_avoided: 0,
            missing_count: 0,
            total_bytes: 0,
            destination_dir: None,
            interrupted: false,
        });
    }

    let dest_buf: PathBuf = match destination_dir {
        Some(p) => p.to_path_buf(),
        None => match select_directory(None, "Selecione a pasta onde salvar as imagens únicas") {
            Some(sel) => PathBuf::from(sel),
            None => {
                info!("Exportação cancelada pelo usuário.");
                return Ok(ExportResult {
                    status: "cancelled".to_string(),
                    exported_count: 0,
                    duplicates_avoided: 0,
                    missing_count: 0,
                    total_bytes: 0,
                    destination_dir: None,
                    interrupted: false,
                });
            }
        },
    };

    fs::create_dir_all(&dest_buf)?;
    let dest_path = dest_buf.canonicalize().unwrap_or(dest_buf);

    info!("{}", "=".repeat(60));
    info!("EXPORTAÇÃO DE IMAGENS ÚNICAS");
    info!("Destino: {}", dest_path.display());
    info!("Imagens únicas a exportar: {total_unique} (Economia: {duplicates_avoided} duplicata(s) descartada(s))");
    info!("{}", "=".repeat(60));

    let mut exported_count = 0usize;
    let mut missing_count = 0usize;
    let mut total_bytes = 0u64;
    let mut used_names = HashMap::new();
    let mut interrupted = false;

    for img in &unique_images {
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            info!("Exportação interrompida pelo usuário.");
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
                .unwrap_or_else(|| "imagem".to_string())
        } else {
            img.file_name.clone()
        };
        let target_name = unique_target_name(&orig_name, &mut used_names);
        let target_file = dest_path.join(&target_name);
        match fs::copy(src, &target_file) {
            Ok(bytes) => {
                total_bytes += bytes;
                exported_count += 1;
            }
            Err(e) => {
                error!(
                    "Erro ao copiar '{}' para '{}': {e}",
                    src.display(),
                    target_file.display()
                );
                missing_count += 1;
            }
        }
    }

    let mb_exported = total_bytes as f64 / (1024.0 * 1024.0);
    let status_label = if interrupted {
        "Exportação interrompida"
    } else {
        "Exportação concluída com sucesso!"
    };
    info!(
        "{status_label} {exported_count} imagem(ns) únicas copiadas ({mb_exported:.2} MB). {duplicates_avoided} duplicata(s) ignoradas."
    );

    if open_explorer_on_complete && !interrupted {
        open_in_system(&dest_path);
    }

    Ok(ExportResult {
        status: if interrupted { "cancelled" } else { "success" }.to_string(),
        exported_count,
        duplicates_avoided,
        missing_count,
        total_bytes,
        destination_dir: Some(dest_path.to_string_lossy().to_string()),
        interrupted,
    })
}

/// Submenu interativo no terminal para gerenciar duplicatas (exatas e quase-idênticas) e exportar únicas.
pub fn run_interactive_duplicates_cli(db_path: &str, max_distance: Option<u32>) -> Result<()> {
    loop {
        let stats = get_statistics(db_path)?;
        println!("\n{}", "=".repeat(65));
        println!(" [*] GERENCIADOR DE IMAGENS DUPLICADAS & EXPORTAÇÃO");
        println!("{}", "=".repeat(65));
        println!(" Total de fotos cadastradas:    {}", stats.total);
        println!(
            " Hashes calculados:             {} SHA-256 | {} dHash",
            stats.hashed_images, stats.dhashed_images
        );
        println!(" Grupos de duplicatas exatas:   {}", stats.duplicate_groups);
        println!(
            " Total de imagens repetidas:    {}",
            stats.duplicate_images_total
        );
        println!("{}", "=".repeat(65));
        println!(" [1] Revisar Duplicatas Exatas (SHA-256)");
        println!(
            " [2] Revisar Duplicatas Quase-Idênticas (dHash Hamming <= {})",
            max_distance.unwrap_or(5)
        );
        println!(" [3] Recalcular/Atualizar Hashes em Paralelo (SHA-256 + dHash + EXIF)");
        println!(" [4] Exportar Imagens Únicas para uma Pasta");
        println!(" [0] Voltar ao Menu Principal");
        println!("{}", "-".repeat(65));

        let Some(choice) = prompt_line("Escolha uma opção [0-4]: ") else {
            break;
        };

        match choice.as_str() {
            "0" => break,
            "1" | "2" => {
                let groups = if choice == "2" {
                    let dist = max_distance.unwrap_or_else(|| {
                        prompt_line("Distância máxima de Hamming (0-16, padrão: 5): ")
                            .and_then(|s| s.parse::<u32>().ok())
                            .unwrap_or(5)
                    });
                    find_near_duplicates(db_path, dist)?
                } else {
                    find_duplicates(db_path)?
                };
                if groups.is_empty() {
                    println!("\n[i] Nenhuma imagem duplicada encontrada no banco de dados!");
                    continue;
                }
                println!("\n[+] {} grupo(s) de duplicatas encontrados.", groups.len());
                for (g_idx, group) in groups.iter().enumerate() {
                    println!("\n{}", "-".repeat(60));
                    let short_hash = &group.hash[..group.hash.len().min(22)];
                    println!(
                        " Grupo {} de {} ({short_hash}...)",
                        g_idx + 1,
                        groups.len()
                    );
                    println!("{}", "-".repeat(60));
                    for (idx, img) in group.images.iter().enumerate() {
                        let tag = if img.is_duplicate == 0 {
                            "[Principal]"
                        } else {
                            "[Duplicata]"
                        };
                        let rec_tag = if group.recommended_keeper_id == Some(img.id) {
                            " [Recomendada]"
                        } else {
                            ""
                        };
                        let dims = match (img.width, img.height) {
                            (Some(w), Some(h)) => format!("{w}x{h}"),
                            _ => "N/D".to_string(),
                        };
                        let kb = img.file_size.unwrap_or(0) as f64 / 1024.0;
                        println!(
                            "  [{}] {tag}{rec_tag} ID: {} | {} ({dims}, {kb:.1} KB)",
                            idx + 1,
                            img.id,
                            img.file_name
                        );
                        println!("      Caminho: {}", img.file_path);
                    }
                    println!("\n Opções:");
                    println!("  [1-N] Escolher qual imagem manter como Principal");
                    println!("  [r]   Aceitar recomendada automaticamente");
                    println!("  [p]   Pular para o próximo grupo");
                    println!("  [s]   Sair da revisão");

                    let Some(c) = prompt_line("Escolha a opção: ") else {
                        break;
                    };
                    let c = c.to_lowercase();
                    if c == "s" {
                        break;
                    } else if c == "r" {
                        if let Some(rec_id) = group.recommended_keeper_id {
                            set_keeper_in_duplicate_group(db_path, rec_id, &group.images)?;
                            println!("[OK] Imagem recomendada (ID {rec_id}) definida como principal.");
                        }
                    } else if c == "p" || c.is_empty() {
                        continue;
                    } else if let Ok(num) = c.parse::<usize>() {
                        if num >= 1 && num <= group.images.len() {
                            let chosen = &group.images[num - 1];
                            set_keeper_in_duplicate_group(db_path, chosen.id, &group.images)?;
                            println!("[OK] Foto '{}' definida como principal.", chosen.file_name);
                        }
                    }
                }
            }
            "3" => {
                println!("\nIniciando cálculo paralelo de hashes (SHA-256 + dHash + EXIF)...");
                calculate_and_store_hashes(db_path, "sha256", true, None)?;
                println!("[OK] Hashes e metadados atualizados com sucesso!");
            }
            "4" => {
                export_unique_images(db_path, None, true, None)?;
            }
            _ => println!("Opção inválida."),
        }
    }
    Ok(())
}
