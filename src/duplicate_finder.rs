//! Detecção de duplicatas via hash SHA-256 (exato) ou dHash (perceptual)
//! e exportação segura de imagens únicas.

use crate::db::{
    get_duplicate_groups, get_images_for_hashing, get_statistics, get_unique_images, init_db,
    update_image_duplicate_status, update_image_hash, DuplicateGroup, ImageRecord,
};
use crate::prompt::{open_in_system, prompt_line, select_directory};
use anyhow::Result;
use image::imageops::FilterType;
use log::{debug, error, info, warn};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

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

/// Calcula o hash perceptual dHash (64 bits em hexadecimal) da imagem.
/// Em caso de erro de decodificação, faz fallback para SHA-256 exato.
pub fn compute_perceptual_hash(file_path: &Path, hash_size: u32) -> Option<String> {
    if !file_path.is_file() {
        return None;
    }
    let img = match image::open(file_path) {
        Ok(i) => i,
        Err(e) => {
            debug!("Falha ao calcular dHash para '{}': {e}", file_path.display());
            return compute_file_hash(file_path);
        }
    };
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
    Some(out)
}

pub fn compute_image_fingerprint(file_path: &Path, method: &str) -> Option<String> {
    match method.to_lowercase().as_str() {
        "dhash" | "perceptual" => compute_perceptual_hash(file_path, 8),
        _ => compute_file_hash(file_path),
    }
}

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
        "Iniciando cálculo de hashes ({}) para {total} imagem(ns)...",
        method.to_uppercase()
    );

    let mut processed = 0usize;
    let mut errors = 0usize;
    let mut interrupted = false;

    for row in &pending {
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            info!("Cálculo de hashes interrompido pelo usuário.");
            interrupted = true;
            break;
        }
        if let Some(h) = compute_image_fingerprint(Path::new(&row.file_path), method) {
            update_image_hash(db_path, row.id, &h)?;
            processed += 1;
        } else {
            errors += 1;
            warn!(
                "[ID {}] Não foi possível calcular hash para: {}",
                row.id, row.file_path
            );
        }
    }

    let stats = get_statistics(db_path)?;
    let status_label = if interrupted {
        "Cálculo de hashes interrompido"
    } else {
        "Cálculo de hashes concluído"
    };
    info!(
        "{status_label}: {processed} processados, {errors} erros. Duplicatas detectadas: {} grupo(s) com {} fotos repetidas.",
        stats.duplicate_groups, stats.duplicate_images_total
    );

    Ok(HashBatchResult {
        total,
        processed,
        errors,
        duplicate_groups: stats.duplicate_groups,
        duplicate_images_total: stats.duplicate_images_total,
        interrupted,
    })
}

pub fn find_duplicates(db_path: &str) -> Result<Vec<DuplicateGroup>> {
    get_duplicate_groups(db_path)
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

/// Submenu interativo no terminal para gerenciar duplicatas e exportar fotos únicas.
pub fn run_interactive_duplicates_cli(db_path: &str) -> Result<()> {
    loop {
        let stats = get_statistics(db_path)?;
        println!("\n{}", "=".repeat(65));
        println!(" [*] GERENCIADOR DE IMAGENS DUPLICADAS & EXPORTAÇÃO");
        println!("{}", "=".repeat(65));
        println!(" Total de fotos cadastradas:    {}", stats.total);
        println!(" Fotos com hash calculado:      {}", stats.hashed_images);
        println!(" Grupos de duplicatas:          {}", stats.duplicate_groups);
        println!(
            " Total de imagens repetidas:    {}",
            stats.duplicate_images_total
        );
        println!("{}", "=".repeat(65));
        println!(" [1] Ciclar e Revisar Grupos de Duplicatas no Terminal (CLI)");
        println!(" [2] Recalcular/Atualizar Hashes de Todas as Imagens (SHA-256)");
        println!(" [3] Recalcular/Atualizar Hashes Perceptuais (dHash)");
        println!(" [4] Exportar Imagens Únicas para uma Pasta");
        println!(" [0] Voltar ao Menu Principal");
        println!("{}", "-".repeat(65));

        let Some(choice) = prompt_line("Escolha uma opção [0-4]: ") else {
            break;
        };

        match choice.as_str() {
            "0" => break,
            "1" => {
                let groups = find_duplicates(db_path)?;
                if groups.is_empty() {
                    println!("\n[i] Nenhuma imagem duplicada encontrada no banco de dados!");
                    continue;
                }
                println!("\n[+] {} grupo(s) de duplicatas encontrados.", groups.len());
                for (g_idx, group) in groups.iter().enumerate() {
                    println!("\n{}", "-".repeat(60));
                    let short_hash = &group.hash[..group.hash.len().min(16)];
                    println!(
                        " Grupo {} de {} (Hash: {short_hash}...)",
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
                        let kb = img.file_size.unwrap_or(0) as f64 / 1024.0;
                        println!("  [{}] {tag} ID: {} | {}", idx + 1, img.id, img.file_name);
                        println!("      Caminho: {}", img.file_path);
                        println!("      Tamanho: {kb:.1} KB");
                    }
                    println!("\n Opções:");
                    println!("  [1-N] Escolher qual imagem manter como Principal");
                    println!("  [p]   Pular para o próximo grupo");
                    println!("  [s]   Sair da revisão");

                    let Some(c) = prompt_line("Escolha a opção: ") else {
                        break;
                    };
                    let c = c.to_lowercase();
                    if c == "s" {
                        break;
                    } else if c == "p" || c.is_empty() {
                        continue;
                    } else if let Ok(num) = c.parse::<usize>() {
                        if num >= 1 && num <= group.images.len() {
                            let chosen = &group.images[num - 1];
                            set_keeper_in_duplicate_group(db_path, chosen.id, &group.images)?;
                            println!(
                                "[OK] Foto '{}' definida como principal.",
                                chosen.file_name
                            );
                        }
                    }
                }
            }
            "2" => {
                println!("\nIniciando cálculo de hashes SHA-256...");
                calculate_and_store_hashes(db_path, "sha256", true, None)?;
                println!("[OK] Hashes SHA-256 atualizados com sucesso!");
            }
            "3" => {
                println!("\nIniciando cálculo de hashes perceptuais dHash...");
                calculate_and_store_hashes(db_path, "dhash", true, None)?;
                println!("[OK] Hashes dHash atualizados com sucesso!");
            }
            "4" => {
                export_unique_images(db_path, None, true, None)?;
            }
            _ => println!("Opção inválida."),
        }
    }
    Ok(())
}
