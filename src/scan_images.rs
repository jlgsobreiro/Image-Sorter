//! Varredura recursiva de discos e diretórios para indexação de imagens no SQLite.

use crate::db::{get_statistics, init_db, insert_images_batch, NewImageRecord};
use crate::prompt::prompt_line;
use anyhow::{bail, Result};
use log::{debug, info, warn};
use regex::Regex;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use walkdir::WalkDir;

pub const DEFAULT_IMAGE_EXTENSIONS: &[&str] = &[
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif", ".heic", ".heif", ".avif",
    ".raw", ".cr2", ".nef", ".arw", ".dng",
];

#[derive(Debug, Clone)]
pub struct ScanResult {
    pub scanned_files: usize,
    pub images_found: usize,
    pub new_inserted: usize,
    pub elapsed_seconds: u64,
    pub interrupted: bool,
}

fn normalize_extensions(extensions: Option<&[String]>) -> HashSet<String> {
    match extensions {
        Some(list) if !list.is_empty() => list
            .iter()
            .map(|e| {
                let lower = e.trim().to_lowercase();
                if lower.starts_with('.') {
                    lower
                } else {
                    format!(".{lower}")
                }
            })
            .collect(),
        _ => DEFAULT_IMAGE_EXTENSIONS
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    }
}

fn abs_path_string(path: &Path) -> String {
    std::path::absolute(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_string()
}

/// Percorre recursivamente `root_path`, identifica imagens e grava seus caminhos no SQLite em lotes.
pub fn scan_and_save_images(
    root_path: &Path,
    db_path: &str,
    extensions: Option<&[String]>,
    batch_size: usize,
    stop_flag: Option<&AtomicBool>,
) -> Result<ScanResult> {
    let valid_extensions = normalize_extensions(extensions);
    let batch_size = batch_size.max(1);

    let root = root_path
        .canonicalize()
        .unwrap_or_else(|_| root_path.to_path_buf());
    if !root.exists() {
        bail!("O caminho especificado não existe: {}", root_path.display());
    }

    init_db(db_path)?;

    let mut total_scanned_files = 0usize;
    let mut total_images_found = 0usize;
    let mut total_new_inserted = 0usize;
    let mut total_errors = 0usize;
    let mut batch: Vec<NewImageRecord> = Vec::with_capacity(batch_size.min(4096));
    let mut interrupted = false;

    let start = Instant::now();
    let mut ext_sorted: Vec<&str> = valid_extensions.iter().map(|s| s.as_str()).collect();
    ext_sorted.sort_unstable();
    info!("Iniciando varredura em: {}", root.display());
    info!(
        "Extensões monitoradas ({}): {}",
        ext_sorted.len(),
        ext_sorted.join(", ")
    );
    info!("Banco de dados SQLite de destino: {}", abs_path_string(Path::new(db_path)));
    info!("Tamanho do lote de inserção: {batch_size}");

    for entry_res in WalkDir::new(&root).into_iter() {
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            info!("Varredura interrompida pelo usuário.");
            interrupted = true;
            break;
        }

        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                total_errors += 1;
                warn!("Permissão negada ou erro ao acessar pasta: {err}");
                continue;
            }
        };

        if !entry.file_type().is_file() {
            continue;
        }

        total_scanned_files += 1;
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{}", e.to_lowercase()))
            .unwrap_or_default();

        if !valid_extensions.contains(&ext) {
            continue;
        }

        total_images_found += 1;
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let file_size = entry.metadata().ok().map(|m| m.len() as i64);
        let full_path = abs_path_string(path);

        debug!("Imagem encontrada [{total_images_found}]: {full_path}");
        batch.push(NewImageRecord {
            file_path: full_path,
            file_name,
            file_size,
        });

        if batch.len() >= batch_size {
            info!("Gravando lote de {} imagens no banco de dados...", batch.len());
            let inserted = insert_images_batch(db_path, &batch)?;
            total_new_inserted += inserted;
            batch.clear();
            let elapsed = start.elapsed().as_secs_f64();
            info!(
                "Progresso: {total_images_found} imagens encontradas | {total_new_inserted} novas cadastradas | {total_scanned_files} arquivos analisados ({elapsed:.1}s)"
            );
        }
    }

    if !batch.is_empty() {
        info!(
            "Gravando lote final de {} imagens no banco de dados...",
            batch.len()
        );
        let inserted = insert_images_batch(db_path, &batch)?;
        total_new_inserted += inserted;
        batch.clear();
    }

    let elapsed = start.elapsed().as_secs_f64();
    let stats = get_statistics(db_path)?;
    info!("{}", "=".repeat(60));
    info!(
        "{}",
        if interrupted {
            "VARREDURA INTERROMPIDA"
        } else {
            "RESUMO DA VARREDURA CONCLUÍDA"
        }
    );
    info!(" - Tempo total gasto: {elapsed:.2} segundos");
    info!(" - Arquivos totais verificados: {total_scanned_files}");
    info!(" - Imagens encontradas: {total_images_found}");
    info!(" - Novas imagens adicionadas ao banco: {total_new_inserted}");
    if total_errors > 0 {
        info!(" - Erros de acesso ignorados: {total_errors}");
    }
    info!(
        " - Total acumulado no banco: {} (Pendentes: {}, Processadas: {}, Erros: {})",
        stats.total, stats.pending, stats.processed, stats.errors
    );
    info!("{}", "=".repeat(60));

    Ok(ScanResult {
        scanned_files: total_scanned_files,
        images_found: total_images_found,
        new_inserted: total_new_inserted,
        elapsed_seconds: elapsed as u64,
        interrupted,
    })
}

/// Retorna as unidades/discos disponíveis no Windows ou `/` no Unix.
pub fn get_available_drives() -> Vec<String> {
    #[cfg(target_os = "windows")]
    {
        let mut drives = Vec::new();
        for letter in b'A'..=b'Z' {
            let root = format!("{}:\\", letter as char);
            if Path::new(&root).exists() {
                drives.push(root);
            }
        }
        drives
    }
    #[cfg(not(target_os = "windows"))]
    {
        vec!["/".to_string()]
    }
}

/// Configuração interativa guiada no terminal para varredura de imagens.
pub fn interactive_scan_prompt(db_path: &str) -> Result<Option<ScanResult>> {
    println!("\n{}", "=".repeat(60));
    println!(" [*] VARREDURA INTERATIVA DE IMAGENS");
    println!("{}", "=".repeat(60));

    let current_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let drives = get_available_drives();
    println!("Diretório atual: {}", current_dir.display());
    if !drives.is_empty() {
        println!("Discos detectados: {}", drives.join(", "));
    }

    let chosen_path = loop {
        let prompt = format!(
            "Digite o caminho do diretório ou disco a escanear [Padrão: {}]: ",
            current_dir.display()
        );
        let Some(input) = prompt_line(&prompt) else {
            println!("\nOperação cancelada pelo usuário.");
            return Ok(None);
        };
        let cand = if input.is_empty() {
            current_dir.clone()
        } else {
            PathBuf::from(input.trim_matches('"').trim_matches('\''))
        };
        if cand.exists() {
            break cand;
        }
        println!(
            "[!] Caminho não encontrado: '{}'. Por favor, tente novamente.\n",
            cand.display()
        );
    };

    println!("\n[OK] Caminho selecionado: {}", abs_path_string(&chosen_path));
    println!("\nOpções de extensões:");
    println!(" 1. Todas as extensões suportadas padrão (JPG, PNG, WEBP, GIF, RAW, HEIC, etc.) [Recomendado]");
    println!(" 2. Definir extensões personalizadas (ex: jpg, png, webp)");

    let Some(ext_choice) = prompt_line("Escolha uma opção [1/2, Padrão: 1]: ") else {
        println!("\nOperação cancelada.");
        return Ok(None);
    };

    let mut custom_exts: Option<Vec<String>> = None;
    if ext_choice == "2" {
        let Some(raw) = prompt_line(
            "Digite as extensões separadas por espaço ou vírgula (ex: jpg png webp): ",
        ) else {
            println!("\nOperação cancelada.");
            return Ok(None);
        };
        if !raw.is_empty() {
            let sep = Regex::new(r"[,\s]+").expect("regex válida");
            let list: Vec<String> = sep
                .split(&raw)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .collect();
            if !list.is_empty() {
                custom_exts = Some(list);
            }
        }
    }

    let batch_size = prompt_line("Tamanho do lote de inserção [Padrão: 1000]: ")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1000);

    println!("\nIniciando varredura...");
    let res = scan_and_save_images(
        &chosen_path,
        db_path,
        custom_exts.as_deref(),
        batch_size,
        None,
    )?;
    Ok(Some(res))
}
