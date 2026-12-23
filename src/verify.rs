//! Verificação de integridade de caminhos no SQLite, reconciliação de arquivos movidos
//! via SHA-256 e limpeza opcional (`--prune`) de registros quebrados.

use crate::db::{delete_image_by_id, get_all_images, init_db, update_image_file_path};
use crate::duplicate_finder::compute_file_hash;
use crate::scan_images::DEFAULT_IMAGE_EXTENSIONS;
use anyhow::Result;
use log::{info, warn};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifySummary {
    pub total_checked: usize,
    pub existing: usize,
    pub missing: usize,
    pub reconciled: usize,
    pub pruned: usize,
    pub missing_paths: Vec<String>,
}

/// Verifica todos os caminhos cadastrados no banco.
/// Se `reconcile_dir` for informado, tenta localizar arquivos movidos comparando SHA-256.
/// Se `prune` for `true`, remove do banco os registros que continuarem ausentes.
pub fn verify_and_prune(
    db_path: &str,
    reconcile_dir: Option<&Path>,
    prune: bool,
) -> Result<VerifySummary> {
    init_db(db_path)?;
    let all = get_all_images(db_path, None, None, None, None)?;
    let total_checked = all.len();

    let mut existing = 0usize;
    let mut missing_records = Vec::new();
    for img in all {
        if Path::new(&img.file_path).is_file() {
            existing += 1;
        } else {
            missing_records.push(img);
        }
    }

    let mut reconciled = 0usize;
    let mut pruned = 0usize;
    let mut still_missing = Vec::new();

    if !missing_records.is_empty() {
        let mut disk_by_sha: HashMap<String, PathBuf> = HashMap::new();
        if let Some(dir) = reconcile_dir {
            if dir.exists() {
                info!(
                    "Indexando hashes em '{}' para reconciliar {} arquivo(s) ausente(s)...",
                    dir.display(),
                    missing_records.len()
                );
                let exts: HashSet<String> = DEFAULT_IMAGE_EXTENSIONS
                    .iter()
                    .map(|e| e.trim_start_matches('.').to_string())
                    .collect();
                let candidates: Vec<PathBuf> = WalkDir::new(dir)
                    .into_iter()
                    .filter_map(|e| e.ok())
                    .filter(|e| e.file_type().is_file())
                    .filter(|e| {
                        e.path()
                            .extension()
                            .and_then(|x| x.to_str())
                            .is_some_and(|x| exts.contains(&x.to_lowercase()))
                    })
                    .map(|e| e.path().to_path_buf())
                    .collect();

                let hashed: Vec<(String, PathBuf)> = candidates
                    .par_iter()
                    .filter_map(|p| compute_file_hash(p).map(|h| (h, p.clone())))
                    .collect();
                for (h, p) in hashed {
                    disk_by_sha.entry(h).or_insert(p);
                }
            }
        }

        for img in missing_records {
            if let Some(ref h) = img.image_hash {
                if let Some(new_path) = disk_by_sha.get(h) {
                    let abs_str = std::path::absolute(new_path)
                        .unwrap_or_else(|_| new_path.clone())
                        .to_string_lossy()
                        .to_string();
                    let new_name = new_path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| img.file_name.clone());
                    let new_size = std::fs::metadata(new_path).ok().map(|m| m.len() as i64);
                    update_image_file_path(db_path, img.id, &abs_str, &new_name, new_size)?;
                    info!(
                        "[ID {}] Reconciliado: '{}' -> '{abs_str}'",
                        img.id, img.file_path
                    );
                    reconciled += 1;
                    continue;
                }
            }

            if prune {
                delete_image_by_id(db_path, img.id)?;
                warn!("[ID {}] Removido do banco (ausente): {}", img.id, img.file_path);
                pruned += 1;
            } else {
                still_missing.push(img.file_path);
            }
        }
    }

    let missing = still_missing.len();
    info!(
        "Verificação concluída: {total_checked} checada(s), {existing} existente(s), {reconciled} reconciliada(s), {pruned} removida(s), {missing} ainda ausente(s)."
    );

    Ok(VerifySummary {
        total_checked,
        existing,
        missing,
        reconciled,
        pruned,
        missing_paths: still_missing.into_iter().take(100).collect(),
    })
}
