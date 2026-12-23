//! Organização e exportação de imagens por regras (`date`, `person`, `type`, `flat`)
//! com suporte a `--dry-run`, modos `copy`/`move`/`hardlink`/`symlink` e manifesto para desfazer (`undo`).

use crate::db::{
    get_all_images, get_unique_images, init_db, parse_people_list, update_image_file_path,
    ImageRecord,
};
use crate::duplicate_finder::unique_target_name;
use crate::image_utils::read_exif_metadata;
use anyhow::{bail, Context, Result};
use chrono::Local;
use log::{error, info, warn};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrganizeRule {
    Date,
    Person,
    Type,
    Flat,
}

impl OrganizeRule {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "date" | "data" => Ok(Self::Date),
            "person" | "pessoa" => Ok(Self::Person),
            "type" | "tipo" => Ok(Self::Type),
            "flat" | "pasta" => Ok(Self::Flat),
            other => bail!("Regra de organização inválida: '{other}' (use date, person, type ou flat)."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TransferMode {
    Copy,
    Move,
    Hardlink,
    Symlink,
}

impl TransferMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "copy" | "copiar" => Ok(Self::Copy),
            "move" | "mover" => Ok(Self::Move),
            "hardlink" | "hard" => Ok(Self::Hardlink),
            "symlink" | "sym" => Ok(Self::Symlink),
            other => bail!("Modo inválido: '{other}' (use copy, move, hardlink ou symlink)."),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrganizeOptions {
    pub destination: PathBuf,
    pub rule: OrganizeRule,
    pub mode: TransferMode,
    pub only_unique: bool,
    pub dry_run: bool,
    pub manifest_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrganizeAction {
    pub image_id: i64,
    pub source: String,
    pub destination: String,
    pub mode: TransferMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoManifest {
    pub created_at: String,
    pub db_path: String,
    pub destination_root: String,
    pub rule: OrganizeRule,
    pub mode: TransferMode,
    pub actions: Vec<OrganizeAction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrganizeSummary {
    pub dry_run: bool,
    pub total_candidates: usize,
    pub applied: usize,
    pub missing: usize,
    pub errors: usize,
    pub interrupted: bool,
    pub manifest_path: Option<String>,
    pub preview: Vec<OrganizeAction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoSummary {
    pub reverted: usize,
    pub errors: usize,
}

fn sanitize_folder_name(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "desconhecido".to_string()
    } else {
        trimmed.to_string()
    }
}

fn target_subdir(img: &ImageRecord, rule: OrganizeRule) -> PathBuf {
    match rule {
        OrganizeRule::Flat => PathBuf::new(),
        OrganizeRule::Type => {
            let folder = match img.image_type.as_str() {
                "photo" => "fotos",
                "screenshot" => "prints",
                "icon_or_graphic" => "icones",
                "other" => "outros",
                _ => "nao_classificadas",
            };
            PathBuf::from(folder)
        }
        OrganizeRule::Person => {
            let people = parse_people_list(img.people_present.as_deref());
            if let Some(first) = people.first() {
                PathBuf::from(sanitize_folder_name(first))
            } else {
                PathBuf::from("sem_pessoas")
            }
        }
        OrganizeRule::Date => {
            let taken = img
                .taken_at
                .clone()
                .or_else(|| read_exif_metadata(Path::new(&img.file_path)).taken_at);
            if let Some(dt) = taken {
                if dt.len() >= 7 {
                    let year = &dt[0..4];
                    let month = &dt[5..7];
                    if year.chars().all(|c| c.is_ascii_digit())
                        && month.chars().all(|c| c.is_ascii_digit())
                    {
                        return PathBuf::from(year).join(month);
                    }
                }
            }
            PathBuf::from("sem_data")
        }
    }
}

fn apply_transfer(src: &Path, dst: &Path, mode: TransferMode) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    match mode {
        TransferMode::Copy => {
            fs::copy(src, dst)?;
        }
        TransferMode::Move => {
            if fs::rename(src, dst).is_err() {
                fs::copy(src, dst)?;
                fs::remove_file(src)?;
            }
        }
        TransferMode::Hardlink => {
            fs::hard_link(src, dst)?;
        }
        TransferMode::Symlink => {
            #[cfg(unix)]
            std::os::unix::fs::symlink(src, dst)?;
            #[cfg(windows)]
            std::os::windows::fs::symlink_file(src, dst)?;
        }
    }
    Ok(())
}

/// Organiza ou exporta o acervo conforme `opts`, gravando um manifesto JSON para desfazer (`undo`).
pub fn organize_images(
    db_path: &str,
    opts: &OrganizeOptions,
    stop_flag: Option<&AtomicBool>,
) -> Result<OrganizeSummary> {
    init_db(db_path)?;
    let images = if opts.only_unique {
        get_unique_images(db_path)?
    } else {
        get_all_images(db_path, None, None, None, None)?
    };

    let dest_root = if opts.dry_run {
        opts.destination.clone()
    } else {
        fs::create_dir_all(&opts.destination)?;
        opts.destination
            .canonicalize()
            .unwrap_or_else(|_| opts.destination.clone())
    };

    info!("{}", "=".repeat(60));
    info!(
        "ORGANIZAÇÃO DO ACERVO ({})",
        if opts.dry_run { "DRY-RUN" } else { "EXECUÇÃO" }
    );
    info!("Destino: {} | Regra: {:?} | Modo: {:?}", dest_root.display(), opts.rule, opts.mode);
    info!("Imagens candidatas: {} (Apenas únicas: {})", images.len(), opts.only_unique);
    info!("{}", "=".repeat(60));

    let mut used_per_dir: HashMap<PathBuf, HashMap<String, usize>> = HashMap::new();
    let mut actions = Vec::new();
    let mut missing = 0usize;
    let mut errors = 0usize;
    let mut interrupted = false;

    for img in &images {
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            info!("Organização interrompida pelo usuário.");
            interrupted = true;
            break;
        }
        let src = Path::new(&img.file_path);
        if !src.is_file() {
            warn!("Arquivo fonte ausente: {}", img.file_path);
            missing += 1;
            continue;
        }

        let subdir = target_subdir(img, opts.rule);
        let used = used_per_dir.entry(subdir.clone()).or_default();
        let orig_name = if img.file_name.is_empty() {
            src.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "imagem".to_string())
        } else {
            img.file_name.clone()
        };
        let target_name = unique_target_name(&orig_name, used);
        let dst = dest_root.join(&subdir).join(&target_name);

        let action = OrganizeAction {
            image_id: img.id,
            source: img.file_path.clone(),
            destination: dst.to_string_lossy().to_string(),
            mode: opts.mode,
        };

        if opts.dry_run {
            info!("[DRY-RUN] {} -> {}", src.display(), dst.display());
            actions.push(action);
            continue;
        }

        match apply_transfer(src, &dst, opts.mode) {
            Ok(()) => {
                if opts.mode == TransferMode::Move {
                    let _ = update_image_file_path(
                        db_path,
                        img.id,
                        &action.destination,
                        &target_name,
                        None,
                    );
                }
                actions.push(action);
            }
            Err(e) => {
                error!(
                    "Falha ao transferir '{}' -> '{}': {e}",
                    src.display(),
                    dst.display()
                );
                errors += 1;
            }
        }
    }

    let manifest_path = if !opts.dry_run && !actions.is_empty() {
        let m_path = opts.manifest_path.clone().unwrap_or_else(|| {
            dest_root.join(format!(
                "imagesorter_manifest_{}.json",
                Local::now().format("%Y%m%d_%H%M%S")
            ))
        });
        let manifest = UndoManifest {
            created_at: Local::now().to_rfc3339(),
            db_path: db_path.to_string(),
            destination_root: dest_root.to_string_lossy().to_string(),
            rule: opts.rule,
            mode: opts.mode,
            actions: actions.clone(),
        };
        let json = serde_json::to_string_pretty(&manifest)?;
        fs::write(&m_path, json)?;
        info!("Manifesto para desfazer salvo em: {}", m_path.display());
        Some(m_path.to_string_lossy().to_string())
    } else {
        None
    };

    let preview = actions.iter().take(50).cloned().collect();
    let applied = actions.len();
    info!(
        "Organização concluída: {applied} ação(ões), {missing} ausente(s), {errors} erro(s)."
    );

    Ok(OrganizeSummary {
        dry_run: opts.dry_run,
        total_candidates: images.len(),
        applied,
        missing,
        errors,
        interrupted,
        manifest_path,
        preview,
    })
}

/// Desfaz uma organização anterior a partir do manifesto JSON gerado por `organize`.
pub fn undo_organize(manifest_path: &Path, db_override: Option<&str>) -> Result<UndoSummary> {
    let raw = fs::read_to_string(manifest_path)
        .with_context(|| format!("Falha ao ler manifesto '{}'", manifest_path.display()))?;
    let manifest: UndoManifest = serde_json::from_str(&raw)
        .with_context(|| format!("Manifesto inválido '{}'", manifest_path.display()))?;
    let db_path = db_override.unwrap_or(&manifest.db_path);

    let mut reverted = 0usize;
    let mut errors = 0usize;
    for action in manifest.actions.iter().rev() {
        let src = Path::new(&action.source);
        let dst = Path::new(&action.destination);
        let res: Result<()> = match action.mode {
            TransferMode::Move => {
                if dst.exists() {
                    if let Some(parent) = src.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    if fs::rename(dst, src).is_err() {
                        fs::copy(dst, src)?;
                        fs::remove_file(dst)?;
                    }
                    let fname = src
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default();
                    let _ = update_image_file_path(db_path, action.image_id, &action.source, &fname, None);
                }
                Ok(())
            }
            TransferMode::Copy | TransferMode::Hardlink | TransferMode::Symlink => {
                if dst.exists() || dst.symlink_metadata().is_ok() {
                    fs::remove_file(dst)?;
                }
                Ok(())
            }
        };
        match res {
            Ok(()) => reverted += 1,
            Err(e) => {
                error!("Falha ao reverter '{}': {e}", dst.display());
                errors += 1;
            }
        }
    }

    info!("Undo concluído: {reverted} item(ns) revertido(s), {errors} erro(s).");
    Ok(UndoSummary { reverted, errors })
}
