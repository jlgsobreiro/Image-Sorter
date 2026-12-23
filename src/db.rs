//! Módulo de banco de dados SQLite para o ImageSorter.
//! Mantém compatibilidade total com o esquema `images.db` da versão Python,
//! incluindo migrações incrementais seguras.

use anyhow::{Context, Result};
use log::{debug, info};
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const DEFAULT_DB_PATH: &str = "images.db";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRecord {
    pub id: i64,
    pub file_path: String,
    pub file_name: String,
    pub file_size: Option<i64>,
    pub status: String,
    pub description: Option<String>,
    pub people_present: Option<String>,
    pub model_used: Option<String>,
    pub error_message: Option<String>,
    pub image_hash: Option<String>,
    pub is_duplicate: i64,
    pub image_type: String,
    pub created_at: Option<String>,
    pub processed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewImageRecord {
    pub file_path: String,
    pub file_name: String,
    pub file_size: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnownPerson {
    pub id: i64,
    pub person_label: String,
    pub description: String,
    pub first_seen_image_id: Option<i64>,
    pub face_crop_path: Option<String>,
    pub face_bbox: Option<String>,
    pub created_at: Option<String>,
    pub first_seen_file_path: Option<String>,
    pub first_seen_file_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeopleSummary {
    pub person: KnownPerson,
    pub photo_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateGroup {
    pub hash: String,
    pub count: usize,
    pub images: Vec<ImageRecord>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatabaseStats {
    pub total: i64,
    pub processed: i64,
    pub pending: i64,
    pub errors: i64,
    pub known_people: i64,
    pub hashed_images: i64,
    pub duplicate_groups: i64,
    pub duplicate_images_total: i64,
    pub photos_count: i64,
    pub screenshots_count: i64,
    pub icons_count: i64,
    pub other_types_count: i64,
    pub unclassified_count: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImageTypeStats {
    pub photo: i64,
    pub screenshot: i64,
    pub icon_or_graphic: i64,
    pub other: i64,
    pub unclassified: i64,
    pub total: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenameResult {
    pub action: String,
    pub affected_images: usize,
    pub old_label: String,
    pub new_label: String,
}

fn row_to_image(row: &Row<'_>) -> rusqlite::Result<ImageRecord> {
    let image_type: Option<String> = row.get("image_type")?;
    let is_duplicate: Option<i64> = row.get("is_duplicate")?;
    let status: Option<String> = row.get("status")?;
    Ok(ImageRecord {
        id: row.get("id")?,
        file_path: row.get("file_path")?,
        file_name: row.get("file_name")?,
        file_size: row.get("file_size")?,
        status: status.unwrap_or_else(|| "pending".to_string()),
        description: row.get("description")?,
        people_present: row.get("people_present")?,
        model_used: row.get("model_used")?,
        error_message: row.get("error_message")?,
        image_hash: row.get("image_hash")?,
        is_duplicate: is_duplicate.unwrap_or(0),
        image_type: image_type.unwrap_or_else(|| "unclassified".to_string()),
        created_at: row.get("created_at")?,
        processed_at: row.get("processed_at")?,
    })
}

/// Abre uma conexão SQLite (criando diretórios pai caso necessário).
pub fn get_connection(db_path: &str) -> Result<Connection> {
    if db_path != ":memory:" {
        if let Some(parent) = Path::new(db_path).parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("Falha ao criar diretório do banco: {}", parent.display())
                })?;
            }
        }
    }
    let conn = Connection::open(db_path)
        .with_context(|| format!("Falha ao abrir banco SQLite em '{db_path}'"))?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    Ok(conn)
}

fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table});"))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    let mut cols = HashSet::new();
    for r in rows {
        cols.insert(r?);
    }
    Ok(cols)
}

/// Inicializa o esquema do banco ou aplica migrações incrementais seguras.
pub fn init_db(db_path: &str) -> Result<()> {
    let conn = get_connection(db_path)?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT UNIQUE NOT NULL,
            file_name TEXT NOT NULL,
            file_size INTEGER,
            status TEXT DEFAULT 'pending',
            description TEXT,
            people_present TEXT,
            model_used TEXT,
            error_message TEXT,
            image_hash TEXT,
            is_duplicate INTEGER DEFAULT 0,
            image_type TEXT DEFAULT 'unclassified',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            processed_at TIMESTAMP
        );",
    )?;

    let img_cols = table_columns(&conn, "images")?;
    if !img_cols.contains("people_present") {
        conn.execute("ALTER TABLE images ADD COLUMN people_present TEXT;", [])?;
        info!("Coluna 'people_present' adicionada à tabela 'images' com sucesso.");
    }
    if !img_cols.contains("image_hash") {
        conn.execute("ALTER TABLE images ADD COLUMN image_hash TEXT;", [])?;
        info!("Coluna 'image_hash' adicionada à tabela 'images' com sucesso.");
    }
    if !img_cols.contains("is_duplicate") {
        conn.execute(
            "ALTER TABLE images ADD COLUMN is_duplicate INTEGER DEFAULT 0;",
            [],
        )?;
        info!("Coluna 'is_duplicate' adicionada à tabela 'images' com sucesso.");
    }
    if !img_cols.contains("image_type") {
        conn.execute(
            "ALTER TABLE images ADD COLUMN image_type TEXT DEFAULT 'unclassified';",
            [],
        )?;
        info!("Coluna 'image_type' adicionada à tabela 'images' com sucesso.");
    }

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS known_people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_label TEXT UNIQUE NOT NULL,
            description TEXT NOT NULL,
            first_seen_image_id INTEGER,
            face_crop_path TEXT,
            face_bbox TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (first_seen_image_id) REFERENCES images(id)
        );",
    )?;

    let kp_cols = table_columns(&conn, "known_people")?;
    if !kp_cols.contains("face_crop_path") {
        conn.execute("ALTER TABLE known_people ADD COLUMN face_crop_path TEXT;", [])?;
        info!("Coluna 'face_crop_path' adicionada à tabela 'known_people'.");
    }
    if !kp_cols.contains("face_bbox") {
        conn.execute("ALTER TABLE known_people ADD COLUMN face_bbox TEXT;", [])?;
        info!("Coluna 'face_bbox' adicionada à tabela 'known_people'.");
    }

    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_images_status ON images(status);
         CREATE INDEX IF NOT EXISTS idx_images_file_path ON images(file_path);
         CREATE INDEX IF NOT EXISTS idx_images_hash ON images(image_hash);
         CREATE INDEX IF NOT EXISTS idx_images_type ON images(image_type);
         CREATE INDEX IF NOT EXISTS idx_known_people_label ON known_people(person_label);",
    )?;

    debug!("Banco de dados inicializado/verificado em: {db_path}");
    Ok(())
}

/// Insere imagens em lote ignorando caminhos duplicados. Retorna quantas novas linhas foram inseridas.
pub fn insert_images_batch(db_path: &str, records: &[NewImageRecord]) -> Result<usize> {
    if records.is_empty() {
        return Ok(0);
    }
    init_db(db_path)?;
    let mut conn = get_connection(db_path)?;
    let before: i64 = conn.query_row("SELECT COUNT(*) FROM images", [], |r| r.get(0))?;
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            "INSERT OR IGNORE INTO images (file_path, file_name, file_size, status)
             VALUES (?1, ?2, ?3, 'pending')",
        )?;
        for rec in records {
            stmt.execute(params![
                rec.file_path,
                rec.file_name,
                rec.file_size.unwrap_or(0)
            ])?;
        }
    }
    tx.commit()?;
    let after: i64 = conn.query_row("SELECT COUNT(*) FROM images", [], |r| r.get(0))?;
    let inserted = (after - before).max(0) as usize;
    info!(
        "Lote de {} registro(s) processado no banco ({} novo(s) inserido(s)).",
        records.len(),
        inserted
    );
    Ok(inserted)
}

pub fn get_pending_images(db_path: &str, limit: Option<usize>) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let sql = match limit {
        Some(n) if n > 0 => {
            format!("SELECT * FROM images WHERE status = 'pending' ORDER BY id ASC LIMIT {n}")
        }
        _ => "SELECT * FROM images WHERE status = 'pending' ORDER BY id ASC".to_string(),
    };
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], row_to_image)?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

pub fn update_image_description(
    db_path: &str,
    image_id: i64,
    description: &str,
    model_used: &str,
    people_present: Option<&str>,
    status: &str,
) -> Result<()> {
    let conn = get_connection(db_path)?;
    conn.execute(
        "UPDATE images
         SET description = ?1,
             people_present = ?2,
             model_used = ?3,
             status = ?4,
             error_message = NULL,
             processed_at = CURRENT_TIMESTAMP
         WHERE id = ?5",
        params![description, people_present, model_used, status, image_id],
    )?;
    Ok(())
}

pub fn update_image_error(
    db_path: &str,
    image_id: i64,
    error_message: &str,
    status: &str,
) -> Result<()> {
    let conn = get_connection(db_path)?;
    conn.execute(
        "UPDATE images
         SET status = ?1,
             error_message = ?2,
             processed_at = CURRENT_TIMESTAMP
         WHERE id = ?3",
        params![status, error_message, image_id],
    )?;
    Ok(())
}

pub fn reset_errors_to_pending(db_path: &str) -> Result<usize> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let count = conn.execute(
        "UPDATE images SET status = 'pending' WHERE status = 'error'",
        [],
    )?;
    info!("{count} imagem(ns) com erro redefinida(s) para 'pending'.");
    Ok(count)
}

pub fn get_known_people(db_path: &str) -> Result<Vec<KnownPerson>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT kp.id, kp.person_label, kp.description, kp.first_seen_image_id,
                kp.face_crop_path, kp.face_bbox, kp.created_at,
                img.file_path AS first_seen_file_path, img.file_name AS first_seen_file_name
         FROM known_people kp
         LEFT JOIN images img ON kp.first_seen_image_id = img.id
         ORDER BY kp.id ASC",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(KnownPerson {
            id: row.get("id")?,
            person_label: row.get("person_label")?,
            description: row.get("description")?,
            first_seen_image_id: row.get("first_seen_image_id")?,
            face_crop_path: row.get("face_crop_path")?,
            face_bbox: row.get("face_bbox")?,
            created_at: row.get("created_at")?,
            first_seen_file_path: row.get("first_seen_file_path")?,
            first_seen_file_name: row.get("first_seen_file_name")?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

pub fn register_known_person(
    db_path: &str,
    person_label: &str,
    description: &str,
    first_seen_image_id: Option<i64>,
    face_crop_path: Option<&str>,
    face_bbox: Option<&str>,
) -> Result<bool> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let label = person_label.trim();
    let desc = description.trim();
    match conn.execute(
        "INSERT INTO known_people (person_label, description, first_seen_image_id, face_crop_path, face_bbox)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![label, desc, first_seen_image_id, face_crop_path, face_bbox],
    ) {
        Ok(_) => {
            info!(
                "Nova pessoa catalogada no banco de dados: '{label}' (ID Imagem: {first_seen_image_id:?})"
            );
            Ok(true)
        }
        Err(rusqlite::Error::SqliteFailure(err, _))
            if err.code == rusqlite::ErrorCode::ConstraintViolation =>
        {
            Ok(false)
        }
        Err(e) => Err(e.into()),
    }
}

pub fn update_person_face_crop(
    db_path: &str,
    person_label: &str,
    face_crop_path: &str,
    face_bbox: Option<&str>,
) -> Result<bool> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let updated = conn.execute(
        "UPDATE known_people
         SET face_crop_path = ?1,
             face_bbox = COALESCE(?2, face_bbox)
         WHERE person_label = ?3",
        params![face_crop_path, face_bbox, person_label.trim()],
    )?;
    Ok(updated > 0)
}

pub fn people_list_contains(raw_people: Option<&str>, label: &str) -> bool {
    let raw = match raw_people {
        Some(r) if !r.is_empty() => r,
        _ => return false,
    };
    let clean = label.trim();
    if let Ok(list) = serde_json::from_str::<Vec<String>>(raw) {
        list.iter().any(|p| p == clean)
    } else {
        raw.contains(clean)
    }
}

pub fn parse_people_list(raw_people: Option<&str>) -> Vec<String> {
    raw_people
        .and_then(|r| serde_json::from_str::<Vec<String>>(r).ok())
        .unwrap_or_default()
}

/// Renomeia uma pessoa no catálogo ou unifica (merge) caso `new_label` já exista.
pub fn rename_or_merge_known_person(
    db_path: &str,
    old_label: &str,
    new_label: &str,
    new_description: Option<&str>,
) -> Result<RenameResult> {
    init_db(db_path)?;
    let old_clean = old_label.trim().to_string();
    let new_clean = new_label.trim().to_string();

    if old_clean.is_empty() || new_clean.is_empty() || old_clean == new_clean {
        return Ok(RenameResult {
            action: "none".to_string(),
            affected_images: 0,
            old_label: old_clean,
            new_label: new_clean,
        });
    }

    let mut conn = get_connection(db_path)?;
    let tx = conn.transaction()?;

    let target_exists: bool = tx
        .query_row(
            "SELECT 1 FROM known_people WHERE person_label = ?1",
            params![new_clean],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);

    let source_desc: Option<String> = tx
        .query_row(
            "SELECT description FROM known_people WHERE person_label = ?1",
            params![old_clean],
            |r| r.get(0),
        )
        .optional()?;

    let rows: Vec<(i64, String)> = {
        let mut stmt =
            tx.prepare("SELECT id, people_present FROM images WHERE people_present IS NOT NULL")?;
        let res = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        res
    };

    let mut affected = 0usize;
    for (img_id, raw_pp) in rows {
        if raw_pp.is_empty() {
            continue;
        }
        let Ok(list) = serde_json::from_str::<Vec<String>>(&raw_pp) else {
            continue;
        };
        if !list.iter().any(|item| item == &old_clean) {
            continue;
        }
        let mut updated_list = Vec::with_capacity(list.len());
        for item in list {
            let repl = if item == old_clean {
                new_clean.clone()
            } else {
                item
            };
            if !updated_list.contains(&repl) {
                updated_list.push(repl);
            }
        }
        let json_str = serde_json::to_string(&updated_list)?;
        tx.execute(
            "UPDATE images SET people_present = ?1 WHERE id = ?2",
            params![json_str, img_id],
        )?;
        affected += 1;
    }

    let action = if target_exists {
        tx.execute(
            "DELETE FROM known_people WHERE person_label = ?1",
            params![old_clean],
        )?;
        if let Some(desc) = new_description {
            tx.execute(
                "UPDATE known_people SET description = ?1 WHERE person_label = ?2",
                params![desc.trim(), new_clean],
            )?;
        }
        info!("Pessoa '{old_clean}' unificada em '{new_clean}' com sucesso ({affected} fotos atualizadas).");
        "merged"
    } else {
        if let Some(existing_desc) = source_desc {
            let desc = new_description
                .map(|d| d.trim().to_string())
                .unwrap_or(existing_desc);
            tx.execute(
                "UPDATE known_people SET person_label = ?1, description = ?2 WHERE person_label = ?3",
                params![new_clean, desc, old_clean],
            )?;
        } else {
            let desc = new_description
                .map(|d| d.trim().to_string())
                .unwrap_or_else(|| format!("Perfil de {new_clean}."));
            tx.execute(
                "INSERT INTO known_people (person_label, description) VALUES (?1, ?2)",
                params![new_clean, desc],
            )?;
        }
        info!("Pessoa '{old_clean}' renomeada para '{new_clean}' ({affected} fotos atualizadas).");
        "renamed"
    };

    tx.commit()?;
    Ok(RenameResult {
        action: action.to_string(),
        affected_images: affected,
        old_label: old_clean,
        new_label: new_clean,
    })
}

pub fn get_person_images(db_path: &str, person_label: &str) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM images WHERE people_present IS NOT NULL ORDER BY id ASC")?;
    let rows = stmt.query_map([], row_to_image)?;
    let mut matching = Vec::new();
    for r in rows {
        let img = r?;
        if people_list_contains(img.people_present.as_deref(), person_label) {
            matching.push(img);
        }
    }
    Ok(matching)
}

pub fn search_images(
    db_path: &str,
    person_label: Option<&str>,
    status: Option<&str>,
    query_text: Option<&str>,
    limit: usize,
) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut sql = "SELECT * FROM images WHERE 1=1".to_string();
    let mut params_vec: Vec<String> = Vec::new();

    if let Some(st) = status {
        if !st.is_empty() && st != "all" {
            params_vec.push(st.to_string());
            sql.push_str(&format!(" AND status = ?{}", params_vec.len()));
        }
    }
    if let Some(q) = query_text {
        if !q.is_empty() {
            let pat = format!("%{q}%");
            params_vec.push(pat.clone());
            let i1 = params_vec.len();
            params_vec.push(pat);
            let i2 = params_vec.len();
            sql.push_str(&format!(
                " AND (description LIKE ?{i1} OR file_name LIKE ?{i2})"
            ));
        }
    }
    sql.push_str(" ORDER BY id ASC");

    let mut stmt = conn.prepare(&sql)?;
    let params_refs: Vec<&dyn rusqlite::ToSql> = params_vec
        .iter()
        .map(|s| s as &dyn rusqlite::ToSql)
        .collect();
    let rows = stmt.query_map(params_refs.as_slice(), row_to_image)?;

    let mut results = Vec::new();
    for r in rows {
        let img = r?;
        if let Some(p) = person_label {
            if !people_list_contains(img.people_present.as_deref(), p) {
                continue;
            }
        }
        results.push(img);
        if results.len() >= limit {
            break;
        }
    }
    Ok(results)
}

pub fn get_people_summary(db_path: &str) -> Result<Vec<PeopleSummary>> {
    let known = get_known_people(db_path)?;
    let mut summary = Vec::with_capacity(known.len());
    for person in known {
        let count = get_person_images(db_path, &person.person_label)?.len();
        summary.push(PeopleSummary {
            person,
            photo_count: count,
        });
    }
    Ok(summary)
}

pub fn get_image_by_id(db_path: &str, image_id: i64) -> Result<Option<ImageRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let img = conn
        .query_row(
            "SELECT * FROM images WHERE id = ?1",
            params![image_id],
            row_to_image,
        )
        .optional()?;
    Ok(img)
}

pub fn update_image_people_present(
    db_path: &str,
    image_id: i64,
    people_present: &[String],
) -> Result<bool> {
    init_db(db_path)?;
    let json = serde_json::to_string(people_present)?;
    let conn = get_connection(db_path)?;
    let updated = conn.execute(
        "UPDATE images SET people_present = ?1 WHERE id = ?2",
        params![json, image_id],
    )?;
    Ok(updated > 0)
}

pub fn get_all_images(
    db_path: &str,
    status: Option<&str>,
    person_label: Option<&str>,
    query_text: Option<&str>,
    image_type: Option<&str>,
) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut sql = "SELECT * FROM images WHERE 1=1".to_string();
    let mut params_vec: Vec<String> = Vec::new();

    if let Some(st) = status {
        if !st.is_empty() && st != "all" {
            params_vec.push(st.to_string());
            sql.push_str(&format!(" AND status = ?{}", params_vec.len()));
        }
    }
    if let Some(it) = image_type {
        if !it.is_empty() && it != "all" {
            params_vec.push(it.to_string());
            sql.push_str(&format!(" AND image_type = ?{}", params_vec.len()));
        }
    }
    if let Some(q) = query_text {
        if !q.is_empty() {
            let pat = format!("%{q}%");
            params_vec.push(pat.clone());
            let i1 = params_vec.len();
            params_vec.push(pat.clone());
            let i2 = params_vec.len();
            params_vec.push(pat);
            let i3 = params_vec.len();
            sql.push_str(&format!(
                " AND (description LIKE ?{i1} OR file_name LIKE ?{i2} OR file_path LIKE ?{i3})"
            ));
        }
    }
    sql.push_str(" ORDER BY id ASC");

    let mut stmt = conn.prepare(&sql)?;
    let params_refs: Vec<&dyn rusqlite::ToSql> = params_vec
        .iter()
        .map(|s| s as &dyn rusqlite::ToSql)
        .collect();
    let rows = stmt.query_map(params_refs.as_slice(), row_to_image)?;

    let mut results = Vec::new();
    for r in rows {
        let img = r?;
        if let Some(p) = person_label {
            if !people_list_contains(img.people_present.as_deref(), p) {
                continue;
            }
        }
        results.push(img);
    }
    Ok(results)
}

pub fn get_statistics(db_path: &str) -> Result<DatabaseStats> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let q = |sql: &str| -> Result<i64> { Ok(conn.query_row(sql, [], |r| r.get(0))?) };

    Ok(DatabaseStats {
        total: q("SELECT COUNT(*) FROM images")?,
        processed: q("SELECT COUNT(*) FROM images WHERE status = 'processed'")?,
        pending: q("SELECT COUNT(*) FROM images WHERE status = 'pending'")?,
        errors: q("SELECT COUNT(*) FROM images WHERE status = 'error'")?,
        known_people: q("SELECT COUNT(*) FROM known_people")?,
        hashed_images: q(
            "SELECT COUNT(*) FROM images WHERE image_hash IS NOT NULL AND image_hash != ''",
        )?,
        duplicate_groups: q(
            "SELECT COUNT(*) FROM (
                SELECT image_hash FROM images
                WHERE image_hash IS NOT NULL AND image_hash != ''
                GROUP BY image_hash HAVING COUNT(*) > 1
            )",
        )?,
        duplicate_images_total: q(
            "SELECT COUNT(*) FROM images WHERE image_hash IN (
                SELECT image_hash FROM images
                WHERE image_hash IS NOT NULL AND image_hash != ''
                GROUP BY image_hash HAVING COUNT(*) > 1
            )",
        )?,
        photos_count: q("SELECT COUNT(*) FROM images WHERE image_type = 'photo'")?,
        screenshots_count: q("SELECT COUNT(*) FROM images WHERE image_type = 'screenshot'")?,
        icons_count: q("SELECT COUNT(*) FROM images WHERE image_type = 'icon_or_graphic'")?,
        other_types_count: q("SELECT COUNT(*) FROM images WHERE image_type = 'other'")?,
        unclassified_count: q(
            "SELECT COUNT(*) FROM images
             WHERE image_type IS NULL OR image_type = '' OR image_type = 'unclassified'",
        )?,
    })
}

pub fn update_image_hash(db_path: &str, image_id: i64, image_hash: &str) -> Result<()> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    conn.execute(
        "UPDATE images SET image_hash = ?1 WHERE id = ?2",
        params![image_hash, image_id],
    )?;
    Ok(())
}

pub fn update_image_duplicate_status(
    db_path: &str,
    image_id: i64,
    is_duplicate: i64,
) -> Result<()> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    conn.execute(
        "UPDATE images SET is_duplicate = ?1 WHERE id = ?2",
        params![is_duplicate, image_id],
    )?;
    Ok(())
}

pub fn get_images_for_hashing(db_path: &str, force: bool) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let sql = if force {
        "SELECT * FROM images ORDER BY id ASC"
    } else {
        "SELECT * FROM images WHERE image_hash IS NULL OR image_hash = '' ORDER BY id ASC"
    };
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map([], row_to_image)?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

pub fn get_duplicate_groups(db_path: &str) -> Result<Vec<DuplicateGroup>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut meta_stmt = conn.prepare(
        "SELECT image_hash, COUNT(*) as cnt
         FROM images
         WHERE image_hash IS NOT NULL AND image_hash != ''
         GROUP BY image_hash
         HAVING cnt > 1
         ORDER BY cnt DESC, MIN(id) ASC",
    )?;
    let meta: Vec<(String, i64)> = meta_stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    let mut groups = Vec::with_capacity(meta.len());
    let mut img_stmt = conn.prepare(
        "SELECT * FROM images WHERE image_hash = ?1 ORDER BY is_duplicate ASC, id ASC",
    )?;
    for (h, cnt) in meta {
        let images = img_stmt
            .query_map(params![h], row_to_image)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        groups.push(DuplicateGroup {
            hash: h,
            count: cnt as usize,
            images,
        });
    }
    Ok(groups)
}

pub fn get_unique_images(db_path: &str) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT * FROM images
         WHERE image_hash IS NOT NULL AND image_hash != ''
         ORDER BY image_hash, is_duplicate ASC, id ASC",
    )?;
    let hashed = stmt
        .query_map([], row_to_image)?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    let mut chosen: HashMap<String, usize> = HashMap::new();
    let mut unique_list: Vec<ImageRecord> = Vec::new();
    for img in hashed {
        let key = img.image_hash.clone().unwrap_or_default();
        if let Some(&idx) = chosen.get(&key) {
            if img.is_duplicate == 0 && unique_list[idx].is_duplicate != 0 {
                unique_list[idx] = img;
            }
        } else {
            chosen.insert(key, unique_list.len());
            unique_list.push(img);
        }
    }

    let mut unhashed_stmt = conn.prepare(
        "SELECT * FROM images
         WHERE (image_hash IS NULL OR image_hash = '') AND is_duplicate = 0
         ORDER BY id ASC",
    )?;
    let unhashed = unhashed_stmt
        .query_map([], row_to_image)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    unique_list.extend(unhashed);

    Ok(unique_list)
}

pub fn delete_image_by_id(db_path: &str, image_id: i64) -> Result<bool> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let deleted = conn.execute("DELETE FROM images WHERE id = ?1", params![image_id])?;
    Ok(deleted > 0)
}

pub fn normalize_image_type(image_type: &str) -> &'static str {
    let clean = image_type.trim().to_lowercase();
    match clean.as_str() {
        "photo" => "photo",
        "screenshot" => "screenshot",
        "icon_or_graphic" => "icon_or_graphic",
        "other" => "other",
        "unclassified" | "" => "unclassified",
        _ => {
            if clean.contains("photo") || clean.contains("foto") {
                "photo"
            } else if clean.contains("screen")
                || clean.contains("print")
                || clean.contains("captura")
            {
                "screenshot"
            } else if clean.contains("icon")
                || clean.contains("ícone")
                || clean.contains("icone")
                || clean.contains("graphic")
                || clean.contains("logo")
                || clean.contains("asset")
            {
                "icon_or_graphic"
            } else {
                "other"
            }
        }
    }
}

pub fn update_image_type(db_path: &str, image_id: i64, image_type: &str) -> Result<bool> {
    init_db(db_path)?;
    let normalized = normalize_image_type(image_type);
    let conn = get_connection(db_path)?;
    let updated = conn.execute(
        "UPDATE images SET image_type = ?1 WHERE id = ?2",
        params![normalized, image_id],
    )?;
    Ok(updated > 0)
}

pub fn get_images_for_classification(
    db_path: &str,
    force: bool,
    limit: Option<usize>,
) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut sql = if force {
        "SELECT * FROM images ORDER BY id ASC".to_string()
    } else {
        "SELECT * FROM images
         WHERE image_type IS NULL OR image_type = '' OR image_type = 'unclassified'
         ORDER BY id ASC"
            .to_string()
    };
    if let Some(n) = limit {
        if n > 0 {
            sql.push_str(&format!(" LIMIT {n}"));
        }
    }
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], row_to_image)?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

pub fn get_image_type_statistics(db_path: &str) -> Result<ImageTypeStats> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let q = |sql: &str| -> Result<i64> { Ok(conn.query_row(sql, [], |r| r.get(0))?) };
    let photo = q("SELECT COUNT(*) FROM images WHERE image_type = 'photo'")?;
    let screenshot = q("SELECT COUNT(*) FROM images WHERE image_type = 'screenshot'")?;
    let icon_or_graphic = q("SELECT COUNT(*) FROM images WHERE image_type = 'icon_or_graphic'")?;
    let other = q("SELECT COUNT(*) FROM images WHERE image_type = 'other'")?;
    let unclassified = q(
        "SELECT COUNT(*) FROM images
         WHERE image_type IS NULL OR image_type = '' OR image_type = 'unclassified'",
    )?;
    Ok(ImageTypeStats {
        photo,
        screenshot,
        icon_or_graphic,
        other,
        unclassified,
        total: photo + screenshot + icon_or_graphic + other + unclassified,
    })
}

pub fn get_real_photos(db_path: &str, only_unique: bool) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    if only_unique {
        Ok(get_unique_images(db_path)?
            .into_iter()
            .filter(|img| img.image_type == "photo")
            .collect())
    } else {
        let conn = get_connection(db_path)?;
        let mut stmt =
            conn.prepare("SELECT * FROM images WHERE image_type = 'photo' ORDER BY id ASC")?;
        let rows = stmt.query_map([], row_to_image)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }
}
