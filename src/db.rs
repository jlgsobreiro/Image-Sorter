//! Módulo de banco de dados SQLite para o ImageSorter.
//! Mantém compatibilidade total com `images.db` legado, adiciona modo WAL,
//! metadados EXIF, dHash, embeddings faciais persistidos (`known_people.embedding`
//! e `face_detections`) e busca textual completa via FTS5.

use anyhow::{Context, Result};
use log::{debug, info, warn};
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
    pub dhash: Option<String>,
    pub is_duplicate: i64,
    pub image_type: String,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub taken_at: Option<String>,
    pub camera_model: Option<String>,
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
    #[serde(skip_serializing)]
    pub embedding: Option<Vec<u8>>,
    pub created_at: Option<String>,
    pub first_seen_file_path: Option<String>,
    pub first_seen_file_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceDetectionRecord {
    pub id: i64,
    pub image_id: i64,
    pub person_label: Option<String>,
    pub bbox_json: Option<String>,
    pub score: Option<f64>,
    #[serde(skip_serializing)]
    pub embedding: Option<Vec<u8>>,
    pub crop_path: Option<String>,
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeopleSummary {
    pub person: KnownPerson,
    pub photo_count: usize,
    pub embedding_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateGroup {
    pub hash: String,
    pub count: usize,
    pub recommended_keeper_id: Option<i64>,
    pub images: Vec<ImageRecord>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatabaseStats {
    pub total: i64,
    pub processed: i64,
    pub pending: i64,
    pub errors: i64,
    pub skipped: i64,
    pub known_people: i64,
    pub persisted_embeddings: i64,
    pub face_detections: i64,
    pub hashed_images: i64,
    pub dhashed_images: i64,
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
        dhash: row.get("dhash")?,
        is_duplicate: is_duplicate.unwrap_or(0),
        image_type: image_type.unwrap_or_else(|| "unclassified".to_string()),
        width: row.get("width")?,
        height: row.get("height")?,
        taken_at: row.get("taken_at")?,
        camera_model: row.get("camera_model")?,
        created_at: row.get("created_at")?,
        processed_at: row.get("processed_at")?,
    })
}

/// Abre uma conexão SQLite (ativando WAL, foreign keys e busy timeout).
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
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    let _ = conn.execute_batch("PRAGMA foreign_keys = ON;");
    if db_path != ":memory:" {
        let _ = conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;");
    }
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

fn ensure_column(conn: &Connection, cols: &HashSet<String>, table: &str, name: &str, decl: &str) -> Result<()> {
    if !cols.contains(name) {
        conn.execute(&format!("ALTER TABLE {table} ADD COLUMN {name} {decl};"), [])?;
        info!("Coluna '{name}' adicionada à tabela '{table}' com sucesso.");
    }
    Ok(())
}

fn init_fts5(conn: &Connection) {
    let fts_existed: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='images_fts'",
            [],
            |_| Ok(true),
        )
        .optional()
        .ok()
        .flatten()
        .unwrap_or(false);

    let ddl = "
        CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
            file_name,
            description,
            people_present,
            camera_model,
            content='images',
            content_rowid='id'
        );
        CREATE TRIGGER IF NOT EXISTS images_ai AFTER INSERT ON images BEGIN
            INSERT INTO images_fts(rowid, file_name, description, people_present, camera_model)
            VALUES (new.id, COALESCE(new.file_name,''), COALESCE(new.description,''), COALESCE(new.people_present,''), COALESCE(new.camera_model,''));
        END;
        CREATE TRIGGER IF NOT EXISTS images_ad AFTER DELETE ON images BEGIN
            INSERT INTO images_fts(images_fts, rowid, file_name, description, people_present, camera_model)
            VALUES ('delete', old.id, COALESCE(old.file_name,''), COALESCE(old.description,''), COALESCE(old.people_present,''), COALESCE(old.camera_model,''));
        END;
        CREATE TRIGGER IF NOT EXISTS images_au AFTER UPDATE ON images BEGIN
            INSERT INTO images_fts(images_fts, rowid, file_name, description, people_present, camera_model)
            VALUES ('delete', old.id, COALESCE(old.file_name,''), COALESCE(old.description,''), COALESCE(old.people_present,''), COALESCE(old.camera_model,''));
            INSERT INTO images_fts(rowid, file_name, description, people_present, camera_model)
            VALUES (new.id, COALESCE(new.file_name,''), COALESCE(new.description,''), COALESCE(new.people_present,''), COALESCE(new.camera_model,''));
        END;
    ";

    if let Err(e) = conn.execute_batch(ddl) {
        warn!("FTS5 indisponível neste SQLite (usando fallback LIKE): {e}");
        return;
    }

    if !fts_existed {
        let _ = conn.execute_batch("INSERT INTO images_fts(images_fts) VALUES('rebuild');");
    }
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
            dhash TEXT,
            is_duplicate INTEGER DEFAULT 0,
            image_type TEXT DEFAULT 'unclassified',
            width INTEGER,
            height INTEGER,
            taken_at TEXT,
            camera_model TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            processed_at TIMESTAMP
        );",
    )?;

    let img_cols = table_columns(&conn, "images")?;
    ensure_column(&conn, &img_cols, "images", "people_present", "TEXT")?;
    ensure_column(&conn, &img_cols, "images", "image_hash", "TEXT")?;
    ensure_column(&conn, &img_cols, "images", "dhash", "TEXT")?;
    ensure_column(&conn, &img_cols, "images", "is_duplicate", "INTEGER DEFAULT 0")?;
    ensure_column(
        &conn,
        &img_cols,
        "images",
        "image_type",
        "TEXT DEFAULT 'unclassified'",
    )?;
    ensure_column(&conn, &img_cols, "images", "width", "INTEGER")?;
    ensure_column(&conn, &img_cols, "images", "height", "INTEGER")?;
    ensure_column(&conn, &img_cols, "images", "taken_at", "TEXT")?;
    ensure_column(&conn, &img_cols, "images", "camera_model", "TEXT")?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS known_people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_label TEXT UNIQUE NOT NULL,
            description TEXT NOT NULL,
            first_seen_image_id INTEGER,
            face_crop_path TEXT,
            face_bbox TEXT,
            embedding BLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (first_seen_image_id) REFERENCES images(id) ON DELETE SET NULL
        );",
    )?;

    let kp_cols = table_columns(&conn, "known_people")?;
    ensure_column(&conn, &kp_cols, "known_people", "face_crop_path", "TEXT")?;
    ensure_column(&conn, &kp_cols, "known_people", "face_bbox", "TEXT")?;
    ensure_column(&conn, &kp_cols, "known_people", "embedding", "BLOB")?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS face_detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER NOT NULL,
            person_label TEXT,
            bbox_json TEXT,
            score REAL,
            embedding BLOB,
            crop_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
        );",
    )?;

    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_images_status ON images(status);
         CREATE INDEX IF NOT EXISTS idx_images_file_path ON images(file_path);
         CREATE INDEX IF NOT EXISTS idx_images_hash ON images(image_hash);
         CREATE INDEX IF NOT EXISTS idx_images_dhash ON images(dhash);
         CREATE INDEX IF NOT EXISTS idx_images_type ON images(image_type);
         CREATE INDEX IF NOT EXISTS idx_images_taken_at ON images(taken_at);
         CREATE INDEX IF NOT EXISTS idx_known_people_label ON known_people(person_label);
         CREATE INDEX IF NOT EXISTS idx_face_detections_image ON face_detections(image_id);
         CREATE INDEX IF NOT EXISTS idx_face_detections_person ON face_detections(person_label);",
    )?;

    init_fts5(&conn);

    debug!("Banco de dados inicializado/verificado em: {db_path}");
    Ok(())
}

/// Reconstrói o índice FTS5 de forma explícita.
pub fn rebuild_fts_index(db_path: &str) -> Result<()> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    conn.execute_batch("INSERT INTO images_fts(images_fts) VALUES('rebuild');")?;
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

pub fn update_image_metadata(
    db_path: &str,
    image_id: i64,
    width: Option<i64>,
    height: Option<i64>,
    taken_at: Option<&str>,
    camera_model: Option<&str>,
) -> Result<()> {
    let conn = get_connection(db_path)?;
    conn.execute(
        "UPDATE images
         SET width = COALESCE(?1, width),
             height = COALESCE(?2, height),
             taken_at = COALESCE(?3, taken_at),
             camera_model = COALESCE(?4, camera_model)
         WHERE id = ?5",
        params![width, height, taken_at, camera_model, image_id],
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

pub fn update_image_file_path(
    db_path: &str,
    image_id: i64,
    new_path: &str,
    new_name: &str,
    new_size: Option<i64>,
) -> Result<bool> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let updated = conn.execute(
        "UPDATE images
         SET file_path = ?1,
             file_name = ?2,
             file_size = COALESCE(?3, file_size)
         WHERE id = ?4",
        params![new_path, new_name, new_size, image_id],
    )?;
    Ok(updated > 0)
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
                kp.face_crop_path, kp.face_bbox, kp.embedding, kp.created_at,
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
            embedding: row.get("embedding")?,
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
    register_known_person_with_embedding(
        db_path,
        person_label,
        description,
        first_seen_image_id,
        face_crop_path,
        face_bbox,
        None,
    )
}

pub fn register_known_person_with_embedding(
    db_path: &str,
    person_label: &str,
    description: &str,
    first_seen_image_id: Option<i64>,
    face_crop_path: Option<&str>,
    face_bbox: Option<&str>,
    embedding: Option<&[u8]>,
) -> Result<bool> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let label = person_label.trim();
    let desc = description.trim();
    match conn.execute(
        "INSERT INTO known_people (person_label, description, first_seen_image_id, face_crop_path, face_bbox, embedding)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            label,
            desc,
            first_seen_image_id,
            face_crop_path,
            face_bbox,
            embedding
        ],
    ) {
        Ok(_) => {
            info!("Nova pessoa catalogada no banco de dados: '{label}' (ID Imagem: {first_seen_image_id:?})");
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

pub fn update_known_person_embedding(
    db_path: &str,
    person_label: &str,
    embedding: &[u8],
) -> Result<bool> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let updated = conn.execute(
        "UPDATE known_people SET embedding = ?1 WHERE person_label = ?2",
        params![embedding, person_label.trim()],
    )?;
    Ok(updated > 0)
}

pub fn insert_face_detection(
    db_path: &str,
    image_id: i64,
    person_label: Option<&str>,
    bbox_json: Option<&str>,
    score: Option<f64>,
    embedding: Option<&[u8]>,
    crop_path: Option<&str>,
) -> Result<i64> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    conn.execute(
        "INSERT INTO face_detections (image_id, person_label, bbox_json, score, embedding, crop_path)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![image_id, person_label, bbox_json, score, embedding, crop_path],
    )?;
    Ok(conn.last_insert_rowid())
}

pub fn delete_face_detections_for_image(db_path: &str, image_id: i64) -> Result<()> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    conn.execute(
        "DELETE FROM face_detections WHERE image_id = ?1",
        params![image_id],
    )?;
    Ok(())
}

pub fn get_face_detections_for_image(
    db_path: &str,
    image_id: i64,
) -> Result<Vec<FaceDetectionRecord>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT id, image_id, person_label, bbox_json, score, embedding, crop_path, created_at
         FROM face_detections WHERE image_id = ?1 ORDER BY id ASC",
    )?;
    let rows = stmt.query_map(params![image_id], |r| {
        Ok(FaceDetectionRecord {
            id: r.get(0)?,
            image_id: r.get(1)?,
            person_label: r.get(2)?,
            bbox_json: r.get(3)?,
            score: r.get(4)?,
            embedding: r.get(5)?,
            crop_path: r.get(6)?,
            created_at: r.get(7)?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

/// Retorna todos os embeddings persistidos associados a cada rótulo de pessoa
/// (combinando `known_people.embedding` e `face_detections.embedding`).
pub fn get_persisted_reference_embeddings(db_path: &str) -> Result<HashMap<String, Vec<Vec<u8>>>> {
    init_db(db_path)?;
    let conn = get_connection(db_path)?;
    let mut map: HashMap<String, Vec<Vec<u8>>> = HashMap::new();

    {
        let mut stmt = conn.prepare(
            "SELECT person_label, embedding FROM known_people WHERE embedding IS NOT NULL",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?)))?;
        for r in rows {
            let (label, blob) = r?;
            map.entry(label).or_default().push(blob);
        }
    }
    {
        let mut stmt = conn.prepare(
            "SELECT person_label, embedding FROM face_detections
             WHERE person_label IS NOT NULL AND embedding IS NOT NULL",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?)))?;
        for r in rows {
            let (label, blob) = r?;
            let list = map.entry(label).or_default();
            if !list.iter().any(|existing| existing == &blob) {
                list.push(blob);
            }
        }
    }
    Ok(map)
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
/// Também atualiza `face_detections.person_label` de forma transacional.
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

    let source_row: Option<(String, Option<Vec<u8>>)> = tx
        .query_row(
            "SELECT description, embedding FROM known_people WHERE person_label = ?1",
            params![old_clean],
            |r| Ok((r.get(0)?, r.get(1)?)),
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

    // Mantém face_detections sincronizada
    tx.execute(
        "UPDATE face_detections SET person_label = ?1 WHERE person_label = ?2",
        params![new_clean, old_clean],
    )?;

    let action = if target_exists {
        // Se o destino ainda não tem embedding mas a origem tem, preserva
        if let Some((_, Some(src_emb))) = &source_row {
            tx.execute(
                "UPDATE known_people SET embedding = COALESCE(embedding, ?1) WHERE person_label = ?2",
                params![src_emb, new_clean],
            )?;
        }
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
        if let Some((existing_desc, _)) = source_row {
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

/// Busca full-text via FTS5 com fallback seguro para `LIKE` caso a consulta tenha sintaxe especial.
pub fn search_images_fts(db_path: &str, query_text: &str, limit: usize) -> Result<Vec<ImageRecord>> {
    init_db(db_path)?;
    let trimmed = query_text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let conn = get_connection(db_path)?;
    // Envolve termos simples entre aspas para evitar erros de sintaxe FTS5 em pontuação
    let safe_query = trimmed
        .split_whitespace()
        .map(|tok| format!("\"{}\"", tok.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" ");

    let fts_attempt = conn.prepare(
        "SELECT i.* FROM images i
         JOIN images_fts f ON f.rowid = i.id
         WHERE images_fts MATCH ?1
         ORDER BY rank
         LIMIT ?2",
    );

    if let Ok(mut stmt) = fts_attempt {
        if let Ok(rows) = stmt.query_map(params![safe_query, limit as i64], row_to_image) {
            let collected: Result<Vec<_>, _> = rows.collect();
            if let Ok(list) = collected {
                return Ok(list);
            }
        }
    }

    search_images(db_path, None, None, Some(trimmed), limit)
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
            params_vec.push(pat.clone());
            let i2 = params_vec.len();
            params_vec.push(pat);
            let i3 = params_vec.len();
            sql.push_str(&format!(
                " AND (description LIKE ?{i1} OR file_name LIKE ?{i2} OR COALESCE(camera_model,'') LIKE ?{i3})"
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
    let ref_embs = get_persisted_reference_embeddings(db_path)?;
    let mut summary = Vec::with_capacity(known.len());
    for person in known {
        let count = get_person_images(db_path, &person.person_label)?.len();
        let emb_count = ref_embs
            .get(&person.person_label)
            .map(|v| v.len())
            .unwrap_or(0);
        summary.push(PeopleSummary {
            person,
            photo_count: count,
            embedding_count: emb_count,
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
        skipped: q("SELECT COUNT(*) FROM images WHERE status = 'skipped'")?,
        known_people: q("SELECT COUNT(*) FROM known_people")?,
        persisted_embeddings: q(
            "SELECT COUNT(*) FROM known_people WHERE embedding IS NOT NULL",
        )?,
        face_detections: q("SELECT COUNT(*) FROM face_detections")?,
        hashed_images: q(
            "SELECT COUNT(*) FROM images WHERE image_hash IS NOT NULL AND image_hash != ''",
        )?,
        dhashed_images: q(
            "SELECT COUNT(*) FROM images WHERE dhash IS NOT NULL AND dhash != ''",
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

pub struct HashMetadataUpdate {
    pub image_id: i64,
    pub sha256: Option<String>,
    pub dhash: Option<String>,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub taken_at: Option<String>,
    pub camera_model: Option<String>,
}

/// Atualiza hashes e metadados EXIF em uma única transação (ideal após cálculo paralelo com `rayon`).
pub fn update_image_hashes_batch(db_path: &str, updates: &[HashMetadataUpdate]) -> Result<()> {
    if updates.is_empty() {
        return Ok(());
    }
    init_db(db_path)?;
    let mut conn = get_connection(db_path)?;
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            "UPDATE images
             SET image_hash = COALESCE(?1, image_hash),
                 dhash = COALESCE(?2, dhash),
                 width = COALESCE(?3, width),
                 height = COALESCE(?4, height),
                 taken_at = COALESCE(?5, taken_at),
                 camera_model = COALESCE(?6, camera_model)
             WHERE id = ?7",
        )?;
        for u in updates {
            stmt.execute(params![
                u.sha256,
                u.dhash,
                u.width,
                u.height,
                u.taken_at,
                u.camera_model,
                u.image_id
            ])?;
        }
    }
    tx.commit()?;
    Ok(())
}

pub struct ImageTypeUpdate {
    pub image_id: i64,
    pub image_type: String,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub taken_at: Option<String>,
    pub camera_model: Option<String>,
}

pub fn update_image_types_batch(db_path: &str, updates: &[ImageTypeUpdate]) -> Result<()> {
    if updates.is_empty() {
        return Ok(());
    }
    init_db(db_path)?;
    let mut conn = get_connection(db_path)?;
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            "UPDATE images
             SET image_type = ?1,
                 width = COALESCE(?2, width),
                 height = COALESCE(?3, height),
                 taken_at = COALESCE(?4, taken_at),
                 camera_model = COALESCE(?5, camera_model)
             WHERE id = ?6",
        )?;
        for u in updates {
            let norm = normalize_image_type(&u.image_type);
            stmt.execute(params![
                norm,
                u.width,
                u.height,
                u.taken_at,
                u.camera_model,
                u.image_id
            ])?;
        }
    }
    tx.commit()?;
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
        "SELECT * FROM images WHERE image_hash IS NULL OR image_hash = '' OR dhash IS NULL OR dhash = '' ORDER BY id ASC"
    };
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map([], row_to_image)?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

/// Sugere a melhor imagem para manter em um grupo de duplicatas (maior resolução, depois maior tamanho).
pub fn recommend_keeper_id(images: &[ImageRecord]) -> Option<i64> {
    images
        .iter()
        .max_by_key(|img| {
            let pixels = img.width.unwrap_or(0).max(0) * img.height.unwrap_or(0).max(0);
            let size = img.file_size.unwrap_or(0).max(0);
            (pixels, size, -img.id)
        })
        .map(|img| img.id)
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
        let rec = recommend_keeper_id(&images);
        groups.push(DuplicateGroup {
            hash: h,
            count: cnt as usize,
            recommended_keeper_id: rec,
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
