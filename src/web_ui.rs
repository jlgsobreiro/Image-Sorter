//! Interface Web local embutida (SPA HTML/CSS/JS offline) servida via `tiny_http`.
//! Substitui as 5 telas Tkinter antigas de forma multiplataforma (Linux, macOS, Windows).

use crate::db::{
    get_all_images, get_connection, get_face_detections_for_image, get_image_by_id,
    get_known_people, get_people_summary, get_statistics, parse_people_list,
    register_known_person_with_embedding, rename_or_merge_known_person, search_images_fts,
    update_image_description, update_image_people_present, update_person_face_crop,
};
use crate::describe_images::{process_images, ProcessOptions};
use crate::duplicate_finder::{
    calculate_and_store_hashes, find_duplicates, find_near_duplicates,
    set_keeper_in_duplicate_group,
};
use crate::face_cropper::{
    extract_face_crops_in_memory, sanitize_person_filename, DEFAULT_CROPS_DIR,
};
use crate::face_identity_review::{
    cluster_similar_people, find_similar_people, DEFAULT_MIN_SIMILARITY,
};
use crate::image_classifier::classify_images_batch;
use crate::organizer::{organize_images, OrganizeOptions, OrganizeRule, TransferMode};
use crate::photo_viewer::{create_manual_face_crop, rotate_image_file};
use crate::prompt::open_in_system;
use crate::scan_images::scan_and_save_images;
use crate::verify::verify_and_prune;
use anyhow::{Context, Result};
use log::{error, info};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct JobState {
    running: bool,
    kind: String,
    message: String,
    last_error: Option<String>,
}

struct AppState {
    db_path: String,
    job: Mutex<JobState>,
    stop_flag: Arc<AtomicBool>,
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((h << 4) | l);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_query(url: &str) -> (&str, HashMap<String, String>) {
    let (path, query) = match url.split_once('?') {
        Some((p, q)) => (p, q),
        None => (url, ""),
    };
    let mut map = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(percent_decode(k), percent_decode(v));
        } else {
            map.insert(percent_decode(pair), String::new());
        }
    }
    (path, map)
}

fn content_type_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        Some("tif" | "tiff") => "image/tiff",
        Some("avif") => "image/avif",
        _ => "image/jpeg",
    }
}

fn respond_json(req: Request, status: u16, value: Value) {
    let body = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string());
    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..])
        .expect("header");
    let resp = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(header);
    let _ = req.respond(resp);
}

fn respond_err(req: Request, status: u16, msg: impl std::fmt::Display) {
    respond_json(req, status, json!({ "error": msg.to_string() }));
}

fn respond_file(req: Request, path: &Path) {
    match fs::read(path) {
        Ok(bytes) => {
            let ct = content_type_for(path);
            let header = Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).expect("header");
            let cache =
                Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).expect("header");
            let resp = Response::from_data(bytes)
                .with_header(header)
                .with_header(cache);
            let _ = req.respond(resp);
        }
        Err(_) => respond_err(req, 404, "Arquivo não encontrado"),
    }
}

fn read_body_json(req: &mut Request) -> Result<Value> {
    let mut buf = String::new();
    req.as_reader().take(2 * 1024 * 1024).read_to_string(&mut buf)?;
    if buf.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(&buf).context("JSON inválido")
}

fn start_background_job<F>(state: Arc<AppState>, kind: &str, f: F) -> Result<()>
where
    F: FnOnce(String, Arc<AtomicBool>) -> Result<String> + Send + 'static,
{
    {
        let mut job = state.job.lock().unwrap();
        if job.running {
            anyhow::bail!("Já existe uma tarefa em execução: {}", job.kind);
        }
        state.stop_flag.store(false, Ordering::Relaxed);
        job.running = true;
        job.kind = kind.to_string();
        job.message = format!("Executando {kind}...");
        job.last_error = None;
    }

    let db_path = state.db_path.clone();
    let stop = state.stop_flag.clone();
    let state_clone = state.clone();
    let kind_s = kind.to_string();

    thread::spawn(move || {
        let outcome = f(db_path, stop);
        let mut job = state_clone.job.lock().unwrap();
        job.running = false;
        job.kind = kind_s;
        match outcome {
            Ok(msg) => {
                job.message = msg;
                job.last_error = None;
            }
            Err(e) => {
                let em = e.to_string();
                error!("Erro em job web UI: {em}");
                job.message = format!("Falha: {em}");
                job.last_error = Some(em);
            }
        }
    });

    Ok(())
}

fn handle_request(mut req: Request, state: Arc<AppState>) {
    let url = req.url().to_string();
    let method = req.method().clone();
    let (path, query) = parse_query(&url);

    if method == Method::Get && (path == "/" || path == "/index.html") {
        let header =
            Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap();
        let _ = req.respond(Response::from_string(INDEX_HTML).with_header(header));
        return;
    }

    if method == Method::Get && path == "/api/stats" {
        match get_statistics(&state.db_path) {
            Ok(stats) => {
                let job = state.job.lock().unwrap().clone();
                respond_json(req, 200, json!({ "stats": stats, "job": job }));
            }
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Get && path == "/api/images" {
        let q = query.get("q").map(String::as_str).filter(|s| !s.is_empty());
        let person = query.get("person").map(String::as_str).filter(|s| !s.is_empty());
        let status = query.get("status").map(String::as_str).filter(|s| !s.is_empty());
        let img_type = query.get("type").map(String::as_str).filter(|s| !s.is_empty());
        let limit: usize = query
            .get("limit")
            .and_then(|s| s.parse().ok())
            .unwrap_or(200)
            .min(2000);

        let list = if let Some(search) = q {
            search_images_fts(&state.db_path, search, limit).map(|mut rows| {
                if let Some(t) = img_type.filter(|&x| x != "all") {
                    rows.retain(|r| r.image_type == t);
                }
                if let Some(st) = status.filter(|&x| x != "all") {
                    rows.retain(|r| r.status == st);
                }
                if let Some(p) = person {
                    rows.retain(|r| crate::db::people_list_contains(r.people_present.as_deref(), p));
                }
                rows
            })
        } else {
            get_all_images(&state.db_path, status, person, None, img_type)
                .map(|rows| rows.into_iter().take(limit).collect())
        };

        match list {
            Ok(rows) => respond_json(req, 200, json!({ "images": rows })),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Get && path.starts_with("/api/file/") {
        if let Ok(id) = path.trim_start_matches("/api/file/").parse::<i64>() {
            match get_image_by_id(&state.db_path, id) {
                Ok(Some(img)) => respond_file(req, Path::new(&img.file_path)),
                Ok(None) => respond_err(req, 404, "Imagem não encontrada"),
                Err(e) => respond_err(req, 500, e),
            }
        } else {
            respond_err(req, 400, "ID inválido");
        }
        return;
    }

    if method == Method::Get && path.starts_with("/api/crop/") {
        let label = percent_decode(path.trim_start_matches("/api/crop/"));
        match get_known_people(&state.db_path) {
            Ok(people) => {
                if let Some(p) = people.into_iter().find(|x| x.person_label == label) {
                    if let Some(ref cp) = p.face_crop_path {
                        let cpath = Path::new(cp);
                        if cpath.is_file() {
                            respond_file(req, cpath);
                            return;
                        }
                    }
                }
                respond_err(req, 404, "Recorte não disponível");
            }
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Get && path.starts_with("/api/image/") && path.ends_with("/faces") {
        let mid = path
            .trim_start_matches("/api/image/")
            .trim_end_matches("/faces");
        if let Ok(id) = mid.parse::<i64>() {
            match get_face_detections_for_image(&state.db_path, id) {
                Ok(dets) => respond_json(req, 200, json!({ "detections": dets })),
                Err(e) => respond_err(req, 500, e),
            }
        } else {
            respond_err(req, 400, "ID inválido");
        }
        return;
    }

    if method == Method::Post && path.starts_with("/api/image/") && path.ends_with("/rotate") {
        let mid = path
            .trim_start_matches("/api/image/")
            .trim_end_matches("/rotate");
        let Ok(id) = mid.parse::<i64>() else {
            respond_err(req, 400, "ID inválido");
            return;
        };
        let body = read_body_json(&mut req).unwrap_or_else(|_| json!({}));
        let angle = body.get("angle").and_then(|v| v.as_i64()).unwrap_or(90) as i32;
        match get_image_by_id(&state.db_path, id) {
            Ok(Some(img)) => {
                if rotate_image_file(Path::new(&img.file_path), angle) {
                    respond_json(req, 200, json!({ "ok": true }));
                } else {
                    respond_err(req, 500, "Falha ao rotacionar imagem");
                }
            }
            _ => respond_err(req, 404, "Imagem não encontrada"),
        }
        return;
    }

    if method == Method::Post && path.starts_with("/api/image/") && path.ends_with("/update") {
        let mid = path
            .trim_start_matches("/api/image/")
            .trim_end_matches("/update");
        let Ok(id) = mid.parse::<i64>() else {
            respond_err(req, 400, "ID inválido");
            return;
        };
        let body = match read_body_json(&mut req) {
            Ok(b) => b,
            Err(e) => return respond_err(req, 400, e),
        };
        if let Some(desc) = body.get("description").and_then(|v| v.as_str()) {
            if let Ok(Some(img)) = get_image_by_id(&state.db_path, id) {
                let _ = update_image_description(
                    &state.db_path,
                    id,
                    desc,
                    img.model_used.as_deref().unwrap_or("manual"),
                    img.people_present.as_deref(),
                    &img.status,
                );
            }
        }
        if let Some(arr) = body.get("people").and_then(|v| v.as_array()) {
            let names: Vec<String> = arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect();
            let _ = update_image_people_present(&state.db_path, id, &names);
        }
        respond_json(req, 200, json!({ "ok": true }));
        return;
    }

    if method == Method::Post && path.starts_with("/api/image/") && path.ends_with("/detect") {
        let mid = path
            .trim_start_matches("/api/image/")
            .trim_end_matches("/detect");
        let Ok(id) = mid.parse::<i64>() else {
            respond_err(req, 400, "ID inválido");
            return;
        };
        match get_image_by_id(&state.db_path, id) {
            Ok(Some(img)) => match extract_face_crops_in_memory(Path::new(&img.file_path), None, 0.25, 400) {
                Ok(crops) => {
                    let boxes: Vec<[i32; 4]> = crops.iter().map(|c| c.box_2d_norm).collect();
                    respond_json(req, 200, json!({ "count": boxes.len(), "boxes_norm": boxes }));
                }
                Err(e) => respond_err(req, 500, e),
            },
            _ => respond_err(req, 404, "Imagem não encontrada"),
        }
        return;
    }

    if method == Method::Post && path.starts_with("/api/image/") && path.ends_with("/manual_crop") {
        let mid = path
            .trim_start_matches("/api/image/")
            .trim_end_matches("/manual_crop");
        let Ok(id) = mid.parse::<i64>() else {
            respond_err(req, 400, "ID inválido");
            return;
        };
        let body = match read_body_json(&mut req) {
            Ok(b) => b,
            Err(e) => return respond_err(req, 400, e),
        };
        let label = body
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if label.is_empty() {
            return respond_err(req, 400, "Informe o nome da pessoa");
        }
        let coords = body.get("box").and_then(|v| v.as_array());
        let Some(arr) = coords.filter(|a| a.len() == 4) else {
            return respond_err(req, 400, "box deve conter [left, top, right, bottom]");
        };
        let bbox = (
            arr[0].as_i64().unwrap_or(0) as i32,
            arr[1].as_i64().unwrap_or(0) as i32,
            arr[2].as_i64().unwrap_or(0) as i32,
            arr[3].as_i64().unwrap_or(0) as i32,
        );
        let Ok(Some(img)) = get_image_by_id(&state.db_path, id) else {
            return respond_err(req, 404, "Imagem não encontrada");
        };
        let crops_dir = Path::new(&state.db_path)
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map(|d| d.join("face_crops"))
            .unwrap_or_else(|| PathBuf::from(DEFAULT_CROPS_DIR));
        let out_crop = crops_dir.join(format!("crop_{}.jpg", sanitize_person_filename(&label)));
        let out_str = std::path::absolute(&out_crop)
            .unwrap_or_else(|_| out_crop.clone())
            .to_string_lossy()
            .to_string();
        let Some(res) = create_manual_face_crop(Path::new(&img.file_path), bbox, Some(&out_crop)) else {
            return respond_err(req, 500, "Falha ao criar recorte manual");
        };
        let mut cur = parse_people_list(img.people_present.as_deref());
        if !cur.contains(&label) {
            cur.push(label.clone());
            let _ = update_image_people_present(&state.db_path, id, &cur);
        }
        let bbox_json = serde_json::to_string(&res.box_2d_norm).ok();
        let exists = get_known_people(&state.db_path)
            .unwrap_or_default()
            .iter()
            .any(|p| p.person_label == label);
        if exists {
            let _ = update_person_face_crop(&state.db_path, &label, &out_str, bbox_json.as_deref());
        } else {
            let _ = register_known_person_with_embedding(
                &state.db_path,
                &label,
                "Identificado por recorte manual (Web UI).",
                Some(id),
                Some(&out_str),
                bbox_json.as_deref(),
                None,
            );
        }
        respond_json(req, 200, json!({ "ok": true, "box_norm": res.box_2d_norm }));
        return;
    }

    if method == Method::Get && path == "/api/people" {
        match get_people_summary(&state.db_path) {
            Ok(list) => respond_json(req, 200, json!({ "people": list })),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/people/rename" {
        let body = match read_body_json(&mut req) {
            Ok(b) => b,
            Err(e) => return respond_err(req, 400, e),
        };
        let old = body.get("old_label").and_then(|v| v.as_str()).unwrap_or("");
        let new = body.get("new_label").and_then(|v| v.as_str()).unwrap_or("");
        let desc = body.get("description").and_then(|v| v.as_str());
        match rename_or_merge_known_person(&state.db_path, old, new, desc) {
            Ok(res) => respond_json(req, 200, json!(res)),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Get && path == "/api/people/similar" {
        let threshold: f64 = query
            .get("threshold")
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_MIN_SIMILARITY);
        match find_similar_people(&state.db_path, threshold, false) {
            Ok(pairs) => respond_json(req, 200, json!({ "pairs": pairs })),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/people/cluster" {
        let body = read_body_json(&mut req).unwrap_or_else(|_| json!({}));
        let threshold = body
            .get("threshold")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.55);
        let apply = body.get("apply").and_then(|v| v.as_bool()).unwrap_or(false);
        match cluster_similar_people(&state.db_path, threshold, apply) {
            Ok(clusters) => respond_json(req, 200, json!({ "clusters": clusters })),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Get && path == "/api/duplicates" {
        let mode = query.get("mode").map(String::as_str).unwrap_or("exact");
        let dist: u32 = query
            .get("distance")
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);
        let res = if mode == "near" {
            find_near_duplicates(&state.db_path, dist)
        } else {
            find_duplicates(&state.db_path)
        };
        match res {
            Ok(groups) => respond_json(req, 200, json!({ "groups": groups })),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/duplicates/keeper" {
        let body = match read_body_json(&mut req) {
            Ok(b) => b,
            Err(e) => return respond_err(req, 400, e),
        };
        let keeper_id = body.get("keeper_id").and_then(|v| v.as_i64()).unwrap_or(0);
        let ids: Vec<i64> = body
            .get("image_ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
            .unwrap_or_default();
        let imgs: Vec<_> = ids
            .iter()
            .filter_map(|&id| get_image_by_id(&state.db_path, id).ok().flatten())
            .collect();
        match set_keeper_in_duplicate_group(&state.db_path, keeper_id, &imgs) {
            Ok(()) => respond_json(req, 200, json!({ "ok": true })),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/jobs/scan" {
        let body = match read_body_json(&mut req) {
            Ok(b) => b,
            Err(e) => return respond_err(req, 400, e),
        };
        let scan_path = body
            .get("path")
            .and_then(|v| v.as_str())
            .unwrap_or(".")
            .to_string();
        match start_background_job(state, "scan", move |db, stop| {
            let res = scan_and_save_images(Path::new(&scan_path), &db, None, 1000, Some(&stop))?;
            Ok(format!(
                "Varredura concluída: {} encontradas ({} novas).",
                res.images_found, res.new_inserted
            ))
        }) {
            Ok(()) => respond_json(req, 200, json!({ "ok": true })),
            Err(e) => respond_err(req, 409, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/jobs/classify" {
        let body = read_body_json(&mut req).unwrap_or_else(|_| json!({}));
        let force = body.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
        match start_background_job(state, "classify", move |db, stop| {
            let res = classify_images_batch(&db, "fast_local", "local-fast-v1", "", None, force, Some(&stop))?;
            Ok(format!(
                "Classificação concluída: {} imagem(ns) ({} fotos, {} prints, {} ícones).",
                res.classified_count, res.photos_found, res.screenshots_found, res.icons_found
            ))
        }) {
            Ok(()) => respond_json(req, 200, json!({ "ok": true })),
            Err(e) => respond_err(req, 409, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/jobs/hash" {
        let body = read_body_json(&mut req).unwrap_or_else(|_| json!({}));
        let force = body.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
        match start_background_job(state, "hash", move |db, stop| {
            let res = calculate_and_store_hashes(&db, "sha256", force, Some(&stop))?;
            Ok(format!(
                "Hashes concluídos: {} processada(s), {} grupo(s) duplicados.",
                res.processed, res.duplicate_groups
            ))
        }) {
            Ok(()) => respond_json(req, 200, json!({ "ok": true })),
            Err(e) => respond_err(req, 409, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/jobs/describe" {
        let body = read_body_json(&mut req).unwrap_or_else(|_| json!({}));
        let describe_ai = body
            .get("describe_ai")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("llava")
            .to_string();
        match start_background_job(state, "describe", move |db, stop| {
            let opts = ProcessOptions {
                model,
                describe_ai,
                use_face_detection: true,
                ..Default::default()
            };
            let res = process_images(&db, &opts, Some(&stop))?;
            Ok(format!(
                "Processamento concluído: {} ok, {} erro(s).",
                res.processed, res.errors
            ))
        }) {
            Ok(()) => respond_json(req, 200, json!({ "ok": true })),
            Err(e) => respond_err(req, 409, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/jobs/stop" {
        state.stop_flag.store(true, Ordering::Relaxed);
        respond_json(req, 200, json!({ "ok": true }));
        return;
    }

    if method == Method::Post && path == "/api/organize" {
        let body = match read_body_json(&mut req) {
            Ok(b) => b,
            Err(e) => return respond_err(req, 400, e),
        };
        let dest = body.get("dest").and_then(|v| v.as_str()).unwrap_or("").trim();
        if dest.is_empty() {
            return respond_err(req, 400, "Informe o diretório de destino");
        }
        let rule = match OrganizeRule::parse(body.get("rule").and_then(|v| v.as_str()).unwrap_or("date")) {
            Ok(r) => r,
            Err(e) => return respond_err(req, 400, e),
        };
        let mode = match TransferMode::parse(body.get("mode").and_then(|v| v.as_str()).unwrap_or("copy")) {
            Ok(m) => m,
            Err(e) => return respond_err(req, 400, e),
        };
        let opts = OrganizeOptions {
            destination: PathBuf::from(dest),
            rule,
            mode,
            only_unique: body.get("only_unique").and_then(|v| v.as_bool()).unwrap_or(true),
            dry_run: body.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(true),
            manifest_path: None,
        };
        match organize_images(&state.db_path, &opts, None) {
            Ok(summary) => respond_json(req, 200, json!(summary)),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    if method == Method::Post && path == "/api/verify" {
        let body = read_body_json(&mut req).unwrap_or_else(|_| json!({}));
        let reconcile = body
            .get("reconcile_dir")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let prune = body.get("prune").and_then(|v| v.as_bool()).unwrap_or(false);
        match verify_and_prune(&state.db_path, reconcile.as_deref(), prune) {
            Ok(summary) => respond_json(req, 200, json!(summary)),
            Err(e) => respond_err(req, 500, e),
        }
        return;
    }

    // Garante inicialização de conexão mesmo em rotas simples
    let _ = get_connection(&state.db_path);
    respond_err(req, 404, format!("Rota não encontrada: {path}"));
}

/// Inicia o servidor Web UI local em `bind_addr:port` (padrão `127.0.0.1:7860`).
pub fn serve_web_ui(
    db_path: &str,
    bind_addr: &str,
    port: u16,
    open_browser: bool,
    stop_flag: Arc<AtomicBool>,
) -> Result<()> {
    crate::db::init_db(db_path)?;
    let addr = format!("{bind_addr}:{port}");
    let server = Server::http(&addr)
        .map_err(|e| anyhow::anyhow!("Falha ao iniciar servidor Web UI em {addr}: {e}"))?;
    let url = format!("http://{addr}");
    info!("ImageSorter Web UI disponível em: {url} (Ctrl+C para encerrar)");

    if open_browser {
        open_in_system(Path::new(&url));
    }

    let state = Arc::new(AppState {
        db_path: db_path.to_string(),
        job: Mutex::new(JobState::default()),
        stop_flag: stop_flag.clone(),
    });

    while !stop_flag.load(Ordering::Relaxed) {
        match server.recv_timeout(std::time::Duration::from_millis(250)) {
            Ok(Some(req)) => {
                let st = state.clone();
                thread::spawn(move || handle_request(req, st));
            }
            Ok(None) => continue,
            Err(e) => {
                error!("Erro ao receber requisição HTTP: {e}");
                break;
            }
        }
    }
    info!("Servidor Web UI encerrado.");
    Ok(())
}

const INDEX_HTML: &str = r##"<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ImageSorter — Painel Local</title>
<style>
  :root{--bg:#0f172a;--panel:#1e293b;--card:#273449;--text:#f1f5f9;--muted:#94a3b8;--accent:#38bdf8;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;--border:#334155;}
  *{box-sizing:border-box} body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--text)}
  header{display:flex;align-items:center;justify-content:space-between;padding:12px 20px;background:#0b1220;border-bottom:1px solid var(--border);position:sticky;top:0;z-index:20}
  header h1{margin:0;font-size:18px;letter-spacing:.3px}
  nav{display:flex;gap:8px;flex-wrap:wrap}
  nav button{background:transparent;border:1px solid var(--border);color:var(--text);padding:7px 14px;border-radius:8px;cursor:pointer;font-size:13px}
  nav button.active,nav button:hover{background:var(--accent);color:#062033;border-color:var(--accent);font-weight:600}
  main{max-width:1280px;margin:0 auto;padding:18px}
  .job-banner{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:10px 14px;margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;font-size:13px}
  .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin-bottom:18px}
  .stat{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px}
  .stat .v{font-size:24px;font-weight:700;color:var(--accent)} .stat .k{font-size:12px;color:var(--muted);margin-top:4px}
  .panel{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;margin-bottom:16px}
  .row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
  input,select,textarea{background:#0b1220;border:1px solid var(--border);color:var(--text);padding:8px 10px;border-radius:8px;font-size:13px}
  button.btn{background:var(--accent);color:#062033;border:0;padding:8px 14px;border-radius:8px;cursor:pointer;font-weight:600;font-size:13px}
  button.btn.sec{background:var(--card);color:var(--text);border:1px solid var(--border)}
  button.btn.danger{background:var(--err);color:#fff}
  button.btn.ok{background:var(--ok);color:#052e16}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
  .card{background:var(--card);border:1px solid var(--border);border-radius:10px;overflow:hidden;cursor:pointer;display:flex;flex-direction:column}
  .card img{width:100%;height:150px;object-fit:cover;background:#0b1220}
  .card .meta{padding:8px 10px;font-size:12px}
  .badge{display:inline-block;padding:2px 7px;border-radius:999px;font-size:11px;background:#0b1220;color:var(--muted);border:1px solid var(--border);margin-right:4px}
  .badge.ok{color:var(--ok);border-color:var(--ok)} .badge.warn{color:var(--warn);border-color:var(--warn)}
  .dup-group{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px;margin-bottom:14px}
  .dup-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-top:8px}
  .modal{position:fixed;inset:0;background:rgba(0,0,0,.8);display:none;align-items:center;justify-content:center;z-index:50;padding:20px}
  .modal.open{display:flex}
  .modal-body{background:var(--panel);border:1px solid var(--border);border-radius:14px;max-width:1060px;width:100%;max-height:92vh;overflow:auto;padding:16px;display:grid;grid-template-columns:2fr 1fr;gap:16px}
  .canvas-wrap{position:relative;background:#0b1220;border-radius:8px;overflow:hidden;text-align:center}
  canvas#viewerCanvas{max-width:100%;max-height:68vh;cursor:crosshair}
  .hidden{display:none!important}
  table{width:100%;border-collapse:collapse;font-size:12px} th,td{border-bottom:1px solid var(--border);padding:6px 8px;text-align:left}
</style>
</head>
<body>
<header>
  <h1>ImageSorter</h1>
  <nav>
    <button data-tab="dash" class="active">Dashboard</button>
    <button data-tab="photos">Fotos</button>
    <button data-tab="people">Pessoas</button>
    <button data-tab="dups">Duplicatas</button>
    <button data-tab="org">Organizar</button>
  </nav>
</header>
<main>
  <div id="jobBanner" class="job-banner">
    <span id="jobMsg">Pronto.</span>
    <button id="btnStop" class="btn danger hidden" onclick="stopJob()">Interromper</button>
  </div>

  <section id="tab-dash">
    <div id="statsGrid" class="stats"></div>
    <div class="panel">
      <h3>Ações rápidas</h3>
      <div class="row">
        <input id="scanPath" placeholder="Caminho para escanear (ex: ./fotos)" style="min-width:280px" />
        <button class="btn" onclick="startJob('/api/jobs/scan',{path:val('scanPath')||'.'})">Escanear</button>
        <button class="btn sec" onclick="startJob('/api/jobs/classify',{force:false})">Classificar (Local)</button>
        <button class="btn sec" onclick="startJob('/api/jobs/hash',{force:false})">Calcular Hashes</button>
        <button class="btn sec" onclick="startJob('/api/jobs/describe',{describe_ai:false})">Biometria (YuNet+SFace)</button>
        <button class="btn sec" onclick="startJob('/api/jobs/describe',{describe_ai:true,model:'llava'})">Biometria + Ollama</button>
      </div>
    </div>
  </section>

  <section id="tab-photos" class="hidden">
    <div class="panel row">
      <input id="fQuery" placeholder="Busca FTS5 (nome, descrição, câmera)" style="min-width:240px" />
      <select id="fType"><option value="">Todos tipos</option><option value="photo">Fotos</option><option value="screenshot">Prints</option><option value="icon_or_graphic">Ícones</option><option value="other">Outros</option><option value="unclassified">Não class.</option></select>
      <select id="fStatus"><option value="">Todos status</option><option value="pending">Pendentes</option><option value="processed">Processadas</option><option value="skipped">Puladas</option><option value="error">Erros</option></select>
      <input id="fPerson" placeholder="Pessoa..." style="width:140px" />
      <button class="btn" onclick="loadPhotos()">Filtrar</button>
    </div>
    <div id="photoGrid" class="grid"></div>
  </section>

  <section id="tab-people" class="hidden">
    <div class="panel row">
      <label>Similaridade mín.: <input id="simThresh" type="number" step="0.05" min="0" max="1" value="0.35" style="width:80px"/></label>
      <button class="btn" onclick="loadSimilar()">Buscar Pares Semelhantes</button>
      <button class="btn sec" onclick="runCluster(false)">Simular Clustering</button>
      <button class="btn ok" onclick="runCluster(true)">Aplicar Clustering Seguro</button>
    </div>
    <div id="clusterOut" class="panel hidden"></div>
    <div id="similarOut"></div>
    <h3>Pessoas Catalogadas</h3>
    <div id="peopleGrid" class="grid"></div>
  </section>

  <section id="tab-dups" class="hidden">
    <div class="panel row">
      <select id="dupMode"><option value="exact">Exatas (SHA-256)</option><option value="near">Quase-idênticas (dHash Hamming)</option></select>
      <label>Distância máx.: <input id="dupDist" type="number" min="0" max="16" value="5" style="width:70px"/></label>
      <button class="btn" onclick="loadDups()">Atualizar</button>
    </div>
    <div id="dupsOut"></div>
  </section>

  <section id="tab-org" class="hidden">
    <div class="panel">
      <h3>Organizar / Exportar Acervo</h3>
      <div class="row">
        <input id="orgDest" placeholder="Pasta de destino" style="min-width:260px" />
        <select id="orgRule"><option value="date">Ano/Mês (EXIF)</option><option value="person">Por Pessoa</option><option value="type">Por Tipo</option><option value="flat">Pasta única</option></select>
        <select id="orgMode"><option value="copy">Copiar</option><option value="hardlink">Hardlink</option><option value="symlink">Symlink</option><option value="move">Mover</option></select>
        <label><input id="orgUnique" type="checkbox" checked /> Apenas únicas</label>
        <button class="btn sec" onclick="runOrganize(true)">Simular (dry-run)</button>
        <button class="btn ok" onclick="runOrganize(false)">Executar</button>
      </div>
      <div id="orgOut"></div>
    </div>
    <div class="panel">
      <h3>Verificar Integridade / Reconciliar / Prune</h3>
      <div class="row">
        <input id="verDir" placeholder="Pasta para reconciliar movidos (opcional)" style="min-width:280px" />
        <label><input id="verPrune" type="checkbox" /> Remover ausentes (prune)</label>
        <button class="btn" onclick="runVerify()">Verificar Banco</button>
      </div>
      <div id="verOut"></div>
    </div>
  </section>
</main>

<div id="modal" class="modal" onclick="if(event.target===this)closeModal()">
  <div class="modal-body">
    <div class="canvas-wrap"><canvas id="viewerCanvas"></canvas></div>
    <div>
      <div class="row" style="justify-content:space-between">
        <strong id="mTitle">Foto</strong>
        <button class="btn sec" onclick="closeModal()">Fechar</button>
      </div>
      <div class="row">
        <button class="btn sec" onclick="rotateCurrent(-90)">-90°</button>
        <button class="btn sec" onclick="rotateCurrent(90)">+90°</button>
        <button class="btn sec" onclick="rotateCurrent(180)">180°</button>
        <button class="btn sec" onclick="detectCurrent()">Detectar Rostos</button>
      </div>
      <p style="font-size:12px;color:var(--muted)">Arraste o mouse na imagem para selecionar um recorte manual.</p>
      <div class="row">
        <input id="mCropName" placeholder="Nome para o recorte" style="flex:1" />
        <button class="btn ok" onclick="saveManualCrop()">Salvar Recorte</button>
      </div>
      <div class="row"><input id="mPeople" placeholder="Pessoas (vírgula)" style="flex:1" /></div>
      <div class="row"><textarea id="mDesc" rows="5" style="width:100%" placeholder="Descrição..."></textarea></div>
      <button class="btn" onclick="saveMeta()">Salvar Metadados</button>
      <div id="mInfo" style="margin-top:10px;font-size:12px;color:var(--muted)"></div>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const val = id => $(id).value.trim();
async function api(url, opts) {
  const r = await fetch(url, opts);
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
  return d;
}
document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  document.querySelectorAll('main > section').forEach(s => s.classList.add('hidden'));
  $('tab-' + b.dataset.tab).classList.remove('hidden');
  if (b.dataset.tab === 'photos') loadPhotos();
  if (b.dataset.tab === 'people') loadPeople();
  if (b.dataset.tab === 'dups') loadDups();
});
async function refreshStats() {
  try {
    const {stats, job} = await api('/api/stats');
    $('jobMsg').textContent = job.running ? `[${job.kind}] ${job.message}` : (job.message || 'Pronto.');
    $('btnStop').classList.toggle('hidden', !job.running);
    const items = [
      ['Total', stats.total], ['Processadas', stats.processed], ['Pendentes', stats.pending],
      ['Puladas', stats.skipped], ['Erros', stats.errors], ['Pessoas', stats.known_people],
      ['Embeddings', stats.persisted_embeddings], ['Duplicatas', stats.duplicate_groups],
      ['Fotos Reais', stats.photos_count], ['Prints', stats.screenshots_count], ['Ícones', stats.icons_count],
      ['dHash', stats.dhashed_images]
    ];
    $('statsGrid').innerHTML = items.map(([k,v]) => `<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join('');
  } catch (e) { console.error(e); }
}
async function startJob(url, body) {
  try { await api(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)}); refreshStats(); }
  catch (e) { alert(e.message); }
}
async function stopJob() { await api('/api/jobs/stop', {method:'POST'}); }
async function loadPhotos() {
  const p = new URLSearchParams();
  if (val('fQuery')) p.set('q', val('fQuery'));
  if ($('fType').value) p.set('type', $('fType').value);
  if ($('fStatus').value) p.set('status', $('fStatus').value);
  if (val('fPerson')) p.set('person', val('fPerson'));
  const {images} = await api('/api/images?' + p);
  $('photoGrid').innerHTML = images.map(img => `
    <div class="card" onclick='openModal(${JSON.stringify(img)})'>
      <img loading="lazy" src="/api/file/${img.id}" alt="" />
      <div class="meta"><strong>${esc(img.file_name)}</strong><br/>
      <span class="badge">${img.image_type}</span><span class="badge">${img.status}</span></div>
    </div>`).join('') || '<p>Nenhuma imagem encontrada.</p>';
}
let curImg = null, curObj = null, dragStart = null, dragBox = null, curBoxes = [];
function openModal(img) {
  curImg = img; dragBox = null; curBoxes = [];
  $('mTitle').textContent = `#${img.id} ${img.file_name}`;
  $('mDesc').value = img.description || '';
  try { $('mPeople').value = JSON.parse(img.people_present || '[]').join(', '); } catch { $('mPeople').value = ''; }
  $('mInfo').textContent = `${img.width||'?'}x${img.height||'?'} | ${img.taken_at||'sem data'} | ${img.camera_model||''}`;
  $('modal').classList.add('open');
  loadCanvas();
  api(`/api/image/${img.id}/faces`).then(d => {
    curBoxes = (d.detections||[]).map(x => { try { return JSON.parse(x.bbox_json); } catch { return null; } }).filter(Boolean);
    drawCanvas();
  });
}
function closeModal() { $('modal').classList.remove('open'); }
function loadCanvas() {
  const im = new Image();
  im.onload = () => { curObj = im; drawCanvas(); };
  im.src = `/api/file/${curImg.id}?t=${Date.now()}`;
}
function drawCanvas() {
  if (!curObj) return;
  const c = $('viewerCanvas'), ctx = c.getContext('2d');
  c.width = curObj.naturalWidth; c.height = curObj.naturalHeight;
  ctx.drawImage(curObj, 0, 0);
  ctx.lineWidth = Math.max(2, Math.min(c.width, c.height) * 0.005);
  ctx.strokeStyle = '#22c55e';
  for (const b of curBoxes) {
    if (!b || b.length !== 4) continue;
    const [y1,x1,y2,x2] = b;
    ctx.strokeRect(x1/1000*c.width, y1/1000*c.height, (x2-x1)/1000*c.width, (y2-y1)/1000*c.height);
  }
  if (dragBox) {
    ctx.strokeStyle = '#38bdf8';
    ctx.strokeRect(dragBox[0], dragBox[1], dragBox[2]-dragBox[0], dragBox[3]-dragBox[1]);
  }
}
$('viewerCanvas').onmousedown = e => {
  const r = e.target.getBoundingClientRect(), sx = e.target.width / r.width, sy = e.target.height / r.height;
  dragStart = [(e.clientX - r.left) * sx, (e.clientY - r.top) * sy];
};
$('viewerCanvas').onmousemove = e => {
  if (!dragStart) return;
  const r = e.target.getBoundingClientRect(), sx = e.target.width / r.width, sy = e.target.height / r.height;
  const x = (e.clientX - r.left) * sx, y = (e.clientY - r.top) * sy;
  dragBox = [Math.min(dragStart[0],x), Math.min(dragStart[1],y), Math.max(dragStart[0],x), Math.max(dragStart[1],y)];
  drawCanvas();
};
window.onmouseup = () => { dragStart = null; };
async function rotateCurrent(angle) { await api(`/api/image/${curImg.id}/rotate`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({angle})}); loadCanvas(); }
async function detectCurrent() { const d = await api(`/api/image/${curImg.id}/detect`, {method:'POST'}); curBoxes = d.boxes_norm || []; drawCanvas(); alert(`${d.count} rosto(s) detectado(s).`); }
async function saveManualCrop() {
  if (!dragBox) return alert('Arraste na imagem para selecionar a região do rosto.');
  const label = val('mCropName'); if (!label) return alert('Digite o nome da pessoa.');
  await api(`/api/image/${curImg.id}/manual_crop`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({label, box:dragBox.map(Math.round)})});
  alert(`Recorte salvo como '${label}'.`); loadPhotos();
}
async function saveMeta() {
  const people = val('mPeople').split(',').map(s => s.trim()).filter(Boolean);
  await api(`/api/image/${curImg.id}/update`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({description:$('mDesc').value, people})});
  alert('Metadados salvos.'); loadPhotos();
}
async function loadPeople() {
  const {people} = await api('/api/people');
  $('peopleGrid').innerHTML = people.map(s => `
    <div class="card" style="cursor:default">
      <img src="/api/crop/${encodeURIComponent(s.person.person_label)}" onerror="this.style.visibility='hidden'" />
      <div class="meta"><strong>${esc(s.person.person_label)}</strong><br/>
      <span class="badge">${s.photo_count} foto(s)</span><span class="badge ok">${s.embedding_count} emb.</span>
      <div class="row" style="margin-top:6px"><input id="rn-${s.person.id}" placeholder="Novo nome / merge" style="width:120px" />
      <button class="btn sec" onclick="renamePerson('${escAttr(s.person.person_label)}','rn-${s.person.id}')">OK</button></div></div>
    </div>`).join('') || '<p>Nenhuma pessoa catalogada.</p>';
}
async function renamePerson(oldL, inpId) {
  const newL = val(inpId); if (!newL) return;
  await api('/api/people/rename', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({old_label:oldL, new_label:newL})});
  loadPeople();
}
async function loadSimilar() {
  const t = $('simThresh').value || 0.35;
  const {pairs} = await api(`/api/people/similar?threshold=${t}`);
  $('similarOut').innerHTML = pairs.map(p => `
    <div class="panel row" style="justify-content:space-between">
      <div><strong>${esc(p.first.person_label)}</strong> (${p.first_photo_count}) ↔ <strong>${esc(p.second.person_label)}</strong> (${p.second_photo_count})
      <span class="badge ok">${p.score.toFixed(3)} ${p.confidence}</span>
      ${p.co_occurs ? '<span class="badge warn">Co-ocorrem na mesma foto!</span>' : ''}</div>
      <div class="row" style="margin:0">
        <button class="btn sec" onclick="mergePair('${escAttr(p.second.person_label)}','${escAttr(p.first.person_label)}')">Manter ${esc(p.first.person_label)}</button>
        <button class="btn sec" onclick="mergePair('${escAttr(p.first.person_label)}','${escAttr(p.second.person_label)}')">Manter ${esc(p.second.person_label)}</button>
      </div>
    </div>`).join('') || '<div class="panel">Nenhum par semelhante encontrado.</div>';
}
async function mergePair(src, dst) {
  await api('/api/people/rename', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({old_label:src, new_label:dst})});
  loadPeople(); loadSimilar();
}
async function runCluster(apply) {
  const t = parseFloat($('simThresh').value || '0.55');
  const {clusters} = await api('/api/people/cluster', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({threshold:Math.max(t,0.45), apply})});
  $('clusterOut').classList.remove('hidden');
  $('clusterOut').innerHTML = clusters.length ? clusters.map(c => `<div><strong>${esc(c.canonical_label)}</strong> ← ${c.members.map(esc).join(', ')} ${apply ? `(${c.merged_count} atualizadas)` : '(simulação)'}</div>`).join('') : 'Nenhum cluster seguro sugerido.';
  if (apply) loadPeople();
}
async function loadDups() {
  const mode = $('dupMode').value, dist = $('dupDist').value || 5;
  const {groups} = await api(`/api/duplicates?mode=${mode}&distance=${dist}`);
  $('dupsOut').innerHTML = groups.map(g => `
    <div class="dup-group"><strong>${esc(g.hash)}</strong> (${g.count} cópias)
      <div class="dup-cards">${g.images.map(im => `
        <div class="card" style="cursor:default">
          <img loading="lazy" src="/api/file/${im.id}" />
          <div class="meta"><strong>${esc(im.file_name)}</strong><br/>
          ${im.width||'?'}x${im.height||'?'} | ${((im.file_size||0)/1024).toFixed(1)} KB<br/>
          ${im.is_duplicate===0?'<span class="badge ok">Principal</span>':'<span class="badge warn">Duplicata</span>'}
          ${g.recommended_keeper_id===im.id?'<span class="badge ok">Recomendada</span>':''}
          <div style="margin-top:6px"><button class="btn sec" onclick='setKeeper(${im.id},${JSON.stringify(g.images.map(x=>x.id))})'>Manter esta</button></div></div>
        </div>`).join('')}</div>
    </div>`).join('') || '<div class="panel">Nenhum grupo de duplicatas encontrado.</div>';
}
async function setKeeper(keeper_id, image_ids) {
  await api('/api/duplicates/keeper', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({keeper_id, image_ids})});
  loadDups();
}
async function runOrganize(dry_run) {
  try {
    const res = await api('/api/organize', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({dest:val('orgDest'), rule:$('orgRule').value, mode:$('orgMode').value, only_unique:$('orgUnique').checked, dry_run})});
    $('orgOut').innerHTML = `<p>${dry_run?'[DRY-RUN]':'[OK]'} ${res.applied} ação(ões), ${res.missing} ausente(s), ${res.errors} erro(s). ${res.manifest_path?`Manifesto: <code>${esc(res.manifest_path)}</code>`:''}</p>` +
      (res.preview.length ? `<table><tr><th>ID</th><th>Origem</th><th>Destino</th></tr>${res.preview.map(a=>`<tr><td>${a.image_id}</td><td>${esc(a.source)}</td><td>${esc(a.destination)}</td></tr>`).join('')}</table>` : '');
  } catch (e) { alert(e.message); }
}
async function runVerify() {
  const res = await api('/api/verify', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({reconcile_dir:val('verDir'), prune:$('verPrune').checked})});
  $('verOut').innerHTML = `<p>Checadas: ${res.total_checked} | Existentes: ${res.existing} | Reconciliadas: ${res.reconciled} | Removidas: ${res.pruned} | Ausentes: ${res.missing}</p>`;
}
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function escAttr(s){return String(s??'').replace(/\\/g,'\\\\').replace(/'/g,"\\'");}
refreshStats(); setInterval(refreshStats, 2500);
</script>
</body>
</html>
"##;
