//! Pipeline de avaliação visual de imagens: detecção facial local (YuNet),
//! reconhecimento biométrico (SFace) e descrição opcional com modelos de visão do Ollama.

use crate::db::{
    delete_face_detections_for_image, get_known_people, get_pending_images,
    get_persisted_reference_embeddings, get_statistics, init_db, insert_face_detection,
    register_known_person, register_known_person_with_embedding, reset_errors_to_pending,
    update_image_description, update_image_error, update_image_metadata, update_image_type,
    update_known_person_embedding, update_person_face_crop, KnownPerson,
};
use crate::face_cropper::{
    ensure_face_crop_for_person, extract_face_crops_in_memory, sanitize_person_filename,
    DEFAULT_CROPS_DIR,
};
use crate::face_recognition::FaceIdentityMatcher;
use crate::image_utils::{
    blob_to_embedding, embedding_to_blob, read_exif_metadata, read_image_dimensions_oriented,
    UnsupportedFormatError,
};
use crate::prompt::prompt_line;
use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use log::{debug, error, info, warn};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434";
pub const DEFAULT_MODEL: &str = "llava";
pub const DEFAULT_PROMPT: &str =
    "Descreva detalhadamente esta imagem em português, destacando o cenário geral, ambiente, objetos e ações.";

pub fn default_ollama_url() -> String {
    std::env::var("OLLAMA_HOST").unwrap_or_else(|_| DEFAULT_OLLAMA_URL.to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedPerson {
    pub id: String,
    pub descricao: String,
    pub bbox: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessSummary {
    pub processed: usize,
    pub errors: usize,
    pub total: usize,
    pub elapsed_seconds: u64,
}

#[derive(Debug, Clone)]
pub struct ProcessOptions {
    pub model: String,
    pub prompt: String,
    pub ollama_url: String,
    pub limit: Option<usize>,
    pub timeout_secs: u64,
    pub use_face_detection: bool,
    pub describe_ai: bool,
}

impl Default for ProcessOptions {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL.to_string(),
            prompt: DEFAULT_PROMPT.to_string(),
            ollama_url: default_ollama_url(),
            limit: None,
            timeout_secs: 120,
            use_face_detection: true,
            describe_ai: true,
        }
    }
}

/// Calcula o próximo identificador numérico livre (`Pessoa N`), evitando colisões após merges/renomeações.
pub fn next_person_id(known_people: &[KnownPerson]) -> u64 {
    let re = Regex::new(r"(?i)^Pessoa\s+(\d+)$").expect("regex");
    let max_num = known_people
        .iter()
        .filter_map(|p| {
            re.captures(&p.person_label)
                .and_then(|c| c.get(1))
                .and_then(|m| m.as_str().parse::<u64>().ok())
        })
        .max()
        .unwrap_or(0);
    max_num + 1
}

/// Constrói o prompt enviado ao Ollama incluindo o catálogo de pessoas já conhecidas.
pub fn build_prompt_with_catalog(base_prompt: &str, known_people: &[KnownPerson]) -> String {
    let mut lines = vec![base_prompt.trim().to_string(), String::new()];

    if !known_people.is_empty() {
        let next_id_num = known_people.len() + 1;
        lines.push("--- CATÁLOGO DE PESSOAS JÁ REGISTRADAS ---".to_string());
        lines.push(
            "IMPORTANTE: Você deve manter a CONSISTÊNCIA de identidade entre as imagens. A 'Pessoa 1' deve ser SEMPRE o mesmo indivíduo em todas as imagens onde ela aparecer."
                .to_string(),
        );
        lines.push("Perfis de pessoas já cadastradas:".to_string());
        for p in known_people {
            lines.push(format!("- {}: {}", p.person_label, p.description));
        }
        lines.push(String::new());
        lines.push(format!(
            "INSTRUÇÕES DE IDENTIFICAÇÃO:\n\
             1. Compare minuciosamente cada pessoa presente na imagem com os perfis do catálogo acima.\n\
             2. Se uma pessoa na foto for a mesma de algum perfil acima, use RIGOROSAMENTE o mesmo identificador (ex: 'Pessoa 1').\n\
             3. Se houver alguma pessoa que NÃO corresponda a nenhum perfil já catalogado, crie o próximo identificador sequencial (iniciando em 'Pessoa {next_id_num}') e descreva detalhadamente seus traços físicos e fisionômicos duradouros (rosto, formato dos olhos/nariz, tom de pele, cabelo, idade aparente, barba/marcas distintivas permanentes).\n\
             4. Ao final da resposta, inclua OBRIGATORIAMENTE duas seções no formato exato abaixo:\n\
             PESSOAS_PRESENTES: [\"Pessoa 1\", \"Pessoa 2\"] (ou [] se não houver pessoas)\n\
             NOVAS_PESSOAS: [{{\"id\": \"Pessoa X\", \"descricao\": \"características físicas detalhadas...\"}}] (ou [] se nenhuma nova pessoa foi introduzida)"
        ));
    } else {
        lines.push(
            "--- IDENTIFICAÇÃO DE PESSOAS (NOVO CATÁLOGO) ---\n\
             1. Para cada pessoa encontrada na imagem, atribua um identificador sequencial ('Pessoa 1', 'Pessoa 2', etc.).\n\
             2. Descreva detalhadamente os traços físicos e fisionômicos duradouros de cada pessoa (formato do rosto, cor/tipo de cabelo, tom de pele, idade aparente, traços distintivos permanentes) para que possamos identificá-la com precisão nas próximas fotos.\n\
             3. Ao final da resposta, inclua OBRIGATORIAMENTE duas seções no formato exato abaixo:\n\
             PESSOAS_PRESENTES: [\"Pessoa 1\", \"Pessoa 2\"] (ou [] se não houver pessoas)\n\
             NOVAS_PESSOAS: [{{\"id\": \"Pessoa 1\", \"descricao\": \"características fisionômicas duradouras...\"}}] (ou [] se não houver pessoas)"
                .to_string(),
        );
    }

    lines.join("\n")
}

/// Extrai novas pessoas catalogadas a partir da resposta textual do modelo de visão.
pub fn extract_new_people_from_response(
    response_text: &str,
    known_labels: &[String],
) -> Vec<ExtractedPerson> {
    if response_text.is_empty() {
        return Vec::new();
    }

    let existing: HashSet<&str> = known_labels.iter().map(|s| s.as_str()).collect();
    let mut registered = HashSet::new();
    let mut new_people = Vec::new();
    let re_num = Regex::new(r"\d+").expect("regex");

    let re_section =
        Regex::new(r"(?is)(?:NOVAS_PESSOAS|NOVA_PESSOA|NEW_PEOPLE)\s*:\s*(\[[^\]]*\])")
            .expect("regex");
    if let Some(cap) = re_section.captures(response_text) {
        if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(cap[1].trim()) {
            for item in items {
                if let Value::Object(map) = item {
                    let p_id = map
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let p_desc = map
                        .get("descricao")
                        .or_else(|| map.get("description"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let p_bbox = map
                        .get("box_2d")
                        .or_else(|| map.get("bbox"))
                        .cloned();
                    if let Some(nm) = re_num.find(p_id) {
                        let norm_id = format!("Pessoa {}", nm.as_str());
                        if !existing.contains(norm_id.as_str()) && registered.insert(norm_id.clone())
                        {
                            let descricao = if p_desc.is_empty() {
                                format!("Características registradas na primeira aparição de {norm_id}.")
                            } else {
                                p_desc
                            };
                            new_people.push(ExtractedPerson {
                                id: norm_id,
                                descricao,
                                bbox: p_bbox,
                            });
                        }
                    }
                }
            }
        }
    }

    if new_people.is_empty() {
        let re_fallback =
            Regex::new(r"(?i)\b(?:Pessoa|Person|Indiv[ií]duo)\s+(\d+)\s*[:\-–]\s*([^\n\r]+)")
                .expect("regex");
        for cap in re_fallback.captures_iter(response_text) {
            let norm_id = format!("Pessoa {}", &cap[1]);
            let desc = cap[2].trim().to_string();
            if !existing.contains(norm_id.as_str()) && registered.insert(norm_id.clone()) {
                new_people.push(ExtractedPerson {
                    id: norm_id,
                    descricao: desc,
                    bbox: None,
                });
            }
        }
    }

    new_people
}

/// Extrai a lista de pessoas presentes em formato JSON (`["Pessoa 1", "Pessoa 2"]`).
pub fn extract_people_from_response(response_text: &str) -> String {
    if response_text.is_empty() {
        return "[]".to_string();
    }

    let re_section =
        Regex::new(r"(?i)(?:PESSOAS_PRESENTES|PESSOAS|PEOPLE_PRESENT|PEOPLE)\s*:\s*(\[[^\]]*\])")
            .expect("regex");
    if let Some(cap) = re_section.captures(response_text) {
        if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(cap[1].trim()) {
            let cleaned: Vec<String> = items
                .into_iter()
                .filter_map(|v| match v {
                    Value::String(s) => {
                        let t = s.trim().to_string();
                        if t.is_empty() {
                            None
                        } else {
                            Some(t)
                        }
                    }
                    other => {
                        let s = other.to_string().trim().to_string();
                        if s.is_empty() || s == "null" {
                            None
                        } else {
                            Some(s)
                        }
                    }
                })
                .collect();
            return serde_json::to_string(&cleaned).unwrap_or_else(|_| "[]".to_string());
        }
    }

    let re_none = Regex::new(
        r"(?i)(?:PESSOAS_PRESENTES|PESSOAS|PEOPLE_PRESENT|PEOPLE)\s*:\s*(?:nenhuma|nenhum|0|none|\[\s*\]|sem pessoas)",
    )
    .expect("regex");
    if re_none.is_match(response_text) {
        return "[]".to_string();
    }

    let re_person = Regex::new(r"(?i)\b(?:Pessoa|Person|Indiv[ií]duo)\s+(\d+)\b").expect("regex");
    let mut normalized = Vec::new();
    for cap in re_person.captures_iter(response_text) {
        let name = format!("Pessoa {}", &cap[1]);
        if !normalized.contains(&name) {
            normalized.push(name);
        }
    }
    serde_json::to_string(&normalized).unwrap_or_else(|_| "[]".to_string())
}

pub fn build_face_crop_recognition_prompt(face_idx: usize, total_faces: usize) -> String {
    format!(
        "Descreva em português apenas o rosto central deste recorte (Rosto {face_idx} de {total_faces}). \
         Informe traços visíveis: formato do rosto, sobrancelhas, nariz, boca, cabelo e marcas distintivas. \
         Não invente detalhes de regiões desfocadas ou ocultas; explicite limitações de iluminação, \
         resolução ou oclusão. Não infira identidade, nome, etnia, personalidade ou saúde. \
         Não compare com outras pessoas. A identificação é feita separadamente por comparação visual. \
         Responda somente um objeto JSON: {{\"description\": \"descrição objetiva e curta do rosto\"}}."
    )
}

pub fn encode_image_file_base64(path: &Path) -> Result<String> {
    let bytes =
        fs::read(path).with_context(|| format!("Falha ao ler imagem '{}'", path.display()))?;
    Ok(BASE64.encode(&bytes))
}

#[derive(Debug, Clone)]
pub struct OllamaConnectionError(pub String);

impl std::fmt::Display for OllamaConnectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for OllamaConnectionError {}

/// Envia imagem (por caminho ou Base64) e prompt para `POST /api/generate` do Ollama.
pub fn query_ollama_vision(
    image_path: Option<&Path>,
    image_base64: Option<&str>,
    model: &str,
    prompt: &str,
    ollama_url: &str,
    timeout_secs: u64,
    response_format: Option<&str>,
) -> Result<String> {
    let encoded = match (image_base64, image_path) {
        (Some(b), _) => b.to_string(),
        (None, Some(p)) => encode_image_file_base64(p)?,
        (None, None) => bail!("É necessário fornecer 'image_path' ou 'image_base64'."),
    };

    let endpoint = format!("{}/api/generate", ollama_url.trim_end_matches('/'));
    let mut payload = json!({
        "model": model,
        "prompt": prompt,
        "images": [encoded],
        "stream": false,
        "options": { "temperature": 0, "seed": 42 }
    });
    if let Some(fmt) = response_format {
        payload["format"] = json!(fmt);
        payload["options"]["num_predict"] = json!(512);
    }

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .build()
        .into();

    let mut resp = agent
        .post(&endpoint)
        .header("Content-Type", "application/json")
        .send_json(&payload)
        .map_err(|e| {
            let msg = e.to_string();
            if msg.to_lowercase().contains("connection refused")
                || msg.to_lowercase().contains("failed to connect")
            {
                anyhow::Error::new(OllamaConnectionError(format!(
                    "Não foi possível conectar ao Ollama em '{ollama_url}'. Certifique-se de que o serviço do Ollama está rodando ('ollama serve')."
                )))
            } else {
                anyhow!("Erro ao consultar Ollama em '{endpoint}': {e}")
            }
        })?;

    let body: Value = resp.body_mut().read_json()?;
    Ok(body
        .get("response")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string())
}

/// Consulta `GET /api/tags` do Ollama e retorna os nomes dos modelos instalados localmente.
pub fn get_available_ollama_models(ollama_url: &str, timeout_secs: u64) -> Vec<String> {
    let endpoint = format!("{}/api/tags", ollama_url.trim_end_matches('/'));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .build()
        .into();

    let Ok(mut resp) = agent
        .get(&endpoint)
        .header("Accept", "application/json")
        .call()
    else {
        debug!("Não foi possível obter lista de modelos do Ollama em {ollama_url}");
        return Vec::new();
    };
    let Ok(body) = resp.body_mut().read_json::<Value>() else {
        return Vec::new();
    };
    body.get("models")
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.get("name").and_then(|n| n.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// Processa imagens pendentes no SQLite com biometria facial local (YuNet + SFace) e/ou Ollama Vision.
pub fn process_images(
    db_path: &str,
    opts: &ProcessOptions,
    stop_flag: Option<&AtomicBool>,
) -> Result<ProcessSummary> {
    init_db(db_path)?;
    let pending = get_pending_images(db_path, opts.limit)?;
    let total = pending.len();

    if total == 0 {
        info!("Nenhuma imagem pendente para processar no banco de dados.");
        return Ok(ProcessSummary {
            processed: 0,
            errors: 0,
            total: 0,
            elapsed_seconds: 0,
        });
    }

    let mut known_people = get_known_people(db_path)?;

    info!("{}", "=".repeat(60));
    info!("INICIANDO PROCESSAMENTO DE IMAGENS");
    info!(
        " - Banco de dados: {}",
        std::path::absolute(Path::new(db_path))
            .unwrap_or_else(|_| PathBuf::from(db_path))
            .display()
    );
    info!(
        " - Descrição da foto com IA: {}",
        if opts.describe_ai {
            "ATIVADA"
        } else {
            "DESATIVADA"
        }
    );
    if opts.describe_ai {
        info!(" - Modelo de visão: {}", opts.model);
        info!(" - Servidor Ollama: {}", opts.ollama_url);
    }
    info!(
        " - Detecção facial local (YuNet + SFace): {}",
        if opts.use_face_detection {
            "ATIVADA"
        } else {
            "DESATIVADA"
        }
    );
    info!(" - Total de imagens a processar: {total}");
    info!(" - Pessoas já catalogadas no banco: {}", known_people.len());
    info!("{}", "=".repeat(60));

    let matcher = if opts.use_face_detection {
        Some(FaceIdentityMatcher::default_conservative()?)
    } else {
        None
    };

    let mut persisted_refs: HashMap<String, Vec<[f64; 128]>> = if opts.use_face_detection {
        get_persisted_reference_embeddings(db_path)?
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().filter_map(|b| blob_to_embedding(&b)).collect()))
            .filter(|(_, v): &(_, Vec<[f64; 128]>)| !v.is_empty())
            .collect()
    } else {
        HashMap::new()
    };

    let mut processed_count = 0usize;
    let mut error_count = 0usize;
    let start_total = Instant::now();

    for (idx, row) in pending.iter().enumerate() {
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            info!("Processamento interrompido pelo usuário.");
            break;
        }

        info!(
            "[{}/{}] Avaliando imagem ID {}: {}",
            idx + 1,
            total,
            row.id,
            row.file_path
        );

        let file_path = Path::new(&row.file_path);
        if !file_path.exists() {
            let err_msg = format!("Arquivo não encontrado no disco: {}", row.file_path);
            error!("[ID {}] Falha: {err_msg}", row.id);
            update_image_error(db_path, row.id, &err_msg, "error")?;
            error_count += 1;
            continue;
        }

        let item_start = Instant::now();
        // Extrai metadados EXIF e dimensões orientadas quando possível
        let exif_meta = read_exif_metadata(file_path);
        let dims = read_image_dimensions_oriented(file_path);
        let cam = exif_meta.camera_details();
        let _ = update_image_metadata(
            db_path,
            row.id,
            dims.map(|d| d.0 as i64),
            dims.map(|d| d.1 as i64),
            exif_meta.taken_at.as_deref(),
            if cam.is_empty() { None } else { Some(cam.as_str()) },
        );

        struct PendingDetection {
            person_label: String,
            bbox_json: Option<String>,
            score: Option<f64>,
            embedding: Option<Vec<u8>>,
            crop_path: Option<String>,
        }

        struct ImageOutcome {
            description: String,
            people_json: String,
            model_used: String,
            provisional: Vec<KnownPerson>,
            detections: Vec<PendingDetection>,
            has_people: bool,
        }

        let outcome: Result<ImageOutcome> = (|| {
            let face_crops = if opts.use_face_detection {
                extract_face_crops_in_memory(file_path, None, 0.25, 400)?
            } else {
                Vec::new()
            };

            if opts.use_face_detection && face_crops.is_empty() {
                info!(
                    "[ID {}] Nenhum rosto detectado na imagem. Dispensando avaliação com IA.",
                    row.id
                );
                return Ok(ImageOutcome {
                    description: "Nenhum rosto detectado na imagem.".to_string(),
                    people_json: "[]".to_string(),
                    model_used: "face_detection_skip".to_string(),
                    provisional: Vec::new(),
                    detections: Vec::new(),
                    has_people: false,
                });
            }

            if !face_crops.is_empty() {
                info!(
                    "[ID {}] Detectado(s) {} rosto(s). Realizando reconhecimento biométrico local...",
                    row.id,
                    face_crops.len()
                );
                let matcher = matcher.as_ref().expect("matcher carregado");
                let mut identified_labels: Vec<String> = Vec::new();
                let mut provisional_people: Vec<KnownPerson> = Vec::new();
                let mut detections: Vec<PendingDetection> = Vec::new();

                for (f_idx, crop) in face_crops.iter().enumerate() {
                    if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        break;
                    }
                    let mut combined = known_people.clone();
                    combined.extend(provisional_people.iter().cloned());

                    let match_out = matcher.match_crop_with_refs(
                        &crop.image,
                        &combined,
                        &persisted_refs,
                        &identified_labels,
                    )?;
                    let match_res = match_out.match_result;
                    let emb_blob = match_out.embedding.as_ref().map(embedding_to_blob);
                    let bbox_json = serde_json::to_string(&crop.box_2d_norm).ok();

                    if match_res.status == "matched" {
                        if let Some(p_label) = match_res.person_label {
                            info!(
                                "[ID {}] Rosto {} reconhecido como '{p_label}' via SFace (score: {:.2})",
                                row.id,
                                f_idx + 1,
                                match_res.score.unwrap_or(0.0)
                            );
                            if let Some(e) = match_out.embedding {
                                persisted_refs.entry(p_label.clone()).or_default().push(e);
                            }
                            detections.push(PendingDetection {
                                person_label: p_label.clone(),
                                bbox_json,
                                score: match_res.score,
                                embedding: emb_blob,
                                crop_path: None,
                            });
                            identified_labels.push(p_label);
                            continue;
                        }
                    }

                    let next_id_num = next_person_id(&combined);
                    let p_label = format!("Pessoa {next_id_num}");
                    identified_labels.push(p_label.clone());

                    let crops_dir = Path::new(db_path)
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .map(|d| d.join("face_crops"))
                        .unwrap_or_else(|| PathBuf::from(DEFAULT_CROPS_DIR));
                    let _ = fs::create_dir_all(&crops_dir);
                    let safe_label = sanitize_person_filename(&p_label);
                    let crop_path_buf = crops_dir.join(format!("crop_{safe_label}.jpg"));
                    let crop_file_path = match fs::write(&crop_path_buf, &crop.image_bytes) {
                        Ok(()) => Some(
                            std::path::absolute(&crop_path_buf)
                                .unwrap_or(crop_path_buf)
                                .to_string_lossy()
                                .to_string(),
                        ),
                        Err(e) => {
                            debug!("Erro ao salvar recorte para {p_label}: {e}");
                            None
                        }
                    };

                    if let Some(e) = match_out.embedding {
                        persisted_refs.entry(p_label.clone()).or_default().push(e);
                    }

                    detections.push(PendingDetection {
                        person_label: p_label.clone(),
                        bbox_json: bbox_json.clone(),
                        score: match_res.score,
                        embedding: emb_blob.clone(),
                        crop_path: crop_file_path.clone(),
                    });

                    provisional_people.push(KnownPerson {
                        id: 0,
                        person_label: p_label.clone(),
                        description: "Catalogada via biometria facial.".to_string(),
                        first_seen_image_id: Some(row.id),
                        face_crop_path: crop_file_path,
                        face_bbox: bbox_json,
                        embedding: emb_blob,
                        created_at: None,
                        first_seen_file_path: Some(row.file_path.clone()),
                        first_seen_file_name: Some(row.file_name.clone()),
                    });
                    info!("[ID {}] Nova pessoa catalogada via biometria ({p_label})", row.id);
                }

                let (description, model_used) = if opts.describe_ai {
                    let scene_prompt = if !identified_labels.is_empty() {
                        format!(
                            "{}\n\nPessoas presentes na foto: {}. Descreva detalhadamente a foto em geral (cenário, ambiente, objetos, iluminação e ações).",
                            opts.prompt.trim(),
                            identified_labels.join(", ")
                        )
                    } else {
                        format!(
                            "{}\n\nDescreva detalhadamente a foto em geral (cenário, ambiente, objetos, iluminação e ações).",
                            opts.prompt.trim()
                        )
                    };
                    let desc = query_ollama_vision(
                        Some(file_path),
                        None,
                        &opts.model,
                        &scene_prompt,
                        &opts.ollama_url,
                        opts.timeout_secs,
                        None,
                    )?;
                    (desc, opts.model.clone())
                } else {
                    let desc = if !identified_labels.is_empty() {
                        format!(
                            "Reconhecimento facial biométrico local. Pessoas identificadas: {}.",
                            identified_labels.join(", ")
                        )
                    } else {
                        "Reconhecimento facial biométrico local.".to_string()
                    };
                    (desc, "biometric_sface".to_string())
                };

                let has_people = !identified_labels.is_empty();
                let people_json = serde_json::to_string(&identified_labels)?;
                Ok(ImageOutcome {
                    description,
                    people_json,
                    model_used,
                    provisional: provisional_people,
                    detections,
                    has_people,
                })
            } else if opts.describe_ai {
                let current_prompt = build_prompt_with_catalog(&opts.prompt, &known_people);
                let description = query_ollama_vision(
                    Some(file_path),
                    None,
                    &opts.model,
                    &current_prompt,
                    &opts.ollama_url,
                    opts.timeout_secs,
                    None,
                )?;
                let people_json = extract_people_from_response(&description);
                let known_labels: Vec<String> =
                    known_people.iter().map(|p| p.person_label.clone()).collect();
                let new_people = extract_new_people_from_response(&description, &known_labels);

                let mut added_people = Vec::new();
                for np in new_people {
                    let bbox_str = np.bbox.as_ref().and_then(|v| serde_json::to_string(v).ok());
                    if register_known_person(
                        db_path,
                        &np.id,
                        &np.descricao,
                        Some(row.id),
                        None,
                        bbox_str.as_deref(),
                    )? {
                        let crop_p = ensure_face_crop_for_person(db_path, &np.id, DEFAULT_CROPS_DIR);
                        added_people.push(KnownPerson {
                            id: 0,
                            person_label: np.id.clone(),
                            description: np.descricao.clone(),
                            first_seen_image_id: Some(row.id),
                            face_crop_path: crop_p,
                            face_bbox: bbox_str,
                            embedding: None,
                            created_at: None,
                            first_seen_file_path: Some(row.file_path.clone()),
                            first_seen_file_name: Some(row.file_name.clone()),
                        });
                        let preview: String = np.descricao.chars().take(80).collect();
                        info!(
                            "[ID {}] Novo perfil cadastrado no catálogo: {} - {preview}...",
                            row.id, np.id
                        );
                    }
                }
                let has_people = people_json != "[]";
                known_people.extend(added_people);
                Ok(ImageOutcome {
                    description,
                    people_json,
                    model_used: opts.model.clone(),
                    provisional: Vec::new(),
                    detections: Vec::new(),
                    has_people,
                })
            } else {
                Ok(ImageOutcome {
                    description: "Processamento concluído sem análise de IA.".to_string(),
                    people_json: "[]".to_string(),
                    model_used: "none".to_string(),
                    provisional: Vec::new(),
                    detections: Vec::new(),
                    has_people: false,
                })
            }
        })();

        match outcome {
            Ok(ImageOutcome {
                description,
                people_json,
                model_used,
                provisional,
                detections,
                has_people,
            }) => {
                for prov in provisional {
                    register_known_person_with_embedding(
                        db_path,
                        &prov.person_label,
                        &prov.description,
                        prov.first_seen_image_id,
                        prov.face_crop_path.as_deref(),
                        prov.face_bbox.as_deref(),
                        prov.embedding.as_deref(),
                    )?;
                    if let Some(ref cp) = prov.face_crop_path {
                        let _ = update_person_face_crop(
                            db_path,
                            &prov.person_label,
                            cp,
                            prov.face_bbox.as_deref(),
                        );
                    }
                    if let Some(ref emb) = prov.embedding {
                        let _ = update_known_person_embedding(db_path, &prov.person_label, emb);
                    }
                    known_people.push(prov);
                }

                if !detections.is_empty() {
                    let _ = delete_face_detections_for_image(db_path, row.id);
                    for d in detections {
                        let _ = insert_face_detection(
                            db_path,
                            row.id,
                            Some(&d.person_label),
                            d.bbox_json.as_deref(),
                            d.score,
                            d.embedding.as_deref(),
                            d.crop_path.as_deref(),
                        );
                    }
                }

                update_image_description(
                    db_path,
                    row.id,
                    &description,
                    &model_used,
                    Some(&people_json),
                    "processed",
                )?;
                if has_people {
                    let _ = update_image_type(db_path, row.id, "photo");
                }
                processed_count += 1;
                let elapsed = item_start.elapsed().as_secs_f64();
                let preview: String = description.replace('\n', " ").chars().take(140).collect();
                info!("[ID {}] Concluída ({elapsed:.2}s): {preview}", row.id);
            }
            Err(e) => {
                if e.is::<OllamaConnectionError>() {
                    error!("Falha crítica de conexão com o Ollama: {e}");
                    break;
                }
                let msg = e.to_string();
                if e.is::<UnsupportedFormatError>() {
                    update_image_error(db_path, row.id, &msg, "skipped")?;
                    warn!("[ID {}] Imagem pulada (formato não suportado): {msg}", row.id);
                } else {
                    update_image_error(db_path, row.id, &msg, "error")?;
                    error_count += 1;
                    error!("[ID {}] Falha ao avaliar imagem: {msg}", row.id);
                }
            }
        }
    }

    let total_elapsed = start_total.elapsed().as_secs_f64();
    let stats = get_statistics(db_path)?;
    info!("{}", "=".repeat(60));
    info!("RESUMO DO PROCESSAMENTO CONCLUÍDO");
    info!(" - Tempo total decorrido: {total_elapsed:.2} segundos");
    info!(" - Processadas com sucesso nesta sessão: {processed_count}");
    info!(" - Falhas / Erros nesta sessão: {error_count}");
    info!(
        " - Situação geral do banco: {}/{} concluídas ({} pendentes, {} com erro)",
        stats.processed, stats.total, stats.pending, stats.errors
    );
    info!("{}", "=".repeat(60));

    Ok(ProcessSummary {
        processed: processed_count,
        errors: error_count,
        total,
        elapsed_seconds: total_elapsed as u64,
    })
}

/// Assistente interativo no terminal para configurar e rodar a avaliação visual.
pub fn interactive_describe_prompt(db_path: &str) -> Result<Option<ProcessSummary>> {
    init_db(db_path)?;
    let mut stats = get_statistics(db_path)?;
    let ollama_url = default_ollama_url();

    println!("\n{}", "=".repeat(60));
    println!(" [*] AVALIACAO VISUAL DE IMAGENS COM IA (OLLAMA)");
    println!("{}", "=".repeat(60));
    println!(
        "Banco de Dados: {}",
        std::path::absolute(Path::new(db_path))
            .unwrap_or_else(|_| PathBuf::from(db_path))
            .display()
    );
    println!(" - Total de imagens:     {}", stats.total);
    println!(" - Imagens pendentes:    {}", stats.pending);
    println!(" - Imagens processadas:  {}", stats.processed);
    println!(" - Imagens com erro:     {}", stats.errors);
    println!(" - Pessoas catalogadas:  {}", stats.known_people);
    println!("{}", "-".repeat(60));

    if stats.pending == 0 {
        if stats.errors > 0 {
            println!(
                "[i] Nenhuma imagem pendente, mas existem {} com erro.",
                stats.errors
            );
            let retry = prompt_line("Deseja redefinir os erros para pendente e tentar novamente? [S/n]: ")
                .unwrap_or_else(|| "n".to_string())
                .to_lowercase();
            if !matches!(retry.as_str(), "n" | "nao" | "não") {
                reset_errors_to_pending(db_path)?;
                stats = get_statistics(db_path)?;
            } else {
                println!("Nenhuma imagem para processar. Retornando ao menu.");
                return Ok(None);
            }
        } else {
            println!("[OK] Todas as imagens cadastradas no banco já foram processadas!");
            return Ok(None);
        }
    }

    println!("\nModo de Processamento:");
    println!(" 1. Completo: Biometria Facial Local + Descrição da Foto com IA (Ollama) [Recomendado]");
    println!(" 2. Apenas Biometria Facial: Detecção e catalogação de pessoas (Sem chamada à IA)");
    let Some(mode_choice) = prompt_line("Escolha [1/2, Padrao: 1]: ") else {
        return Ok(None);
    };
    let describe_ai = mode_choice != "2";
    let mut selected_model = DEFAULT_MODEL.to_string();
    let mut custom_prompt = DEFAULT_PROMPT.to_string();

    if describe_ai {
        println!("\nConectando ao Ollama...");
        let models = get_available_ollama_models(&ollama_url, 4);
        if !models.is_empty() {
            println!("Modelos detectados no Ollama ({}):", models.len());
            for (i, m) in models.iter().enumerate() {
                let marker = if m.contains(DEFAULT_MODEL) {
                    " (Padrao sugerido)"
                } else {
                    ""
                };
                println!(" [{}] {m}{marker}", i + 1);
            }
            println!(" [{}] Digitar outro nome de modelo manualmente", models.len() + 1);
            let Some(choice) = prompt_line(&format!(
                "\nSelecione o modelo desejado [1-{}, Padrao: 1]: ",
                models.len() + 1
            )) else {
                return Ok(None);
            };
            if let Ok(idx) = choice.parse::<usize>() {
                if idx >= 1 && idx <= models.len() {
                    selected_model = models[idx - 1].clone();
                } else if idx == models.len() + 1 {
                    if let Some(custom) = prompt_line("Digite o nome exato do modelo no Ollama: ") {
                        if !custom.is_empty() {
                            selected_model = custom;
                        }
                    }
                }
            } else if !choice.is_empty() {
                selected_model = choice;
            }
        } else {
            warn!("Não foi possível listar modelos automaticamente em {ollama_url}.");
            if let Some(m) = prompt_line(&format!(
                "Digite o nome do modelo do Ollama [Padrao: {DEFAULT_MODEL}]: "
            )) {
                if !m.is_empty() {
                    selected_model = m;
                }
            }
        }
        println!("[OK] Modelo selecionado: {selected_model}");
    } else {
        println!("[OK] Modo selecionado: Apenas Biometria Facial Local (Sem IA).");
    }

    let limit = prompt_line(&format!(
        "\nLimite de imagens (pendentes: {}, Enter para todas): ",
        stats.pending
    ))
    .and_then(|s| s.parse::<usize>().ok())
    .filter(|&n| n > 0);

    if stats.errors > 0 {
        let retry_err = prompt_line(&format!(
            "\nDeseja incluir as {} imagens com erro anterior? [s/N]: ",
            stats.errors
        ))
        .unwrap_or_default()
        .to_lowercase();
        if matches!(retry_err.as_str(), "s" | "sim" | "y" | "yes") {
            reset_errors_to_pending(db_path)?;
        }
    }

    if describe_ai {
        println!("\nOpcoes de Prompt:");
        println!(" 1. Prompt padrao inteligente [Recomendado]");
        println!(" 2. Digitar prompt customizado");
        if prompt_line("Escolha [1/2, Padrao: 1]: ").as_deref() == Some("2") {
            if let Some(p) = prompt_line("Digite o prompt customizado: ") {
                if !p.is_empty() {
                    custom_prompt = p;
                }
            }
        }
    }

    let opts = ProcessOptions {
        model: selected_model,
        prompt: custom_prompt,
        ollama_url,
        limit,
        timeout_secs: 120,
        use_face_detection: true,
        describe_ai,
    };
    let summary = process_images(db_path, &opts, None)?;
    Ok(Some(summary))
}
