//! Visualizador de fotos em modo CLI, rotação de imagens em disco (com orientação EXIF)
//! e criação de recortes faciais manuais.

use crate::db::{
    get_all_images, get_known_people, parse_people_list, register_known_person,
    update_image_people_present, update_person_face_crop,
};
use crate::face_cropper::{
    extract_face_crops_in_memory, sanitize_person_filename, DEFAULT_CROPS_DIR,
};
use crate::prompt::{open_in_system, prompt_line};
use anyhow::Result;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageFormat};
use log::{error, info};
use std::fs::{self, File};
use std::io::{BufReader, Cursor};
use std::path::{Path, PathBuf};

fn read_exif_orientation(path: &Path) -> u32 {
    let Ok(file) = File::open(path) else {
        return 1;
    };
    let mut reader = BufReader::new(file);
    exif::Reader::new()
        .read_from_container(&mut reader)
        .ok()
        .and_then(|e| {
            e.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
                .and_then(|f| f.value.get_uint(0))
        })
        .unwrap_or(1)
}

fn apply_exif_orientation(img: DynamicImage, orientation: u32) -> DynamicImage {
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

/// Rotaciona um arquivo de imagem em disco (ângulo positivo = sentido horário).
/// Aplica orientação EXIF antes de rotacionar e salva preservando o formato suportado.
pub fn rotate_image_file(file_path: &Path, angle: i32) -> bool {
    if !file_path.is_file() {
        return false;
    }
    let orientation = read_exif_orientation(file_path);
    let img = match image::open(file_path) {
        Ok(i) => apply_exif_orientation(i, orientation),
        Err(e) => {
            error!("Erro ao abrir imagem '{}' para rotação: {e}", file_path.display());
            return false;
        }
    };

    let cw = angle.rem_euclid(360);
    let rotated = match cw {
        0 => return true,
        90 => img.rotate90(),
        180 => img.rotate180(),
        270 => img.rotate270(),
        _ => {
            error!("Ângulo de rotação não suportado: {angle} (use 90, -90, 180 ou 270)");
            return false;
        }
    };

    let fmt = ImageFormat::from_path(file_path).unwrap_or(ImageFormat::Jpeg);
    let res = match fmt {
        ImageFormat::Jpeg => File::create(file_path).map_err(anyhow::Error::from).and_then(|mut f| {
            let rgb = DynamicImage::ImageRgb8(rotated.to_rgb8());
            let mut enc = JpegEncoder::new_with_quality(&mut f, 95);
            enc.encode_image(&rgb).map_err(anyhow::Error::from)
        }),
        ImageFormat::Png | ImageFormat::WebP | ImageFormat::Bmp | ImageFormat::Gif | ImageFormat::Tiff => {
            rotated.save_with_format(file_path, fmt).map_err(anyhow::Error::from)
        }
        _ => rotated.save(file_path).map_err(anyhow::Error::from),
    };

    match res {
        Ok(()) => {
            info!("Imagem rotacionada {angle}° com sucesso: {}", file_path.display());
            true
        }
        Err(e) => {
            error!("Erro ao salvar imagem rotacionada '{}': {e}", file_path.display());
            false
        }
    }
}

#[derive(Debug, Clone)]
pub struct ManualCropResult {
    pub image: DynamicImage,
    pub jpeg_bytes: Vec<u8>,
    pub box_2d_norm: [i32; 4],
}

/// Recorta manualmente uma região da imagem original em coordenadas de pixel `(left, top, right, bottom)`.
pub fn create_manual_face_crop(
    image_path: &Path,
    bbox: (i32, i32, i32, i32),
    output_crop_path: Option<&Path>,
) -> Option<ManualCropResult> {
    if !image_path.is_file() {
        return None;
    }
    let img = image::open(image_path).ok()?;
    let orig_w = img.width() as i32;
    let orig_h = img.height() as i32;
    if orig_w <= 0 || orig_h <= 0 {
        return None;
    }

    let l = bbox.0.clamp(0, orig_w - 1);
    let t = bbox.1.clamp(0, orig_h - 1);
    let r = bbox.2.clamp(l + 1, orig_w);
    let b = bbox.3.clamp(t + 1, orig_h);

    let rgb = img.to_rgb8();
    let sub = image::imageops::crop_imm(&rgb, l as u32, t as u32, (r - l) as u32, (b - t) as u32)
        .to_image();
    let crop_img = DynamicImage::ImageRgb8(sub);

    let box_2d_norm = [
        ((t as f64 / orig_h as f64) * 1000.0).round() as i32,
        ((l as f64 / orig_w as f64) * 1000.0).round() as i32,
        ((b as f64 / orig_h as f64) * 1000.0).round() as i32,
        ((r as f64 / orig_w as f64) * 1000.0).round() as i32,
    ];

    let mut buf = Cursor::new(Vec::new());
    let mut enc = JpegEncoder::new_with_quality(&mut buf, 95);
    enc.encode_image(&crop_img).ok()?;
    let jpeg_bytes = buf.into_inner();

    if let Some(out) = output_crop_path {
        if let Some(parent) = out.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(out, &jpeg_bytes);
    }

    Some(ManualCropResult {
        image: crop_img,
        jpeg_bytes,
        box_2d_norm,
    })
}

/// Visualizador e gerenciador interativo de fotos pelo terminal (CLI).
pub fn run_cli_photo_viewer(
    db_path: &str,
    initial_image_id: Option<i64>,
    filter_person: Option<&str>,
) -> Result<()> {
    let mut images = get_all_images(db_path, None, filter_person, None, None)?;
    if images.is_empty() {
        println!("\nNenhuma imagem encontrada no banco de dados.");
        return Ok(());
    }

    let mut idx = initial_image_id
        .and_then(|id| images.iter().position(|im| im.id == id))
        .unwrap_or(0);

    println!("\n{}", "=".repeat(65));
    println!("VISUALIZADOR INTERATIVO DE FOTOS E NOMEAÇÃO (CLI)");
    println!("{}", "=".repeat(65));
    println!("Total de imagens carregadas: {}", images.len());

    while idx < images.len() {
        let img = images[idx].clone();
        let people = parse_people_list(img.people_present.as_deref());
        let p_str = if people.is_empty() {
            "(Nenhuma pessoa registrada)".to_string()
        } else {
            people.join(", ")
        };
        let type_str = match img.image_type.as_str() {
            "photo" => "Foto Real",
            "screenshot" => "Print de Tela",
            "icon_or_graphic" => "Ícone / Asset",
            "other" => "Outro / Documento",
            _ => "Não Classificada",
        };

        println!("{}", "-".repeat(65));
        println!(
            "Foto [{}/{}] (ID: {}) — {}",
            idx + 1,
            images.len(),
            img.id,
            img.file_name
        );
        println!(" Tipo: {type_str}");
        println!(" Caminho: {}", img.file_path);
        println!(" Pessoas presentes: {p_str}");
        println!(
            " Descrição: {}",
            img.description.as_deref().unwrap_or("(Sem descrição)")
        );

        println!("\nOpções:");
        println!(" [o] Abrir foto no visualizador padrão do sistema operacional");
        println!(" [r] Rotacionar foto (90° horário / anti-horário / 180°)");
        println!(" [c] Criar recorte/crop manual de pessoa");
        println!(" [n] Nomear / Adicionar pessoa nesta foto");
        println!(" [d] Detectar rostos com YuNet");
        println!(" [ENTER / p] Próxima foto");
        println!(" [a] Foto anterior");
        println!(" [q] Sair do visualizador");

        let Some(choice) = prompt_line("\nEscolha uma opção: ") else {
            break;
        };
        match choice.to_lowercase().as_str() {
            "q" => break,
            "o" => {
                open_in_system(Path::new(&img.file_path));
            }
            "r" => {
                println!("\nOpções de Rotação:");
                println!(" [1] 90° Horário (+90°)");
                println!(" [2] 90° Anti-horário (-90°)");
                println!(" [3] 180°");
                let r_opt = prompt_line("Escolha [1/2/3, Padrão: 1]: ").unwrap_or_default();
                let ang = match r_opt.as_str() {
                    "2" => -90,
                    "3" => 180,
                    _ => 90,
                };
                if rotate_image_file(Path::new(&img.file_path), ang) {
                    println!("[OK] Foto rotacionada {ang}° com sucesso!");
                    images = get_all_images(db_path, None, filter_person, None, None)?;
                } else {
                    println!("[!] Falha ao rotacionar imagem {}", img.file_path);
                }
            }
            "c" => {
                let p = Path::new(&img.file_path);
                if !p.is_file() {
                    println!("[!] Arquivo de imagem não encontrado no disco.");
                    continue;
                }
                let Ok(dims) = image::image_dimensions(p) else {
                    println!("[!] Não foi possível ler dimensões da imagem.");
                    continue;
                };
                let (w, h) = (dims.0 as i32, dims.1 as i32);
                println!("\nDimensões da imagem original: {w}x{h} px");
                let coords = prompt_line(
                    "Informe 'left, top, right, bottom' (Enter para recorte central): ",
                )
                .unwrap_or_default();
                let bbox = if coords.contains(',') {
                    let parts: Vec<i32> = coords
                        .split(',')
                        .filter_map(|s| s.trim().parse::<i32>().ok())
                        .collect();
                    if parts.len() == 4 {
                        (parts[0], parts[1], parts[2], parts[3])
                    } else {
                        println!("[!] Coordenadas inválidas.");
                        continue;
                    }
                } else {
                    let mx = (w as f32 * 0.25) as i32;
                    let my = (h as f32 * 0.15) as i32;
                    (mx, my, w - mx, h - my)
                };

                let p_name = prompt_line("Digite o nome da pessoa para este recorte: ")
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("Pessoa {}", images.len() + 1));

                let crops_dir = Path::new(db_path)
                    .parent()
                    .filter(|d| !d.as_os_str().is_empty())
                    .map(|d| d.join("face_crops"))
                    .unwrap_or_else(|| PathBuf::from(DEFAULT_CROPS_DIR));
                let _ = fs::create_dir_all(&crops_dir);
                let out_crop = crops_dir.join(format!("crop_{}.jpg", sanitize_person_filename(&p_name)));
                let out_str = std::path::absolute(&out_crop)
                    .unwrap_or_else(|_| out_crop.clone())
                    .to_string_lossy()
                    .to_string();

                if let Some(res) = create_manual_face_crop(p, bbox, Some(&out_crop)) {
                    let mut cur_list = people.clone();
                    if !cur_list.contains(&p_name) {
                        cur_list.push(p_name.clone());
                        update_image_people_present(db_path, img.id, &cur_list)?;
                    }
                    let bbox_json = serde_json::to_string(&res.box_2d_norm).ok();
                    let known: Vec<String> = get_known_people(db_path)?
                        .into_iter()
                        .map(|kp| kp.person_label)
                        .collect();
                    if !known.contains(&p_name) {
                        register_known_person(
                            db_path,
                            &p_name,
                            "Identificado por recorte manual.",
                            Some(img.id),
                            Some(&out_str),
                            bbox_json.as_deref(),
                        )?;
                    } else {
                        update_person_face_crop(db_path, &p_name, &out_str, bbox_json.as_deref())?;
                    }
                    println!("[OK] Recorte manual criado e '{p_name}' salvo com sucesso!");
                    images = get_all_images(db_path, None, filter_person, None, None)?;
                }
            }
            "n" => {
                if let Some(new_p) =
                    prompt_line("Digite o nome da pessoa a adicionar/atribuir nesta foto: ")
                {
                    if !new_p.is_empty() {
                        let mut cur_list = people.clone();
                        if !cur_list.contains(&new_p) {
                            cur_list.push(new_p.clone());
                        }
                        update_image_people_present(db_path, img.id, &cur_list)?;
                        println!("[OK] '{new_p}' adicionado à foto {}.", img.id);
                        images = get_all_images(db_path, None, filter_person, None, None)?;
                    }
                }
            }
            "d" => {
                let p = Path::new(&img.file_path);
                if p.is_file() {
                    match extract_face_crops_in_memory(p, None, 0.25, 400) {
                        Ok(crops) => {
                            println!("[OK] Detectado(s) {} rosto(s) na foto.", crops.len());
                            if !crops.is_empty() {
                                let p_names: Vec<String> = (1..=crops.len())
                                    .map(|i| format!("Pessoa {i}"))
                                    .collect();
                                update_image_people_present(db_path, img.id, &p_names)?;
                                images = get_all_images(db_path, None, filter_person, None, None)?;
                            }
                        }
                        Err(e) => println!("[!] Erro na detecção facial: {e}"),
                    }
                } else {
                    println!("[!] Arquivo de imagem não encontrado no disco.");
                }
            }
            "a" => {
                if idx > 0 {
                    idx -= 1;
                } else {
                    println!("Você já está na primeira foto.");
                }
            }
            _ => {
                idx += 1;
            }
        }
    }

    Ok(())
}
