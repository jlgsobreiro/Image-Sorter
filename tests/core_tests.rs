use image::{DynamicImage, Rgb, RgbImage, Rgba, RgbaImage};
use imagesorter::db::{
    delete_image_by_id, get_all_images, get_connection,
    get_image_type_statistics, get_images_for_classification, get_known_people, get_pending_images,
    get_person_images, get_real_photos, get_statistics, get_unique_images, init_db,
    insert_images_batch, register_known_person, rename_or_merge_known_person,
    reset_errors_to_pending, search_images, update_image_description, update_image_duplicate_status,
    update_image_error, update_image_hash, update_image_type, NewImageRecord,
};
use imagesorter::describe_images::{
    build_prompt_with_catalog, extract_new_people_from_response, extract_people_from_response,
    get_available_ollama_models, next_person_id, process_images, query_ollama_vision,
    ProcessOptions,
};
use imagesorter::duplicate_finder::{
    calculate_and_store_hashes, compute_file_hash, compute_perceptual_hash, export_unique_images,
    find_duplicates, set_keeper_in_duplicate_group,
};
use imagesorter::face_cropper::parse_bounding_box;
use imagesorter::image_classifier::{
    classify_image_with_ai, classify_images_batch, export_real_photos,
    parse_classification_response, FastImageClassifier,
};
use imagesorter::photo_viewer::{create_manual_face_crop, rotate_image_file};
use imagesorter::scan_images::scan_and_save_images;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::thread;
use tempfile::TempDir;

fn db_file(dir: &TempDir, name: &str) -> String {
    dir.path().join(name).to_string_lossy().to_string()
}

fn spawn_mock_ollama_server(response_body: String) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}");
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 65536];
            let _ = stream.read(&mut buf);
            let http = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            let _ = stream.write_all(http.as_bytes());
            let _ = stream.flush();
        }
    });
    (url, handle)
}

#[test]
fn test_schema_migration_from_legacy_db() {
    let dir = TempDir::new().unwrap();
    let db = db_file(&dir, "legacy.db");
    {
        let conn = get_connection(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT UNIQUE NOT NULL,
                file_name TEXT NOT NULL,
                file_size INTEGER,
                status TEXT DEFAULT 'pending',
                description TEXT,
                model_used TEXT,
                error_message TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                processed_at TIMESTAMP
            );",
        )
        .unwrap();
    }
    init_db(&db).unwrap();
    let conn = get_connection(&db).unwrap();
    let mut stmt = conn.prepare("PRAGMA table_info(images);").unwrap();
    let cols: Vec<String> = stmt
        .query_map([], |r| r.get::<_, String>(1))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    for expected in ["people_present", "image_hash", "is_duplicate", "image_type"] {
        assert!(cols.contains(&expected.to_string()), "faltando coluna {expected}");
    }
}

#[test]
fn test_scan_insert_dedup_and_stats() {
    let dir = TempDir::new().unwrap();
    let db = db_file(&dir, "images.db");
    let img_dir = dir.path().join("pics");
    let sub = img_dir.join("sub");
    fs::create_dir_all(&sub).unwrap();

    RgbImage::new(20, 20).save(img_dir.join("a.jpg")).unwrap();
    RgbImage::new(20, 20).save(sub.join("b.PNG")).unwrap();
    fs::write(img_dir.join("note.txt"), b"ignore me").unwrap();

    let res = scan_and_save_images(&img_dir, &db, None, 1, None).unwrap();
    assert_eq!(res.images_found, 2);
    assert_eq!(res.new_inserted, 2);
    assert_eq!(res.scanned_files, 3);
    assert!(!res.interrupted);

    // Nova varredura não duplica registros
    let res2 = scan_and_save_images(&img_dir, &db, None, 10, None).unwrap();
    assert_eq!(res2.new_inserted, 0);

    let stats = get_statistics(&db).unwrap();
    assert_eq!(stats.total, 2);
    assert_eq!(stats.pending, 2);
    assert_eq!(stats.processed, 0);
}

#[test]
fn test_rename_merge_people_and_search() {
    let dir = TempDir::new().unwrap();
    let db = db_file(&dir, "people.db");
    insert_images_batch(
        &db,
        &[
            NewImageRecord {
                file_path: "/f1.jpg".into(),
                file_name: "f1.jpg".into(),
                file_size: Some(10),
            },
            NewImageRecord {
                file_path: "/f2.jpg".into(),
                file_name: "f2.jpg".into(),
                file_size: Some(20),
            },
        ],
    )
    .unwrap();

    assert!(register_known_person(&db, "Pessoa 1", "desc 1", Some(1), None, None).unwrap());
    assert!(!register_known_person(&db, "Pessoa 1", "dup", Some(1), None, None).unwrap());
    assert!(register_known_person(&db, "Pessoa 2", "desc 2", Some(2), None, None).unwrap());

    update_image_description(&db, 1, "Praia ensolarada", "llava", Some(r#"["Pessoa 1","Pessoa 2"]"#), "processed").unwrap();
    update_image_description(&db, 2, "Parque", "llava", Some(r#"["Pessoa 2"]"#), "processed").unwrap();

    // Merge Pessoa 2 -> Pessoa 1 deduplica lista na foto 1
    let merge = rename_or_merge_known_person(&db, "Pessoa 2", "Pessoa 1", None).unwrap();
    assert_eq!(merge.action, "merged");
    assert_eq!(merge.affected_images, 2);
    assert_eq!(get_person_images(&db, "Pessoa 1").unwrap().len(), 2);

    let p1_img = get_all_images(&db, None, Some("Pessoa 1"), None, None).unwrap();
    assert_eq!(p1_img[0].people_present.as_deref(), Some(r#"["Pessoa 1"]"#));

    // Rename Pessoa 1 -> Carlos
    let ren = rename_or_merge_known_person(&db, "Pessoa 1", "Carlos", Some("Cabelo castanho")).unwrap();
    assert_eq!(ren.action, "renamed");
    assert_eq!(ren.affected_images, 2);
    let known = get_known_people(&db).unwrap();
    assert_eq!(known.len(), 1);
    assert_eq!(known[0].person_label, "Carlos");
    assert_eq!(known[0].description, "Cabelo castanho");

    // Search
    let found = search_images(&db, Some("Carlos"), Some("processed"), Some("Praia"), 10).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].id, 1);

    assert_eq!(next_person_id(&known), 1);

    // Erro e reset
    update_image_error(&db, 2, "timeout", "error").unwrap();
    assert_eq!(get_pending_images(&db, None).unwrap().len(), 0);
    assert_eq!(reset_errors_to_pending(&db).unwrap(), 1);
    assert_eq!(get_pending_images(&db, None).unwrap().len(), 1);

    assert!(delete_image_by_id(&db, 2).unwrap());
    assert_eq!(get_statistics(&db).unwrap().total, 1);
}

#[test]
fn test_duplicates_hashing_keeper_and_export_unique() {
    let dir = TempDir::new().unwrap();
    let db = db_file(&dir, "dup.db");
    let src = dir.path().join("src");
    let out = dir.path().join("unique_out");
    fs::create_dir_all(&src).unwrap();

    let p1 = src.join("img1.png");
    let p2 = src.join("img1_copy.png");
    let p3 = src.join("img2.png");

    let mut im1 = RgbImage::new(64, 64);
    for (x, y, px) in im1.enumerate_pixels_mut() {
        *px = Rgb([(x * 4) as u8, (y * 4) as u8, 120]);
    }
    im1.save(&p1).unwrap();
    fs::copy(&p1, &p2).unwrap();

    let mut im2 = RgbImage::new(64, 64);
    for (x, y, px) in im2.enumerate_pixels_mut() {
        *px = Rgb([((63 - x) * 4) as u8, 200, (y * 4) as u8]);
    }
    im2.save(&p3).unwrap();

    assert_eq!(compute_file_hash(&p1), compute_file_hash(&p2));
    assert_ne!(compute_file_hash(&p1), compute_file_hash(&p3));
    assert_eq!(compute_perceptual_hash(&p1, 8), compute_perceptual_hash(&p2, 8));
    assert_ne!(compute_perceptual_hash(&p1, 8), compute_perceptual_hash(&p3, 8));

    scan_and_save_images(&src, &db, None, 10, None).unwrap();
    let hres = calculate_and_store_hashes(&db, "sha256", true, None).unwrap();
    assert_eq!(hres.processed, 3);
    assert_eq!(hres.duplicate_groups, 1);
    assert_eq!(hres.duplicate_images_total, 2);

    let groups = find_duplicates(&db).unwrap();
    assert_eq!(groups.len(), 1);
    let keeper_id = groups[0].images[1].id;
    set_keeper_in_duplicate_group(&db, keeper_id, &groups[0].images).unwrap();

    let unique = get_unique_images(&db).unwrap();
    assert_eq!(unique.len(), 2);
    assert!(unique.iter().any(|u| u.id == keeper_id));

    let exp = export_unique_images(&db, Some(&out), false, None).unwrap();
    assert_eq!(exp.status, "success");
    assert_eq!(exp.exported_count, 2);
    assert_eq!(exp.duplicates_avoided, 1);
    assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
}

#[test]
fn test_image_classifier_db_fast_local_and_export_photos() {
    let dir = TempDir::new().unwrap();
    let db = db_file(&dir, "cls.db");

    // 1. Ícone RGBA transparente 64x64
    let icon_path = dir.path().join("icon.png");
    let mut icon = RgbaImage::from_pixel(64, 64, Rgba([0, 0, 0, 0]));
    for y in 16..48 {
        for x in 16..48 {
            icon.put_pixel(x, y, Rgba([255, 120, 0, 255]));
        }
    }
    icon.save(&icon_path).unwrap();
    let icon_res = FastImageClassifier::classify_path(&icon_path);
    assert_eq!(icon_res.image_type, "icon_or_graphic");

    // 2. Screenshot 1920x1080 com barras e linhas horizontais
    let ss_path = dir.path().join("capture.png");
    let mut ss = RgbImage::from_pixel(1920, 1080, Rgb([240, 240, 240]));
    for y in 0..40 {
        for x in 0..1920 {
            ss.put_pixel(x, y, Rgb([50, 50, 50]));
        }
    }
    for y in 40..1080 {
        for x in 0..250 {
            ss.put_pixel(x, y, Rgb([220, 220, 220]));
        }
    }
    for y in (80..800).step_by(30) {
        for x in 280..1100 {
            ss.put_pixel(x, y, Rgb([20, 20, 20]));
            ss.put_pixel(x, y + 1, Rgb([20, 20, 20]));
        }
    }
    ss.save(&ss_path).unwrap();
    let ss_res = FastImageClassifier::classify_path(&ss_path);
    assert_eq!(ss_res.image_type, "screenshot");

    // 3. Foto real sintética com gradientes suaves + variação diagonal
    let photo_path = dir.path().join("photo.jpg");
    let mut photo = RgbImage::new(600, 400);
    for (x, y, px) in photo.enumerate_pixels_mut() {
        let fx = x as f32 / 600.0;
        let fy = y as f32 / 400.0;
        let n = ((x * 37 + y * 17) % 13) as f32;
        let r = ((fx * std::f32::consts::PI).sin() * 200.0 + 30.0 + n).clamp(0.0, 255.0) as u8;
        let g = ((fy * std::f32::consts::PI).cos() * 180.0 + 50.0 + n).clamp(0.0, 255.0) as u8;
        let b = ((fx + fy) * 100.0 + 40.0 + n).clamp(0.0, 255.0) as u8;
        *px = Rgb([r, g, b]);
    }
    photo.save(&photo_path).unwrap();
    let photo_res = FastImageClassifier::classify_path(&photo_path);
    assert_eq!(photo_res.image_type, "photo");

    // Batch DB + normalização + exportação de fotos reais únicas
    insert_images_batch(
        &db,
        &[
            NewImageRecord {
                file_path: icon_path.to_string_lossy().to_string(),
                file_name: "icon.png".into(),
                file_size: Some(100),
            },
            NewImageRecord {
                file_path: ss_path.to_string_lossy().to_string(),
                file_name: "capture.png".into(),
                file_size: Some(200),
            },
            NewImageRecord {
                file_path: photo_path.to_string_lossy().to_string(),
                file_name: "photo.jpg".into(),
                file_size: Some(300),
            },
        ],
    )
    .unwrap();

    let batch = classify_images_batch(&db, "fast_local", "local-fast-v1", "", None, false, None).unwrap();
    assert_eq!(batch.classified_count, 3);
    assert_eq!(batch.photos_found, 1);
    assert_eq!(batch.screenshots_found, 1);
    assert_eq!(batch.icons_found, 1);
    assert_eq!(get_images_for_classification(&db, false, None).unwrap().len(), 0);
    assert_eq!(get_image_type_statistics(&db).unwrap().photo, 1);

    // Normalização tolerante
    update_image_type(&db, 1, "Fotografia Real").unwrap();
    assert_eq!(get_all_images(&db, None, None, None, Some("photo")).unwrap().len(), 2);
    update_image_type(&db, 1, "Ícone").unwrap();
    update_image_hash(&db, 1, "h1").unwrap();
    update_image_hash(&db, 3, "h3").unwrap();
    update_image_duplicate_status(&db, 1, 0).unwrap();
    assert_eq!(get_real_photos(&db, true).unwrap().len(), 1);

    let out = dir.path().join("real_photos");
    let exp = export_real_photos(&db, Some(&out), true, false, None).unwrap();
    assert_eq!(exp.status, "completed");
    assert_eq!(exp.exported_count, 1);
    assert!(out.join("photo.jpg").is_file());
}

#[test]
fn test_parse_classification_and_describe_helpers() {
    let md = "```json\n{\"image_type\": \"screenshot\", \"confidence\": 0.92, \"reason\": \"Janela de app\"}\n```";
    let parsed = parse_classification_response(md);
    assert_eq!(parsed.image_type, "screenshot");
    assert!((parsed.confidence - 0.92).abs() < 1e-6);

    let txt = "Esta é claramente uma foto de paisagem na praia.";
    assert_eq!(parse_classification_response(txt).image_type, "photo");

    let desc = "Uma cena alegre.\nPESSOAS_PRESENTES: [\"Pessoa 1\", \"Pessoa 2\"]\nNOVAS_PESSOAS: [{\"id\": \"Pessoa 2\", \"descricao\": \"Óculos redondos\"}]";
    assert_eq!(extract_people_from_response(desc), r#"["Pessoa 1","Pessoa 2"]"#);
    let np = extract_new_people_from_response(desc, &["Pessoa 1".into()]);
    assert_eq!(np.len(), 1);
    assert_eq!(np[0].id, "Pessoa 2");

    let prompt = build_prompt_with_catalog("Descreva.", &[]);
    assert!(prompt.contains("NOVO CATÁLOGO"));

    assert_eq!(parse_bounding_box("[100, 200, 500, 800]", 1000, 500), Some((200, 50, 800, 250)));
    assert_eq!(parse_bounding_box(r#"{"box_2d":[0,0,500,500]}"#, 400, 200), Some((0, 0, 200, 100)));
}

#[test]
fn test_ollama_mock_endpoints_and_process_images_no_face_detect() {
    let dir = TempDir::new().unwrap();
    let img_path = dir.path().join("scene.jpg");
    RgbImage::new(100, 100).save(&img_path).unwrap();

    // GET /api/tags
    let (tags_url, h1) = spawn_mock_ollama_server(r#"{"models":[{"name":"llava:latest"}]}"#.into());
    let models = get_available_ollama_models(&tags_url, 5);
    h1.join().unwrap();
    assert_eq!(models, vec!["llava:latest"]);

    // POST /api/generate (classify)
    let (cls_url, h2) = spawn_mock_ollama_server(
        r#"{"response":"{\"image_type\":\"photo\",\"confidence\":0.88,\"reason\":\"Real\"}"}"#.into(),
    );
    let cls = classify_image_with_ai(&img_path, "ollama", "llava", &cls_url, 5);
    h2.join().unwrap();
    assert_eq!(cls.image_type, "photo");

    // POST /api/generate (describe full pipeline without face detection)
    let db = db_file(&dir, "ollama.db");
    insert_images_batch(
        &db,
        &[NewImageRecord {
            file_path: img_path.to_string_lossy().to_string(),
            file_name: "scene.jpg".into(),
            file_size: Some(100),
        }],
    )
    .unwrap();
    let (gen_url, h3) = spawn_mock_ollama_server(
        r#"{"response":"Foto de teste.\nPESSOAS_PRESENTES: [\"Pessoa 1\"]\nNOVAS_PESSOAS: [{\"id\":\"Pessoa 1\",\"descricao\":\"Cabelo preto\"}]"}"#.into(),
    );
    let opts = ProcessOptions {
        model: "llava".into(),
        prompt: "Descreva".into(),
        ollama_url: gen_url.clone(),
        limit: None,
        timeout_secs: 5,
        use_face_detection: false,
        describe_ai: true,
    };
    let summary = process_images(&db, &opts, None).unwrap();
    h3.join().unwrap();
    assert_eq!(summary.processed, 1);
    assert_eq!(summary.errors, 0);
    assert_eq!(get_known_people(&db).unwrap().len(), 1);

    // Direct query_ollama_vision error check for missing image
    assert!(query_ollama_vision(None, None, "llava", "p", &gen_url, 2, None).is_err());
}

#[test]
fn test_photo_viewer_rotate_and_manual_crop() {
    let dir = TempDir::new().unwrap();
    let img_path = dir.path().join("rect.png");
    let crop_path = dir.path().join("crops/manual.jpg");
    DynamicImage::ImageRgb8(RgbImage::from_pixel(200, 100, Rgb([10, 120, 200])))
        .save(&img_path)
        .unwrap();

    assert!(rotate_image_file(&img_path, 90));
    let (w, h) = image::image_dimensions(&img_path).unwrap();
    assert_eq!((w, h), (100, 200));

    assert!(rotate_image_file(&img_path, -90));
    let (w2, h2) = image::image_dimensions(&img_path).unwrap();
    assert_eq!((w2, h2), (200, 100));

    let manual = create_manual_face_crop(&img_path, (50, 20, 150, 80), Some(&crop_path)).unwrap();
    assert_eq!(manual.image.width(), 100);
    assert_eq!(manual.image.height(), 60);
    assert_eq!(manual.box_2d_norm, [200, 250, 800, 750]);
    assert!(Path::new(&crop_path).is_file());
}

#[test]
fn test_missing_file_recorded_as_error_not_skipped() {
    let dir = TempDir::new().unwrap();
    let db = db_file(&dir, "err.db");
    insert_images_batch(
        &db,
        &[NewImageRecord {
            file_path: dir.path().join("nao_existe.jpg").to_string_lossy().to_string(),
            file_name: "nao_existe.jpg".into(),
            file_size: Some(10),
        }],
    )
    .unwrap();
    let opts = ProcessOptions {
        use_face_detection: true,
        describe_ai: false,
        ..Default::default()
    };
    let summary = process_images(&db, &opts, None).unwrap();
    assert_eq!(summary.errors, 1);
    assert_eq!(get_statistics(&db).unwrap().processed, 0);
}
