use image::{Rgb, RgbImage};
use imagesorter::db::{
    get_all_images, get_face_detections_for_image, get_known_people,
    get_persisted_reference_embeddings, get_statistics, insert_images_batch,
    register_known_person_with_embedding, search_images_fts, update_image_description,
    update_image_type, NewImageRecord,
};
use imagesorter::describe_images::{process_images, ProcessOptions};
use imagesorter::duplicate_finder::{
    calculate_and_store_hashes, dhash_hamming_distance, find_near_duplicates,
};
use imagesorter::face_identity_review::cluster_similar_people;
use imagesorter::image_utils::{
    apply_exif_orientation, blob_to_embedding, embedding_to_blob, extract_embedded_jpeg_preview,
    is_raw_or_heif_ext,
};
use imagesorter::organizer::{
    organize_images, undo_organize, OrganizeOptions, OrganizeRule, TransferMode,
};
use imagesorter::verify::verify_and_prune;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn astronaut_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("test_data")
        .join("astronaut.png")
}

#[test]
fn test_embedding_blob_roundtrip_and_exif_orientation() {
    let mut orig = [0.0f64; 128];
    for (i, v) in orig.iter_mut().enumerate() {
        *v = (i as f64 + 1.0) / 100.0;
    }
    let norm: f64 = orig.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut orig {
        *v /= norm;
    }
    let blob = embedding_to_blob(&orig);
    assert_eq!(blob.len(), 512);
    let back = blob_to_embedding(&blob).unwrap();
    for i in 0..128 {
        assert!((orig[i] - back[i]).abs() < 1e-6);
    }

    // Orientação 6 (90° CW) gira 200x100 para 100x200
    let img = image::DynamicImage::ImageRgb8(RgbImage::new(200, 100));
    let rot = apply_exif_orientation(img, 6);
    assert_eq!((rot.width(), rot.height()), (100, 200));
}

#[test]
fn test_raw_embedded_jpeg_preview_and_skipped_status() {
    let dir = TempDir::new().unwrap();
    assert!(is_raw_or_heif_ext(Path::new("photo.HEIC")));
    assert!(is_raw_or_heif_ext(Path::new("img.cr2")));
    assert!(!is_raw_or_heif_ext(Path::new("img.jpg")));

    // Monta um arquivo falso .cr2 contendo um JPEG grande embutido (> 8 KB)
    let mut jpeg_buf = Cursor::new(Vec::new());
    let mut grad = RgbImage::new(256, 256);
    for (x, y, p) in grad.enumerate_pixels_mut() {
        *p = Rgb([((x * 3 + y) % 256) as u8, (x ^ y) as u8, ((x * 5 + y * 7) % 256) as u8]);
    }
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_buf, 95);
    enc.encode_image(&image::DynamicImage::ImageRgb8(grad))
        .unwrap();
    let jpeg_bytes = jpeg_buf.into_inner();
    assert!(jpeg_bytes.len() > 8 * 1024);

    let fake_raw = dir.path().join("sample.cr2");
    let mut raw_data = vec![0u8; 64];
    raw_data.extend_from_slice(&jpeg_bytes);
    raw_data.extend_from_slice(&[0u8; 32]);
    fs::write(&fake_raw, raw_data).unwrap();

    let preview = extract_embedded_jpeg_preview(&fake_raw).expect("preview JPEG extraído");
    assert_eq!((preview.width(), preview.height()), (256, 256));

    // Arquivo .heic sem preview deve ser marcado como 'skipped' (não 'error')
    let empty_heic = dir.path().join("unsupported.heic");
    fs::write(&empty_heic, b"not a real heic").unwrap();
    let db = dir.path().join("skip.db").to_string_lossy().to_string();
    insert_images_batch(
        &db,
        &[NewImageRecord {
            file_path: empty_heic.to_string_lossy().to_string(),
            file_name: "unsupported.heic".into(),
            file_size: Some(15),
        }],
    )
    .unwrap();
    let opts = ProcessOptions {
        use_face_detection: true,
        describe_ai: false,
        ..Default::default()
    };
    let summary = process_images(&db, &opts, None).unwrap();
    assert_eq!(summary.errors, 0);
    let stats = get_statistics(&db).unwrap();
    assert_eq!(stats.skipped, 1);
}

#[test]
fn test_near_duplicate_dhash_hamming_and_recommended_keeper() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("near.db").to_string_lossy().to_string();

    let mut base = RgbImage::new(300, 200);
    for (x, y, p) in base.enumerate_pixels_mut() {
        *p = Rgb([(x * 255 / 300) as u8, (y * 255 / 200) as u8, 80]);
    }
    let big_path = dir.path().join("big.png");
    let small_path = dir.path().join("small.jpg");
    base.save(&big_path).unwrap();
    image::DynamicImage::ImageRgb8(base)
        .resize_exact(150, 100, image::imageops::FilterType::Lanczos3)
        .save(&small_path)
        .unwrap();

    insert_images_batch(
        &db,
        &[
            NewImageRecord {
                file_path: small_path.to_string_lossy().to_string(),
                file_name: "small.jpg".into(),
                file_size: Some(fs::metadata(&small_path).unwrap().len() as i64),
            },
            NewImageRecord {
                file_path: big_path.to_string_lossy().to_string(),
                file_name: "big.png".into(),
                file_size: Some(fs::metadata(&big_path).unwrap().len() as i64),
            },
        ],
    )
    .unwrap();

    let res = calculate_and_store_hashes(&db, "sha256", true, None).unwrap();
    assert_eq!(res.processed, 2);
    assert_eq!(res.duplicate_groups, 0); // SHA-256 diferente

    let near = find_near_duplicates(&db, 5).unwrap();
    assert_eq!(near.len(), 1);
    assert_eq!(near[0].count, 2);
    // Deve recomendar 'big.png' (ID 2, 300x200) sobre 'small.jpg' (ID 1, 150x100)
    assert_eq!(near[0].recommended_keeper_id, Some(2));
    assert_eq!(dhash_hamming_distance("0000000000000000", "000000000000000f"), Some(4));
}

#[test]
fn test_fts5_search_and_organize_undo_and_verify_reconcile() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("org.db").to_string_lossy().to_string();
    let src_dir = dir.path().join("src");
    let out_dir = dir.path().join("organized");
    let moved_dir = dir.path().join("moved");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&moved_dir).unwrap();

    let img1 = src_dir.join("praia.png");
    let img2 = src_dir.join("print.png");
    RgbImage::from_pixel(64, 64, Rgb([10, 20, 30])).save(&img1).unwrap();
    RgbImage::from_pixel(64, 64, Rgb([200, 100, 50])).save(&img2).unwrap();

    insert_images_batch(
        &db,
        &[
            NewImageRecord {
                file_path: img1.to_string_lossy().to_string(),
                file_name: "praia.png".into(),
                file_size: Some(100),
            },
            NewImageRecord {
                file_path: img2.to_string_lossy().to_string(),
                file_name: "print.png".into(),
                file_size: Some(100),
            },
        ],
    )
    .unwrap();
    update_image_description(&db, 1, "Viagem incrível em Florianópolis", "llava", Some(r#"["Ana"]"#), "processed").unwrap();
    update_image_type(&db, 1, "photo").unwrap();
    update_image_type(&db, 2, "screenshot").unwrap();
    calculate_and_store_hashes(&db, "sha256", true, None).unwrap();

    // FTS5 search
    let hits = search_images_fts(&db, "Florianópolis", 10).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 1);

    // Organize dry-run by type
    let dry = organize_images(
        &db,
        &OrganizeOptions {
            destination: out_dir.clone(),
            rule: OrganizeRule::Type,
            mode: TransferMode::Copy,
            only_unique: true,
            dry_run: true,
            manifest_path: None,
        },
        None,
    )
    .unwrap();
    assert!(dry.dry_run);
    assert_eq!(dry.applied, 2);
    assert!(!out_dir.exists());

    // Organize copy + undo
    let run = organize_images(
        &db,
        &OrganizeOptions {
            destination: out_dir.clone(),
            rule: OrganizeRule::Type,
            mode: TransferMode::Copy,
            only_unique: true,
            dry_run: false,
            manifest_path: None,
        },
        None,
    )
    .unwrap();
    assert_eq!(run.applied, 2);
    assert!(out_dir.join("fotos").join("praia.png").is_file());
    assert!(out_dir.join("prints").join("print.png").is_file());
    let manifest = PathBuf::from(run.manifest_path.unwrap());
    let undone = undo_organize(&manifest, Some(&db)).unwrap();
    assert_eq!(undone.reverted, 2);
    assert!(!out_dir.join("fotos").join("praia.png").exists());

    // Move img1 on disk and reconcile via SHA-256; delete img2 and prune
    let new_img1 = moved_dir.join("praia_movida.png");
    fs::rename(&img1, &new_img1).unwrap();
    fs::remove_file(&img2).unwrap();
    let ver = verify_and_prune(&db, Some(&moved_dir), true).unwrap();
    assert_eq!(ver.reconciled, 1);
    assert_eq!(ver.pruned, 1);
    let remaining = get_all_images(&db, None, None, None, None).unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].file_name, "praia_movida.png");
}

#[test]
fn test_persisted_embeddings_face_detections_and_safe_clustering() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("emb.db").to_string_lossy().to_string();
    let astro = astronaut_path();
    insert_images_batch(
        &db,
        &[NewImageRecord {
            file_path: astro.to_string_lossy().to_string(),
            file_name: "astronaut.png".into(),
            file_size: Some(100),
        }],
    )
    .unwrap();

    let opts = ProcessOptions {
        use_face_detection: true,
        describe_ai: false,
        ..Default::default()
    };
    process_images(&db, &opts, None).unwrap();

    // Verifica embedding persistido e linha em face_detections
    let stats = get_statistics(&db).unwrap();
    assert_eq!(stats.persisted_embeddings, 1);
    assert_eq!(stats.face_detections, 1);
    let dets = get_face_detections_for_image(&db, 1).unwrap();
    assert_eq!(dets.len(), 1);
    assert_eq!(dets[0].embedding.as_ref().unwrap().len(), 512);

    let refs = get_persisted_reference_embeddings(&db).unwrap();
    let emb_blob = refs["Pessoa 1"][0].clone();

    // Adiciona duas pessoas sintéticas com o mesmo embedding (sem co-ocorrência)
    register_known_person_with_embedding(&db, "DupSemCooc", "clone", None, None, None, Some(&emb_blob)).unwrap();
    // Adiciona outra pessoa com o mesmo embedding mas co-ocorrendo com Pessoa 1 na foto 1
    register_known_person_with_embedding(&db, "Cooc", "co-ocorrente", Some(1), None, None, Some(&emb_blob)).unwrap();
    update_image_description(&db, 1, "ok", "biometric_sface", Some(r#"["Pessoa 1","Cooc"]"#), "processed").unwrap();

    // Clustering seguro deve agrupar Pessoa 1 + DupSemCooc, mas NÃO Cooc
    let sim = cluster_similar_people(&db, 0.9, false).unwrap();
    assert_eq!(sim.len(), 1);
    assert!(sim[0].members.contains(&"Pessoa 1".to_string()));
    assert!(sim[0].members.contains(&"DupSemCooc".to_string()));
    assert!(!sim[0].members.contains(&"Cooc".to_string()));

    let applied = cluster_similar_people(&db, 0.9, true).unwrap();
    assert_eq!(applied.len(), 1);
    let remaining_labels: Vec<String> = get_known_people(&db)
        .unwrap()
        .into_iter()
        .map(|p| p.person_label)
        .collect();
    assert!(!remaining_labels.contains(&"DupSemCooc".to_string()));
    assert!(remaining_labels.contains(&"Pessoa 1".to_string()));
    assert!(remaining_labels.contains(&"Cooc".to_string()));
}
