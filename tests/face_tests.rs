use image::{DynamicImage, Rgb, RgbImage};
use imagesorter::db::{
    get_known_people, get_statistics, insert_images_batch, register_known_person,
    update_image_description, NewImageRecord,
};
use imagesorter::describe_images::{process_images, ProcessOptions};
use imagesorter::face_cropper::{
    detect_faces_in_image, extract_face_crops_from_bytes, extract_face_crops_in_memory,
    resolve_model_path, verify_file_sha256, YUNET_FILENAME, YUNET_SHA256,
};
use imagesorter::face_identity_review::{find_similar_people, get_people_cooccurrence_and_counts};
use imagesorter::face_recognition::{FaceIdentityMatcher, SFACE_FILENAME, SFACE_SHA256};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn astronaut_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("test_data")
        .join("astronaut.png")
}

#[test]
fn test_bundled_onnx_models_integrity() {
    let yunet = resolve_model_path(YUNET_FILENAME);
    let sface = resolve_model_path(SFACE_FILENAME);
    verify_file_sha256(&yunet, YUNET_SHA256, "YuNet").unwrap();
    verify_file_sha256(&sface, SFACE_SHA256, "SFace").unwrap();
}

#[test]
fn test_matcher_parameter_validation() {
    let m = FaceIdentityMatcher::new(0.6, 0.15).unwrap();
    assert_eq!(m.threshold, 0.6);
    assert_eq!(m.margin, 0.15);
    assert!(FaceIdentityMatcher::new(1.5, 0.1).is_err());
    assert!(FaceIdentityMatcher::new(f64::NAN, 0.1).is_err());
    assert!(FaceIdentityMatcher::new(0.5, -0.1).is_err());
    assert!(FaceIdentityMatcher::new(0.5, f64::INFINITY).is_err());
}

#[test]
fn test_real_yunet_blank_and_invalid_inputs() {
    let blank = DynamicImage::ImageRgb8(RgbImage::new(200, 100));
    assert_eq!(detect_faces_in_image(&blank, (20, 20)).unwrap(), vec![]);
    let tiny = DynamicImage::ImageRgb8(RgbImage::new(1, 1));
    assert_eq!(detect_faces_in_image(&tiny, (20, 20)).unwrap(), vec![]);
    assert!(extract_face_crops_from_bytes(b"invalid image", None, 0.25, 400).is_err());
}

#[test]
fn test_real_yunet_detects_astronaut_and_crops() {
    let path = astronaut_path();
    assert!(path.is_file(), "astronaut.png ausente");
    let crops = extract_face_crops_in_memory(&path, None, 0.25, 400).unwrap();
    let matches: Vec<_> = crops
        .iter()
        .filter(|c| {
            (170..=200).contains(&c.original_face_bbox.0)
                && (50..=90).contains(&c.original_face_bbox.1)
        })
        .collect();
    assert_eq!(matches.len(), 1, "crops encontrados: {:?}", crops.iter().map(|c| c.original_face_bbox).collect::<Vec<_>>());
    assert!(!matches[0].base64.is_empty());
    assert!(matches[0].image.width().max(matches[0].image.height()) <= 400);
}

#[test]
fn test_real_yunet_finds_two_smaller_faces_in_large_image() {
    let src = image::open(astronaut_path()).unwrap();
    let small = src.resize_exact(256, 256, image::imageops::FilterType::Triangle).to_rgb8();
    let mut group = RgbImage::new(1600, 900);
    image::imageops::overlay(&mut group, &small, 100, 100);
    image::imageops::overlay(&mut group, &small, 1100, 500);

    let boxes = detect_faces_in_image(&DynamicImage::ImageRgb8(group), (20, 20)).unwrap();
    assert_eq!(boxes.len(), 2, "caixas detectadas: {boxes:?}");
    for (b, (ox, oy)) in boxes.iter().zip([(100u32, 100u32), (1100, 500)]) {
        assert!((ox + 80..=ox + 110).contains(&b.0), "box {b:?} fora do esperado x");
        assert!((oy + 20..=oy + 50).contains(&b.1), "box {b:?} fora do esperado y");
        assert!(b.2 - b.0 > 30);
        assert!(b.3 - b.1 > 30);
    }
}

#[test]
fn test_real_sface_match_exclusion_ambiguity_and_cache_invalidation() {
    let dir = TempDir::new().unwrap();
    let matcher = FaceIdentityMatcher::new(0.5, 0.1).unwrap();
    let crops = extract_face_crops_in_memory(&astronaut_path(), None, 0.25, 400).unwrap();
    assert!(!crops.is_empty());
    let crop = &crops[0].image;

    let ref_path = dir.path().join("astronaut_face.jpg");
    crop.save(&ref_path).unwrap();

    let ref_person = imagesorter::db::KnownPerson {
        id: 1,
        person_label: "Astronauta".into(),
        description: "Retrato de astronauta".into(),
        first_seen_image_id: None,
        face_crop_path: Some(ref_path.to_string_lossy().to_string()),
        face_bbox: None,
        embedding: None,
        created_at: None,
        first_seen_file_path: None,
        first_seen_file_name: None,
    };

    // 1. Match exato
    let res = matcher.match_crop(crop, std::slice::from_ref(&ref_person), &[]).unwrap();
    assert_eq!(res.status, "matched");
    assert_eq!(res.person_label.as_deref(), Some("Astronauta"));
    assert!(res.score.unwrap() > 0.85);

    // 2. Excluído
    let res_excl = matcher
        .match_crop(crop, std::slice::from_ref(&ref_person), &["Astronauta".into()])
        .unwrap();
    assert_eq!(res_excl.status, "ambiguous");
    assert!(res_excl.person_label.is_none());

    // 3. Sem pessoas
    let res_empty = matcher.match_crop(crop, &[], &[]).unwrap();
    assert_eq!(res_empty.status, "new");

    // 4. Baixa qualidade
    let blank = DynamicImage::ImageRgb8(RgbImage::from_pixel(60, 60, Rgb([0, 0, 0])));
    let res_blank = matcher.match_crop(&blank, std::slice::from_ref(&ref_person), &[]).unwrap();
    assert_eq!(res_blank.status, "low_quality");
    assert!(res_blank.score.is_none());

    // 5. Ambiguidade dentro da margem
    let ref2_path = dir.path().join("ref2.jpg");
    crop.save(&ref2_path).unwrap();
    let mut ref2 = ref_person.clone();
    ref2.id = 2;
    ref2.person_label = "Pessoa B".into();
    ref2.face_crop_path = Some(ref2_path.to_string_lossy().to_string());
    let res_amb = matcher.match_crop(crop, &[ref_person.clone(), ref2], &[]).unwrap();
    assert_eq!(res_amb.status, "ambiguous");

    // 6. Invalidação de cache quando arquivo muda
    let dyn_path = dir.path().join("dyn.jpg");
    crop.save(&dyn_path).unwrap();
    let mut dyn_p = ref_person.clone();
    dyn_p.face_crop_path = Some(dyn_path.to_string_lossy().to_string());
    assert_eq!(
        matcher.match_crop(crop, std::slice::from_ref(&dyn_p), &[]).unwrap().status,
        "matched"
    );
    // Sobrescreve com imagem branca de tamanho diferente
    DynamicImage::ImageRgb8(RgbImage::from_pixel(80, 80, Rgb([255, 255, 255])))
        .save(&dyn_path)
        .unwrap();
    assert_eq!(
        matcher.match_crop(crop, &[dyn_p], &[]).unwrap().status,
        "new"
    );
}

#[test]
fn test_biometric_review_and_no_ai_pipeline_end_to_end() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("pipe.db").to_string_lossy().to_string();
    let astro = astronaut_path();
    let blank_path = dir.path().join("blank.png");
    RgbImage::new(120, 120).save(&blank_path).unwrap();

    insert_images_batch(
        &db,
        &[
            NewImageRecord {
                file_path: astro.to_string_lossy().to_string(),
                file_name: "astronaut.png".into(),
                file_size: Some(100),
            },
            NewImageRecord {
                file_path: blank_path.to_string_lossy().to_string(),
                file_name: "blank.png".into(),
                file_size: Some(100),
            },
        ],
    )
    .unwrap();

    let opts = ProcessOptions {
        use_face_detection: true,
        describe_ai: false,
        ..Default::default()
    };
    let summary = process_images(&db, &opts, None).unwrap();
    assert_eq!(summary.processed, 2);
    assert_eq!(summary.errors, 0);
    assert_eq!(get_statistics(&db).unwrap().known_people, 1);

    let known = get_known_people(&db).unwrap();
    let crop1 = known[0].face_crop_path.clone().unwrap();
    assert!(Path::new(&crop1).is_file());

    // Registra uma segunda pessoa com o mesmo recorte e co-ocorrência na foto 1
    register_known_person(&db, "Clone", "dup", Some(1), Some(&crop1), None).unwrap();
    update_image_description(&db, 1, "ok", "biometric_sface", Some(r#"["Pessoa 1","Clone"]"#), "processed").unwrap();

    let (co, counts) = get_people_cooccurrence_and_counts(&db);
    assert_eq!(counts.get("Pessoa 1"), Some(&1));
    assert_eq!(counts.get("Clone"), Some(&1));
    assert!(!co.is_empty());

    let pairs = find_similar_people(&db, 0.35, false).unwrap();
    assert_eq!(pairs.len(), 1);
    assert!(pairs[0].score > 0.95, "score obtido: {}", pairs[0].score);
    assert_eq!(pairs[0].confidence, "Alta");
    assert!(pairs[0].co_occurs);

    let filtered = find_similar_people(&db, 0.35, true).unwrap();
    assert!(filtered.is_empty());
}
