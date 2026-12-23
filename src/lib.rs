//! ImageSorter — Indexador, classificador, deduplicador, organizador,
//! reconhecedor facial (YuNet/SFace ONNX) e Web UI local em Rust.

pub mod db;
pub mod describe_images;
pub mod duplicate_finder;
pub mod face_cropper;
pub mod face_identity_review;
pub mod face_recognition;
pub mod image_classifier;
pub mod image_utils;
pub mod interactive_menu;
pub mod interactive_namer;
pub mod logging;
pub mod organizer;
pub mod photo_viewer;
pub mod prompt;
pub mod scan_images;
pub mod verify;
pub mod web_ui;
