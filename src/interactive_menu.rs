//! Menus interativos via terminal (CLI) e explorador de imagens e pessoas.

use crate::db::{
    get_people_summary, get_person_images, get_statistics, search_images, search_images_fts,
};
use crate::describe_images::interactive_describe_prompt;
use crate::duplicate_finder::{export_unique_images, run_interactive_duplicates_cli};
use crate::face_cropper::DEFAULT_CROPS_DIR;
use crate::face_identity_review::{
    cluster_similar_people, run_cli_similar_people_review, DEFAULT_MIN_SIMILARITY,
};
use crate::image_classifier::{export_real_photos, run_interactive_classification_cli};
use crate::interactive_namer::run_cli_namer;
use crate::photo_viewer::run_cli_photo_viewer;
use crate::prompt::{open_in_system, prompt_line};
use crate::scan_images::interactive_scan_prompt;
use crate::web_ui::serve_web_ui;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use anyhow::Result;
use log::info;
use std::path::{Path, PathBuf};

/// Exibe o status detalhado do banco de dados nos logs.
pub fn show_status(db_path: &str) -> Result<()> {
    let stats = get_statistics(db_path)?;
    info!("{}", "=".repeat(50));
    info!("STATUS DO BANCO DE DADOS DE IMAGENS");
    info!("{}", "=".repeat(50));
    info!("Arquivo SQLite: {db_path}");
    info!(" - Total de imagens cadastradas: {}", stats.total);
    info!(" - Imagens processadas:          {}", stats.processed);
    info!(" - Imagens pendentes:            {}", stats.pending);
    info!(" - Imagens puladas (skipped):    {}", stats.skipped);
    info!(" - Imagens com erro:             {}", stats.errors);
    info!(" - Pessoas únicas no catálogo:   {}", stats.known_people);
    info!(" - Embeddings persistidos:       {}", stats.persisted_embeddings);
    info!(" - Detecções faciais salvas:     {}", stats.face_detections);
    info!(
        " - Hashes calculados:            {} SHA-256 | {} dHash",
        stats.hashed_images, stats.dhashed_images
    );
    info!(" - Grupos de duplicatas:         {}", stats.duplicate_groups);
    info!(
        " - Fotos repetidas detectadas:   {}",
        stats.duplicate_images_total
    );
    info!("--- Tipos de Imagem ---");
    info!(" - Fotos Reais:                  {}", stats.photos_count);
    info!(" - Prints de Tela:               {}", stats.screenshots_count);
    info!(" - Ícones / Assets:              {}", stats.icons_count);
    info!(" - Outros / Documentos:          {}", stats.other_types_count);
    info!(
        " - Não Classificadas:            {}",
        stats.unclassified_count
    );
    info!("{}", "=".repeat(50));
    Ok(())
}

/// Submenu interativo para explorar e buscar imagens e pessoas catalogadas.
pub fn run_interactive_explorer(db_path: &str) -> Result<()> {
    loop {
        println!("\n{}", "=".repeat(60));
        println!(" [*] EXPLORADOR DE IMAGENS E PESSOAS");
        println!("{}", "=".repeat(60));
        println!(" [1] Listar todas as pessoas catalogadas e quantidade de fotos");
        println!(" [2] Buscar e listar fotos de uma pessoa específica");
        println!(" [3] Buscar imagens por texto na descrição ou nome de arquivo");
        println!(" [4] Listar imagens por status (pendentes / processadas / erros)");
        println!(" [0] Voltar ao Menu Principal");
        println!("{}", "-".repeat(60));

        let Some(choice) = prompt_line("Escolha uma opção [0-4]: ") else {
            break;
        };

        match choice.as_str() {
            "0" => break,
            "1" => {
                let summary = get_people_summary(db_path)?;
                if summary.is_empty() {
                    println!("\n[i] Nenhuma pessoa catalogada no banco ainda.");
                } else {
                    println!("\n[+] Pessoas Catalogadas ({}):", summary.len());
                    println!("{}", "-".repeat(60));
                    for (i, s) in summary.iter().enumerate() {
                        let has_crop = s
                            .person
                            .face_crop_path
                            .as_deref()
                            .is_some_and(|p| Path::new(p).exists());
                        let crop_tag = if has_crop {
                            "Rosto recortado"
                        } else {
                            "Sem recorte"
                        };
                        println!(
                            " [{}] {} — {} foto(s) [{crop_tag}]",
                            i + 1,
                            s.person.person_label,
                            s.photo_count
                        );
                        println!("     Descrição: {}", s.person.description);
                    }
                    println!("{}", "-".repeat(60));
                }
            }
            "2" => {
                let summary = get_people_summary(db_path)?;
                if summary.is_empty() {
                    println!("\n[i] Nenhuma pessoa catalogada no banco de dados.");
                    continue;
                }
                println!("\nSelecione a pessoa para ver as fotos:");
                for (i, s) in summary.iter().enumerate() {
                    println!(
                        " [{}] {} ({} fotos)",
                        i + 1,
                        s.person.person_label,
                        s.photo_count
                    );
                }
                let Some(p_choice) = prompt_line(&format!(
                    "Digite o número ou nome da pessoa [1-{}]: ",
                    summary.len()
                )) else {
                    continue;
                };
                let target = if let Ok(idx) = p_choice.parse::<usize>() {
                    summary
                        .get(idx.wrapping_sub(1))
                        .map(|s| s.person.person_label.clone())
                } else if !p_choice.is_empty() {
                    Some(p_choice)
                } else {
                    None
                };
                let Some(target_label) = target else {
                    continue;
                };

                let photos = get_person_images(db_path, &target_label)?;
                println!(
                    "\n[+] {} foto(s) encontrada(s) para '{target_label}':",
                    photos.len()
                );
                for (i, ph) in photos.iter().enumerate() {
                    let exists = if Path::new(&ph.file_path).exists() {
                        "[OK]"
                    } else {
                        "[!] (Arquivo nao encontrado)"
                    };
                    println!(" [{}] ID: {} | {} {exists}", i + 1, ph.id, ph.file_name);
                    println!("     Caminho: {}", ph.file_path);
                    if let Some(ref desc) = ph.description {
                        let prev: String = desc.replace('\n', " ").chars().take(100).collect();
                        println!("     Descrição: {prev}...");
                    }
                }
                if !photos.is_empty() {
                    if let Some(open_c) = prompt_line(
                        "\nDigite o número da foto para abrir no visualizador padrão (ou ENTER): ",
                    ) {
                        if let Ok(idx) = open_c.parse::<usize>() {
                            if let Some(ph) = photos.get(idx.wrapping_sub(1)) {
                                open_in_system(Path::new(&ph.file_path));
                            }
                        }
                    }
                }
            }
            "3" => {
                let Some(term) =
                    prompt_line("Digite o termo de busca (descrição ou nome): ")
                else {
                    continue;
                };
                if term.is_empty() {
                    continue;
                }
                let results = search_images_fts(db_path, &term, 30)?;
                println!("\n[+] {} resultado(s) para '{term}':", results.len());
                for (i, r) in results.iter().enumerate() {
                    println!(
                        " [{}] ID: {} | {} (Status: {})",
                        i + 1,
                        r.id,
                        r.file_name,
                        r.status
                    );
                    println!("     Caminho: {}", r.file_path);
                    if let Some(ref desc) = r.description {
                        let prev: String = desc.chars().take(120).collect();
                        println!("     Descrição: {prev}...");
                    }
                }
                if !results.is_empty() {
                    if let Some(open_c) = prompt_line(
                        "\nDigite o número para abrir a imagem (ou ENTER para voltar): ",
                    ) {
                        if let Ok(idx) = open_c.parse::<usize>() {
                            if let Some(r) = results.get(idx.wrapping_sub(1)) {
                                open_in_system(Path::new(&r.file_path));
                            }
                        }
                    }
                }
            }
            "4" => {
                println!("\nFiltrar por status:");
                println!(" [1] Imagens pendentes (pending)");
                println!(" [2] Imagens processadas com sucesso (processed)");
                println!(" [3] Imagens com erro (error)");
                let Some(s_opt) = prompt_line("Escolha [1-3]: ") else {
                    continue;
                };
                let status = match s_opt.as_str() {
                    "1" => "pending",
                    "2" => "processed",
                    "3" => "error",
                    _ => continue,
                };
                let results = search_images(db_path, None, Some(status), None, 25)?;
                println!(
                    "\n[+] {} imagem(ns) com status '{status}':",
                    results.len()
                );
                for (i, r) in results.iter().enumerate() {
                    println!(" [{}] ID: {} | {}", i + 1, r.id, r.file_name);
                    println!("     Caminho: {}", r.file_path);
                    if let Some(ref err) = r.error_message {
                        println!("     Erro: {err}");
                    }
                }
            }
            _ => println!("Opção inválida."),
        }
    }
    Ok(())
}

/// Executa o pipeline interativo ponta a ponta (Varredura -> Avaliação -> Nomeação).
pub fn run_interactive_pipeline(db_path: &str) -> Result<()> {
    println!("\n{}", "=".repeat(60));
    println!(" [*] PIPELINE COMPLETO GUIADO");
    println!("{}", "=".repeat(60));
    println!("Etapa 1: Varredura de Imagens");
    if interactive_scan_prompt(db_path)?.is_some() {
        println!("\nEtapa 2: Avaliação Visual");
        interactive_describe_prompt(db_path)?;
        println!("\nEtapa 3: Identificação de Pessoas");
        let open_namer = prompt_line("Deseja iniciar agora a nomeação de pessoas (CLI)? [S/n]: ")
            .unwrap_or_else(|| "n".to_string())
            .to_lowercase();
        if !matches!(open_namer.as_str(), "n" | "nao" | "não") {
            run_cli_namer(db_path, DEFAULT_CROPS_DIR)?;
        }
    }
    Ok(())
}

/// Menu principal interativo via terminal para todas as operações do ImageSorter.
pub fn run_interactive_cli(db_path: &str) -> Result<()> {
    loop {
        let stats = get_statistics(db_path)?;
        let abs_db = std::path::absolute(Path::new(db_path))
            .unwrap_or_else(|_| PathBuf::from(db_path));
        println!("\n{}", "=".repeat(65));
        println!(" [*] IMAGESORTER (RUST) - PAINEL INTERATIVO DE GERENCIAMENTO");
        println!("{}", "=".repeat(65));
        println!(" Banco de dados: {}", abs_db.display());
        println!(
            " Imagens: {} total | {} pendentes | {} processadas | {} erros",
            stats.total, stats.pending, stats.processed, stats.errors
        );
        println!(" Pessoas Únicas Catalogadas: {}", stats.known_people);
        println!(
            " Duplicatas: {} grupo(s) ({} fotos repetidas)",
            stats.duplicate_groups, stats.duplicate_images_total
        );
        println!(
            " Tipos: {} Fotos Reais | {} Prints | {} Ícones | {} Não Classificadas",
            stats.photos_count,
            stats.screenshots_count,
            stats.icons_count,
            stats.unclassified_count
        );
        println!("{}", "=".repeat(65));
        println!(" [1] Escanear Disco ou Diretório (Scan de Imagens)");
        println!(" [2] Avaliar & Descrever Fotos (Biometria ONNX / Ollama)");
        println!(" [3] Nomear & Unificar Pessoas (Catálogo de Rostos)");
        println!(" [4] Visualizador Interativo de Fotos (CLI)");
        println!(" [5] Identificar & Gerenciar Imagens Duplicadas");
        println!(" [6] Exportar Imagens Únicas para Pasta");
        println!(" [7] Classificar Tipos de Imagem (Fotos vs Prints vs Ícones)");
        println!(" [8] Exportar Apenas Fotos Reais para Pasta");
        println!(" [9] Explorar e Buscar Imagens / Pessoas");
        println!(" [10] Executar Pipeline Completo (Scan -> Describe -> Namer)");
        println!(" [11] Ver Estatísticas Detalhadas do Banco");
        println!(" [12] Abrir Interface Web UI Local (127.0.0.1:7860)");
        println!(" [0] Sair");
        println!("{}", "-".repeat(65));

        let Some(choice) = prompt_line("Escolha uma opção [0-12]: ") else {
            println!("\nEncerrando ImageSorter. Até logo!");
            break;
        };

        match choice.as_str() {
            "0" => {
                println!("\nEncerrando ImageSorter. Até logo!");
                break;
            }
            "1" => {
                interactive_scan_prompt(db_path)?;
            }
            "2" => {
                interactive_describe_prompt(db_path)?;
            }
            "3" => {
                println!("\nEscolha o modo para gerenciamento de pessoas:");
                println!(" [1] Nomeação e Unificação Interativa (CLI)");
                println!(" [2] Revisão Facial Biométrica de Pessoas Semelhantes (Sugestões de Merge)");
                println!(" [3] Agrupamento Automático Seguro (Clustering)");
                let sub = prompt_line("Opção [1/2/3, Padrão: 1]: ").unwrap_or_default();
                if sub == "2" {
                    run_cli_similar_people_review(db_path, DEFAULT_MIN_SIMILARITY)?;
                } else if sub == "3" {
                    let clusters = cluster_similar_people(db_path, 0.55, true)?;
                    println!("[OK] {} cluster(s) unificado(s).", clusters.len());
                } else {
                    run_cli_namer(db_path, DEFAULT_CROPS_DIR)?;
                }
            }
            "4" => {
                run_cli_photo_viewer(db_path, None, None)?;
            }
            "5" => {
                run_interactive_duplicates_cli(db_path, None)?;
            }
            "6" => {
                println!("\nIniciando exportação de imagens únicas...");
                export_unique_images(db_path, None, true, None)?;
            }
            "7" => {
                run_interactive_classification_cli(db_path)?;
            }
            "8" => {
                let unique_in = prompt_line(
                    "\nExportar apenas fotos únicas (descartar duplicatas)? [S/n]: ",
                )
                .unwrap_or_default()
                .to_lowercase();
                let only_unique = !matches!(unique_in.as_str(), "n" | "nao" | "não" | "no");
                export_real_photos(db_path, None, only_unique, true, None)?;
            }
            "9" => {
                run_interactive_explorer(db_path)?;
            }
            "10" => {
                run_interactive_pipeline(db_path)?;
            }
            "11" => {
                show_status(db_path)?;
            }
            "12" => {
                let stop = Arc::new(AtomicBool::new(false));
                serve_web_ui(db_path, "127.0.0.1", 7860, true, stop)?;
            }
            _ => println!("Opção inválida. Por favor, escolha um número de 0 a 12."),
        }
    }
    Ok(())
}
