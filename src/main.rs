use anyhow::Result;
use clap::{Parser, Subcommand};
use imagesorter::db::{reset_errors_to_pending, search_images_fts, DEFAULT_DB_PATH};
use imagesorter::describe_images::{
    default_ollama_url, interactive_describe_prompt, process_images, ProcessOptions, DEFAULT_MODEL,
    DEFAULT_PROMPT,
};
use imagesorter::duplicate_finder::{
    calculate_and_store_hashes, export_unique_images, find_near_duplicates,
    run_interactive_duplicates_cli,
};
use imagesorter::face_cropper::DEFAULT_CROPS_DIR;
use imagesorter::face_identity_review::{
    cluster_similar_people, run_cli_similar_people_review, DEFAULT_MIN_SIMILARITY,
};
use imagesorter::image_classifier::{
    classify_images_batch, export_real_photos, run_interactive_classification_cli,
};
use imagesorter::interactive_menu::{
    run_interactive_cli, run_interactive_explorer, run_interactive_pipeline, show_status,
};
use imagesorter::interactive_namer::run_cli_namer;
use imagesorter::logging::init_logging;
use imagesorter::organizer::{
    organize_images, undo_organize, OrganizeOptions, OrganizeRule, TransferMode,
};
use imagesorter::photo_viewer::run_cli_photo_viewer;
use imagesorter::scan_images::{interactive_scan_prompt, scan_and_save_images};
use imagesorter::verify::verify_and_prune;
use imagesorter::web_ui::serve_web_ui;
use log::{info, warn};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Parser, Debug)]
#[command(
    name = "imagesorter",
    version,
    about = "ImageSorter: Indexador, classificador, deduplicador, organizador, avaliador com Ollama, reconhecedor facial (YuNet/SFace ONNX) e Web UI local."
)]
struct Cli {
    /// Inicia o menu interativo guiado (CLI)
    #[arg(short = 'i', long = "interactive", global = true)]
    interactive: bool,

    /// Abre a interface gráfica Web UI local em 127.0.0.1:7860
    #[arg(long = "gui", global = true)]
    gui: bool,

    /// Caminho do banco SQLite
    #[arg(long = "db", default_value = DEFAULT_DB_PATH, global = true)]
    db: String,

    /// Habilita logs detalhados em nível DEBUG
    #[arg(long = "debug", global = true)]
    debug: bool,

    /// Caminho opcional para salvar logs em arquivo texto
    #[arg(long = "log-file", global = true)]
    log_file: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Iniciar o menu interativo principal no terminal
    #[command(alias = "menu", alias = "dashboard")]
    Interactive,

    /// Iniciar a interface Web UI local (substitui as antigas telas Tkinter)
    #[command(alias = "web", alias = "ui", alias = "live", alias = "eval-gui")]
    Serve {
        /// Endereço de bind (padrão: 127.0.0.1)
        #[arg(long = "bind", default_value = "127.0.0.1")]
        bind: String,
        /// Porta HTTP local (padrão: 7860)
        #[arg(long = "port", default_value_t = 7860)]
        port: u16,
        /// Não abrir o navegador automaticamente
        #[arg(long = "no-open")]
        no_open: bool,
    },

    /// Explorar e buscar imagens e pessoas
    #[command(alias = "gallery")]
    Explore,

    /// Busca textual rápida usando SQLite FTS5
    #[command(alias = "search", alias = "find")]
    SearchText {
        /// Termos de busca (descrição, nome de arquivo, câmera, pessoas)
        query: String,
        /// Número máximo de resultados
        #[arg(long = "limit", default_value_t = 30)]
        limit: usize,
    },

    /// Escanear disco/diretório e cadastrar caminhos no SQLite
    Scan {
        /// Diretório ou disco para varredura
        path: Option<PathBuf>,
        /// Extensões de imagem permitidas
        #[arg(long = "ext", num_args = 0..)]
        ext: Option<Vec<String>>,
        /// Tamanho do lote de inserção
        #[arg(long = "batch-size", default_value_t = 1000)]
        batch_size: usize,
    },

    /// Avaliar imagens pendentes com biometria local (YuNet/SFace) e opcionalmente Ollama
    Describe {
        /// Modelo do Ollama
        #[arg(long = "model", default_value = DEFAULT_MODEL)]
        model: String,
        /// Prompt de avaliação visual
        #[arg(long = "prompt", default_value = DEFAULT_PROMPT)]
        prompt: String,
        /// URL da API do Ollama
        #[arg(long = "url")]
        url: Option<String>,
        /// Limite de imagens a processar
        #[arg(long = "limit")]
        limit: Option<usize>,
        /// Timeout por requisição (segundos)
        #[arg(long = "timeout", default_value_t = 120)]
        timeout: u64,
        /// Retentar imagens com erro anterior
        #[arg(long = "retry-errors")]
        retry_errors: bool,
        /// Desativa a detecção e recorte facial prévia em memória
        #[arg(long = "no-face-detect")]
        no_face_detect: bool,
        /// Desativa a chamada à IA (Ollama) e executa apenas biometria local
        #[arg(long = "no-ai", visible_alias = "skip-ai")]
        no_ai: bool,
    },

    /// Exibir estatísticas do banco de dados
    Status,

    /// Identificar imagens duplicadas (SHA-256 exatas ou dHash por distância de Hamming)
    #[command(alias = "dedup", alias = "dup")]
    Duplicates {
        /// Compatibilidade com o CLI antigo
        #[arg(long = "cli")]
        cli: bool,
        /// Método de hash ('sha256' exato ou 'dhash' perceptual)
        #[arg(long = "method", default_value = "sha256", value_parser = ["sha256", "dhash"])]
        method: String,
        /// Forçar recálculo paralelo de hashes para todas as imagens
        #[arg(long = "rehash")]
        rehash: bool,
        /// Lista duplicatas quase-idênticas por distância de Hamming (dHash)
        #[arg(long = "near")]
        near: bool,
        /// Distância máxima de Hamming para `--near` (0-16)
        #[arg(long = "max-distance", default_value_t = 5)]
        max_distance: u32,
    },

    /// Exportar apenas imagens únicas para uma pasta
    #[command(alias = "export", alias = "exportar")]
    ExportUnique {
        /// Caminho da pasta de destino
        dest: Option<PathBuf>,
        /// Não abrir a pasta após a conclusão
        #[arg(long = "no-explorer")]
        no_explorer: bool,
    },

    /// Classificar imagens em Fotos Reais, Prints de Tela e Ícones/Assets
    #[command(alias = "classify-images", alias = "classificar")]
    Classify {
        /// Motor de classificação: 'fast_local' (padrão, paralelo) ou 'ollama'
        #[arg(long = "engine", default_value = "fast_local", value_parser = ["fast_local", "fast", "local", "ollama"])]
        engine: String,
        /// Modelo ('local-fast-v1' para fast_local ou 'llava' para ollama)
        #[arg(long = "model")]
        model: Option<String>,
        /// URL da API do Ollama (quando engine='ollama')
        #[arg(long = "url")]
        url: Option<String>,
        /// Limite de imagens a classificar
        #[arg(long = "limit")]
        limit: Option<usize>,
        /// Forçar re-classificação de imagens já categorizadas
        #[arg(long = "force")]
        force: bool,
    },

    /// Exportar exclusivamente Fotos Reais para uma pasta
    #[command(alias = "export-real", alias = "export-real-photos", alias = "exportar-fotos")]
    ExportPhotos {
        /// Caminho da pasta de destino
        dest: Option<PathBuf>,
        /// Exportar todas as fotos reais (inclusive duplicatas)
        #[arg(long = "all-duplicates")]
        all_duplicates: bool,
        /// Não abrir a pasta após a conclusão
        #[arg(long = "no-explorer")]
        no_explorer: bool,
    },

    /// Organizar/exportar acervo por regra (date, person, type, flat) com dry-run e undo
    #[command(alias = "organizar")]
    Organize {
        /// Diretório de destino
        dest: PathBuf,
        /// Regra de pastas: 'date' (Ano/Mês EXIF), 'person', 'type' ou 'flat'
        #[arg(long = "by", default_value = "date", value_parser = ["date", "person", "type", "flat"])]
        by: String,
        /// Modo de transferência: 'copy', 'move', 'hardlink' ou 'symlink'
        #[arg(long = "mode", default_value = "copy", value_parser = ["copy", "move", "hardlink", "symlink"])]
        mode: String,
        /// Incluir duplicatas (por padrão, organiza apenas imagens únicas)
        #[arg(long = "all-duplicates")]
        all_duplicates: bool,
        /// Simula as operações sem modificar arquivos
        #[arg(long = "dry-run")]
        dry_run: bool,
        /// Caminho customizado para salvar o manifesto JSON de undo
        #[arg(long = "manifest")]
        manifest: Option<PathBuf>,
    },

    /// Desfazer uma organização anterior usando o manifesto JSON
    Undo {
        /// Caminho do manifesto gerado pelo comando `organize`
        manifest: PathBuf,
    },

    /// Verificar caminhos quebrados no banco, reconciliar movidos via SHA-256 e limpar ausentes
    #[command(alias = "prune")]
    Verify {
        /// Diretório opcional onde procurar arquivos movidos (comparação SHA-256)
        #[arg(long = "reconcile-dir")]
        reconcile_dir: Option<PathBuf>,
        /// Remove do banco os registros cujos arquivos não existem mais
        #[arg(long = "prune")]
        prune: bool,
    },

    /// Interface interativa para nomear e unificar pessoas
    #[command(alias = "rename", alias = "identify")]
    NamePeople {
        /// Compatibilidade com o CLI antigo
        #[arg(long = "cli")]
        cli: bool,
        /// Diretório para salvar recortes faciais
        #[arg(long = "crops-dir", default_value = DEFAULT_CROPS_DIR)]
        crops_dir: String,
    },

    /// Revisar e unificar pessoas com base em similaridade facial biométrica
    #[command(alias = "merge-people", alias = "similar-people")]
    ReviewPeople {
        /// Limiar de similaridade biométrica
        #[arg(long = "threshold", default_value_t = DEFAULT_MIN_SIMILARITY)]
        threshold: f64,
        /// Compatibilidade com o CLI antigo
        #[arg(long = "cli")]
        cli: bool,
    },

    /// Agrupar automaticamente pessoas muito semelhantes (respeitando co-ocorrência)
    ClusterPeople {
        /// Limiar mínimo de similaridade cosseno (padrão: 0.55)
        #[arg(long = "threshold", default_value_t = 0.55)]
        threshold: f64,
        /// Aplica as fusões no banco (sem esta flag faz apenas simulação)
        #[arg(long = "apply")]
        apply: bool,
    },

    /// Visualizador interativo de fotos e identificação/nomeação manual de pessoas (CLI)
    #[command(alias = "viewer", alias = "photo-viewer", alias = "foto", alias = "fotos")]
    View {
        /// ID da imagem para abrir diretamente
        #[arg(long = "id", visible_alias = "image-id")]
        image_id: Option<i64>,
        /// Filtrar por nome de pessoa específica
        #[arg(long = "person")]
        person: Option<String>,
        /// Compatibilidade com o CLI antigo
        #[arg(long = "cli")]
        cli: bool,
    },

    /// Executar fluxo completo guiado ou automatizado (scan -> describe)
    Pipeline {
        /// Diretório ou disco para varredura
        path: Option<PathBuf>,
        /// Modelo do Ollama
        #[arg(long = "model", default_value = DEFAULT_MODEL)]
        model: String,
        /// Prompt de avaliação visual
        #[arg(long = "prompt", default_value = DEFAULT_PROMPT)]
        prompt: String,
        /// URL da API do Ollama
        #[arg(long = "url")]
        url: Option<String>,
        /// Limite de imagens a avaliar
        #[arg(long = "limit")]
        limit: Option<usize>,
        /// Desativa a detecção e recorte facial prévia em memória
        #[arg(long = "no-face-detect")]
        no_face_detect: bool,
        /// Desativa a descrição com IA (Ollama) e executa apenas biometria local
        #[arg(long = "no-ai", visible_alias = "skip-ai")]
        no_ai: bool,
    },
}

fn setup_ctrlc() -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_handler = stop.clone();
    if let Err(e) = ctrlc::set_handler(move || {
        warn!("Sinal de interrupção (Ctrl+C) recebido; finalizando etapa atual com segurança...");
        stop_handler.store(true, Ordering::Relaxed);
    }) {
        warn!("Não foi possível instalar handler de Ctrl+C: {e}");
    }
    stop
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    init_logging(cli.debug, cli.log_file.as_deref());
    let stop_flag = setup_ctrlc();

    let db_path = &cli.db;
    if cli.gui {
        return serve_web_ui(db_path, "127.0.0.1", 7860, true, stop_flag);
    }

    let Some(command) = cli.command else {
        return run_interactive_cli(db_path);
    };

    match command {
        Commands::Interactive => run_interactive_cli(db_path),
        Commands::Serve {
            bind,
            port,
            no_open,
        } => serve_web_ui(db_path, &bind, port, !no_open, stop_flag),
        Commands::Explore => run_interactive_explorer(db_path),
        Commands::SearchText { query, limit } => {
            let results = search_images_fts(db_path, &query, limit)?;
            println!("{} resultado(s) para '{query}':", results.len());
            for r in results {
                println!(
                    " - [ID {}] {} ({}, {}) — {}",
                    r.id, r.file_name, r.image_type, r.status, r.file_path
                );
                if let Some(ref desc) = r.description {
                    let prev: String = desc.replace('\n', " ").chars().take(120).collect();
                    println!("   {prev}");
                }
            }
            Ok(())
        }
        Commands::Scan {
            path,
            ext,
            batch_size,
        } => {
            if cli.interactive || path.is_none() {
                interactive_scan_prompt(db_path)?;
            } else if let Some(root) = path {
                scan_and_save_images(&root, db_path, ext.as_deref(), batch_size, Some(&stop_flag))?;
            }
            Ok(())
        }
        Commands::Describe {
            model,
            prompt,
            url,
            limit,
            timeout,
            retry_errors,
            no_face_detect,
            no_ai,
        } => {
            if cli.interactive {
                interactive_describe_prompt(db_path)?;
            } else {
                if retry_errors {
                    reset_errors_to_pending(db_path)?;
                }
                let opts = ProcessOptions {
                    model,
                    prompt,
                    ollama_url: url.unwrap_or_else(default_ollama_url),
                    limit,
                    timeout_secs: timeout,
                    use_face_detection: !no_face_detect,
                    describe_ai: !no_ai,
                };
                process_images(db_path, &opts, Some(&stop_flag))?;
            }
            Ok(())
        }
        Commands::Status => show_status(db_path),
        Commands::Duplicates {
            cli: _,
            method,
            rehash,
            near,
            max_distance,
        } => {
            if rehash {
                calculate_and_store_hashes(db_path, &method, true, Some(&stop_flag))?;
            }
            if near {
                let groups = find_near_duplicates(db_path, max_distance)?;
                println!(
                    "{} grupo(s) de duplicatas quase-idênticas (Hamming <= {max_distance}):",
                    groups.len()
                );
                for g in groups {
                    println!(
                        " - {} ({} cópias, recomendada ID {:?})",
                        g.hash, g.count, g.recommended_keeper_id
                    );
                    for im in g.images {
                        println!(
                            "   * [ID {}] {} ({}x{}, {} B) — {}",
                            im.id,
                            im.file_name,
                            im.width.unwrap_or(0),
                            im.height.unwrap_or(0),
                            im.file_size.unwrap_or(0),
                            im.file_path
                        );
                    }
                }
                Ok(())
            } else {
                run_interactive_duplicates_cli(db_path, Some(max_distance))
            }
        }
        Commands::ExportUnique { dest, no_explorer } => {
            export_unique_images(db_path, dest.as_deref(), !no_explorer, Some(&stop_flag))?;
            Ok(())
        }
        Commands::Classify {
            engine,
            model,
            url,
            limit,
            force,
        } => {
            if cli.interactive {
                run_interactive_classification_cli(db_path)
            } else {
                let model_to_use = model.unwrap_or_else(|| {
                    if matches!(engine.as_str(), "fast_local" | "fast" | "local") {
                        "local-fast-v1".to_string()
                    } else {
                        DEFAULT_MODEL.to_string()
                    }
                });
                let base_url = url.unwrap_or_else(default_ollama_url);
                classify_images_batch(
                    db_path,
                    &engine,
                    &model_to_use,
                    &base_url,
                    limit,
                    force,
                    Some(&stop_flag),
                )?;
                Ok(())
            }
        }
        Commands::ExportPhotos {
            dest,
            all_duplicates,
            no_explorer,
        } => {
            if cli.interactive {
                run_interactive_classification_cli(db_path)
            } else {
                export_real_photos(
                    db_path,
                    dest.as_deref(),
                    !all_duplicates,
                    !no_explorer,
                    Some(&stop_flag),
                )?;
                Ok(())
            }
        }
        Commands::Organize {
            dest,
            by,
            mode,
            all_duplicates,
            dry_run,
            manifest,
        } => {
            let opts = OrganizeOptions {
                destination: dest,
                rule: OrganizeRule::parse(&by)?,
                mode: TransferMode::parse(&mode)?,
                only_unique: !all_duplicates,
                dry_run,
                manifest_path: manifest,
            };
            let summary = organize_images(db_path, &opts, Some(&stop_flag))?;
            if let Some(m) = summary.manifest_path {
                println!("Manifesto salvo em: {m}");
            }
            Ok(())
        }
        Commands::Undo { manifest } => {
            undo_organize(&manifest, Some(db_path))?;
            Ok(())
        }
        Commands::Verify {
            reconcile_dir,
            prune,
        } => {
            let summary = verify_and_prune(db_path, reconcile_dir.as_deref(), prune)?;
            println!(
                "Checadas: {} | Existentes: {} | Reconciliadas: {} | Removidas: {} | Ausentes: {}",
                summary.total_checked,
                summary.existing,
                summary.reconciled,
                summary.pruned,
                summary.missing
            );
            Ok(())
        }
        Commands::NamePeople { cli: _, crops_dir } => run_cli_namer(db_path, &crops_dir),
        Commands::ReviewPeople { threshold, cli: _ } => {
            run_cli_similar_people_review(db_path, threshold)
        }
        Commands::ClusterPeople { threshold, apply } => {
            let clusters = cluster_similar_people(db_path, threshold, apply)?;
            if clusters.is_empty() {
                println!("Nenhum cluster seguro encontrado (threshold={threshold:.2}).");
            } else {
                for c in clusters {
                    println!(
                        " - '{}' <- {:?}{}",
                        c.canonical_label,
                        c.members,
                        if apply {
                            format!(" ({} foto(s) atualizada(s))", c.merged_count)
                        } else {
                            " [simulação — use --apply para mesclar]".to_string()
                        }
                    );
                }
            }
            Ok(())
        }
        Commands::View {
            image_id,
            person,
            cli: _,
        } => run_cli_photo_viewer(db_path, image_id, person.as_deref()),
        Commands::Pipeline {
            path,
            model,
            prompt,
            url,
            limit,
            no_face_detect,
            no_ai,
        } => {
            if cli.interactive || path.is_none() {
                run_interactive_pipeline(db_path)
            } else if let Some(root) = path {
                info!("[Etapa 1/2] Iniciando varredura de diretórios e disco...");
                scan_and_save_images(&root, db_path, None, 1000, Some(&stop_flag))?;
                if stop_flag.load(Ordering::Relaxed) {
                    return Ok(());
                }
                if no_ai {
                    info!("[Etapa 2/2] Iniciando catalogação facial biométrica local (sem IA)...");
                } else {
                    info!("[Etapa 2/2] Iniciando avaliação e descrição com Ollama...");
                }
                let opts = ProcessOptions {
                    model,
                    prompt,
                    ollama_url: url.unwrap_or_else(default_ollama_url),
                    limit,
                    timeout_secs: 120,
                    use_face_detection: !no_face_detect,
                    describe_ai: !no_ai,
                };
                process_images(db_path, &opts, Some(&stop_flag))?;
                Ok(())
            } else {
                Ok(())
            }
        }
    }
}
