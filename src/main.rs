use anyhow::Result;
use clap::{Parser, Subcommand};
use imagesorter::db::{reset_errors_to_pending, DEFAULT_DB_PATH};
use imagesorter::describe_images::{
    default_ollama_url, interactive_describe_prompt, process_images, ProcessOptions, DEFAULT_MODEL,
    DEFAULT_PROMPT,
};
use imagesorter::duplicate_finder::{
    calculate_and_store_hashes, export_unique_images, run_interactive_duplicates_cli,
};
use imagesorter::face_cropper::DEFAULT_CROPS_DIR;
use imagesorter::face_identity_review::{run_cli_similar_people_review, DEFAULT_MIN_SIMILARITY};
use imagesorter::image_classifier::{
    classify_images_batch, export_real_photos, run_interactive_classification_cli,
};
use imagesorter::interactive_menu::{
    run_interactive_cli, run_interactive_explorer, run_interactive_pipeline, show_status,
};
use imagesorter::interactive_namer::run_cli_namer;
use imagesorter::logging::init_logging;
use imagesorter::photo_viewer::run_cli_photo_viewer;
use imagesorter::scan_images::{interactive_scan_prompt, scan_and_save_images};
use log::{info, warn};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "imagesorter",
    about = "ImageSorter: Indexador, classificador, deduplicador, avaliador com Ollama e reconhecedor facial (YuNet/SFace ONNX)."
)]
struct Cli {
    /// Inicia o menu interativo guiado (CLI)
    #[arg(short = 'i', long = "interactive", global = true)]
    interactive: bool,

    /// Reservado para a GUI nativa (etapa 2); no momento inicia o menu CLI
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
    #[command(alias = "menu", alias = "gui", alias = "dashboard")]
    Interactive,

    /// Explorar e buscar imagens e pessoas
    #[command(alias = "search", alias = "gallery")]
    Explore,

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
    #[command(alias = "live", alias = "live-eval", alias = "eval-gui")]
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

    /// Identificar imagens duplicadas, ciclar entre fotos repetidas e decidir qual manter
    #[command(alias = "dedup", alias = "dup")]
    Duplicates {
        /// Compatibilidade com o CLI antigo (já executa em modo terminal)
        #[arg(long = "cli")]
        cli: bool,
        /// Método de hash ('sha256' exato ou 'dhash' perceptual)
        #[arg(long = "method", default_value = "sha256", value_parser = ["sha256", "dhash"])]
        method: String,
        /// Forçar recálculo de hashes para todas as imagens
        #[arg(long = "rehash")]
        rehash: bool,
    },

    /// Exportar apenas imagens únicas para uma pasta
    #[command(alias = "export", alias = "exportar")]
    ExportUnique {
        /// Caminho da pasta de destino (pergunta via seletor/console se omitido)
        dest: Option<PathBuf>,
        /// Não abrir a pasta no explorador de arquivos após a conclusão
        #[arg(long = "no-explorer")]
        no_explorer: bool,
    },

    /// Classificar imagens em Fotos Reais, Prints de Tela e Ícones/Assets
    #[command(alias = "classify-images", alias = "classificar")]
    Classify {
        /// Motor de classificação: 'fast_local' (padrão) ou 'ollama'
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

    /// Interface interativa para nomear e unificar pessoas
    #[command(alias = "rename", alias = "identify")]
    NamePeople {
        /// Compatibilidade com o CLI antigo (já executa em modo terminal)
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
        /// Compatibilidade com o CLI antigo (já executa em modo terminal)
        #[arg(long = "cli")]
        cli: bool,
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
        /// Compatibilidade com o CLI antigo (já executa em modo terminal)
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    init_logging(cli.debug, cli.log_file.as_deref());

    if cli.gui {
        warn!("A interface gráfica (GUI) em Rust está planejada para a segunda etapa. Iniciando modo CLI interativo.");
        return run_interactive_cli(&cli.db);
    }

    let db_path = &cli.db;
    let Some(command) = cli.command else {
        return run_interactive_cli(db_path);
    };

    match command {
        Commands::Interactive => run_interactive_cli(db_path),
        Commands::Explore => run_interactive_explorer(db_path),
        Commands::Scan {
            path,
            ext,
            batch_size,
        } => {
            if cli.interactive || path.is_none() {
                interactive_scan_prompt(db_path)?;
            } else if let Some(root) = path {
                scan_and_save_images(&root, db_path, ext.as_deref(), batch_size, None)?;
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
                process_images(db_path, &opts, None)?;
            }
            Ok(())
        }
        Commands::Status => show_status(db_path),
        Commands::Duplicates {
            cli: _,
            method,
            rehash,
        } => {
            if rehash {
                calculate_and_store_hashes(db_path, &method, true, None)?;
            }
            run_interactive_duplicates_cli(db_path)
        }
        Commands::ExportUnique { dest, no_explorer } => {
            export_unique_images(db_path, dest.as_deref(), !no_explorer, None)?;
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
                classify_images_batch(db_path, &engine, &model_to_use, &base_url, limit, force, None)?;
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
                export_real_photos(db_path, dest.as_deref(), !all_duplicates, !no_explorer, None)?;
                Ok(())
            }
        }
        Commands::NamePeople { cli: _, crops_dir } => run_cli_namer(db_path, &crops_dir),
        Commands::ReviewPeople { threshold, cli: _ } => {
            run_cli_similar_people_review(db_path, threshold)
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
                scan_and_save_images(&root, db_path, None, 1000, None)?;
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
                process_images(db_path, &opts, None)?;
                Ok(())
            } else {
                Ok(())
            }
        }
    }
}
