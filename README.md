# ImageSorter (Rust)

Sistema local em **Rust** para indexação, detecção e reconhecimento facial biométrico (ONNX Runtime com **YuNet** e **SFace**, sem depender de OpenCV C++), classificação de tipos de imagem, deduplicação (SHA-256 / dHash), descrição visual opcional via **Ollama** e exportação organizada usando **SQLite** embutido.

> **Nota sobre GUI:** esta etapa cobre o núcleo completo, CLI direta e todos os menus interativos de terminal. A interface gráfica nativa em Rust está planejada para uma segunda etapa (`--gui` atualmente inicia o menu CLI).

---

## 📋 Pré-requisitos

- **Rust 1.80+** (testado com `rustc 1.100.0` / `cargo 1.100.0`).
- **SQLite** já vem embutido via `rusqlite` (`bundled`).
- **ONNX Runtime** é baixado automaticamente pelo `ort-sys` na compilação (CPU, usando os modelos já presentes em `models/`).
- **[Ollama](https://ollama.com/)** *(opcional)* — apenas para descrições textuais de cena e classificação via VLM (`--engine ollama`).

---

## ⚡ Setup Inicial Automático (`install.sh`)

Para **Linux**, **macOS** e **Windows** (via Git Bash, MSYS2 ou WSL):

```bash
chmod +x install.sh   # Linux / macOS
./install.sh          # Verifica/instala deps + Rust, valida modelos ONNX, compila e testa
```

Opções úteis:
- `./install.sh --yes` — modo não-interativo (instala dependências ausentes sem perguntar).
- `./install.sh --check-only` — apenas verifica o ambiente e os hashes SHA-256 dos modelos.
- `./install.sh --skip-tests` / `--skip-build` / `--debug` / `--skip-ollama`.

---

## 🚀 Compilação e Execução

```bash
# Compilar em modo release
cargo build --release

# Rodar menu interativo principal (CLI)
cargo run --release
# ou
./target/release/imagesorter -i
```

### Exemplos de subcomandos

```bash
# Ver estatísticas do banco SQLite
cargo run -- --db images.db status

# Escanear pasta ou disco recursivamente
cargo run -- scan ./fotos --db images.db --ext jpg png webp --batch-size 1000

# Processar apenas com biometria facial local (YuNet + SFace, sem Ollama)
cargo run -- describe --no-ai --db images.db

# Processar com biometria local + descrição de cena via Ollama
cargo run -- describe --model llama3.2-vision --limit 50

# Retentar imagens com erro anterior
cargo run -- describe --retry-errors

# Pipeline completo (scan -> describe)
cargo run -- pipeline ./fotos --no-ai

# Classificar imagens (padrão: motor local rápido 'fast_local')
cargo run -- classify
cargo run -- classify --engine ollama --model llava --force

# Gerenciar duplicatas e recalcular hashes (sha256 ou dhash)
cargo run -- duplicates --rehash --method dhash

# Exportar apenas imagens únicas ou apenas fotos reais
cargo run -- export-unique ./unicas --no-explorer
cargo run -- export-photos ./fotos_reais --no-explorer

# Nomear/unificar pessoas, revisar pares semelhantes por similaridade facial e explorar o acervo
cargo run -- name-people
cargo run -- review-people --threshold 0.35
cargo run -- view --person "Carlos"
cargo run -- explore

# Logs detalhados e arquivo de log
cargo run -- --debug --log-file execucao.log scan ./fotos
```

---

## 🧱 Arquitetura em `src/`

| Módulo | Responsabilidade |
| --- | --- |
| [main.rs](src/main.rs) | CLI unificada (`clap`) com todos os subcomandos, aliases e flags |
| [db.rs](src/db.rs) | Esquema SQLite compatível com `images.db` legado, migrações e consultas |
| [scan_images.rs](src/scan_images.rs) | Varredura recursiva em lotes e prompt interativo |
| [duplicate_finder.rs](src/duplicate_finder.rs) | Hash SHA-256 e perceptual dHash, agrupamento, exportação de únicas e revisão CLI |
| [image_classifier.rs](src/image_classifier.rs) | Classificador rápido local (EXIF, canal alfa, blocos 8×8 planos, Sobel, Laplaciano, quantização 12-bit, tiras de texto + softmax), suporte Ollama e exportação de fotos reais |
| [face_cropper.rs](src/face_cropper.rs) | Detector facial **YuNet** via `ort` ONNX Runtime (com validação SHA-256, tiles sobrepostos em imagens grandes e NMS), recortes em memória/disco e parser de bounding boxes |
| [face_recognition.rs](src/face_recognition.rs) | Alinhamento facial 5-pontos (Umeyama 2D fechado 112×112), embeddings **SFace** 128-D L2-normalizados, cache por assinatura de arquivo e matching conservador |
| [face_identity_review.rs](src/face_identity_review.rs) | Sugestão de pares semelhantes com detecção de co-ocorrência e revisão CLI |
| [describe_images.rs](src/describe_images.rs) | Pipeline completo (YuNet + SFace + Ollama opcional), prompts de catálogo e parsers tolerantes |
| [photo_viewer.rs](src/photo_viewer.rs) | Visualizador CLI, rotação em disco (com orientação EXIF) e recorte manual |
| [interactive_namer.rs](src/interactive_namer.rs) | Nomeação e unificação interativa de pessoas (CLI) |
| [interactive_menu.rs](src/interactive_menu.rs) | Menu principal, explorador/busca, `status` e pipeline guiado |
| [logging.rs](src/logging.rs) / [prompt.rs](src/prompt.rs) | Logger timestamped (stdout + arquivo) e utilitários de terminal/SO |

Os modelos `.onnx` e licenças permanecem em `models/` (`face_detection_yunet_2023mar.onnx` e `face_recognition_sface_2021dec.onnx`), validados por SHA-256 em tempo de execução.

---

## 🗄️ Compatibilidade do Banco SQLite

O esquema é compatível com o `images.db` gerado pela versão Python anterior, incluindo tabelas `images` e `known_people`, índices e migrações automáticas (`ALTER TABLE`) para bancos antigos.

---

## 🧪 Testes

A suíte cobre migração de banco, varredura, deduplicação SHA-256/dHash, classificador local e Ollama (servidor HTTP mock), rotação/recorte manual e **inferência real** com YuNet e SFace em `test_data/astronaut.png`:

```bash
cargo test
```
