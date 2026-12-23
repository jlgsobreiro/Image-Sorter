# ImageSorter (Rust)

Sistema local em **Rust** para indexação, detecção e reconhecimento facial biométrico (ONNX Runtime com **YuNet** e **SFace**, sem depender de OpenCV C++), classificação paralela de tipos de imagem, deduplicação exata (**SHA-256**) e quase-idêntica (**dHash / Hamming**), organização reversível (`organize`/`undo`), busca **FTS5**, descrição visual opcional via **Ollama** e **Web UI local embutida**.

---

## 📋 Pré-requisitos

- **Rust 1.80+** (testado com `rustc 1.100.0` / `cargo 1.100.0`).
- **SQLite (com FTS5 e WAL)** já vem embutido via `rusqlite` (`bundled`).
- **ONNX Runtime** é baixado automaticamente pelo `ort-sys` usando **`tls-rustls`** (não requer OpenSSL do sistema no Linux/macOS).
- **[Ollama](https://ollama.com/)** *(opcional)* — apenas para descrições textuais de cena e classificação via VLM (`--engine ollama`).
- **Releases pré-compiladas:** o workflow `.github/workflows/release.yml` gera pacotes para Linux (`x86_64`), macOS (`arm64`) e Windows (`x86_64`) em tags `v*`.

---

## ⚡ Setup Inicial Automático

### Linux, macOS e Windows (Git Bash / MSYS2 / WSL)
```bash
chmod +x install.sh   # Linux / macOS
./install.sh          # Verifica/instala deps + Rust, valida modelos ONNX, compila e testa
```

Opções úteis: `--yes`, `--check-only`, `--skip-tests`, `--skip-build`, `--debug`, `--skip-ollama`.

### Windows (PowerShell nativo)
```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
# ou com -Yes / -CheckOnly / -SkipTests / -DebugBuild
```

---

## 🚀 Principais Comandos

```bash
# Interface gráfica Web UI local embutida (Dashboard, Fotos/Viewer com rotação & crop manual,
# Pessoas/Revisão/Clustering, Duplicatas exatas/quase-idênticas, Organizar e Verificar)
cargo run --release -- serve --port 7860
# ou
cargo run --release -- --gui

# Menu interativo no terminal (CLI)
cargo run --release

# Varredura recursiva e status
cargo run -- --db images.db scan ./fotos
cargo run -- --db images.db status

# Processamento facial local (YuNet + SFace, aplica orientação EXIF, persiste embeddings 128-D e face_detections)
cargo run -- describe --no-ai --db images.db

# Processamento completo com descrição de cena via Ollama
cargo run -- describe --model llama3.2-vision --limit 50

# Classificação local paralela (rayon) + gravação de metadados EXIF (resolução, data, câmera)
cargo run -- classify

# Duplicatas exatas (SHA-256) e quase-idênticas (distância de Hamming no dHash) com recomendação de cópia
cargo run -- duplicates --rehash
cargo run -- duplicates --near --max-distance 5

# Agrupamento automático seguro de pessoas semelhantes (respeitando co-ocorrência)
cargo run -- cluster-people --threshold 0.55            # simulação
cargo run -- cluster-people --threshold 0.55 --apply    # aplica merges

# Busca textual rápida (SQLite FTS5)
cargo run -- search-text "Florianópolis"

# Organização por regra (date | person | type | flat) com dry-run, hardlink/symlink/copy/move e undo
cargo run -- organize ./organizado --by date --mode hardlink --dry-run
cargo run -- organize ./organizado --by person --mode copy
cargo run -- undo ./organizado/imagesorter_manifest_YYYYMMDD_HHMMSS.json

# Verificação de caminhos quebrados, reconciliação por SHA-256 e limpeza opcional
cargo run -- verify --reconcile-dir ./fotos_movidas --prune

# Demais comandos herdados
cargo run -- name-people
cargo run -- review-people --threshold 0.35
cargo run -- view --person "Carlos"
cargo run -- export-unique ./unicas --no-explorer
cargo run -- export-photos ./fotos_reais --no-explorer
cargo run -- explore
```

---

## 🧱 Arquitetura em `src/`

| Módulo | Responsabilidade |
| --- | --- |
| [main.rs](src/main.rs) | CLI (`clap`), handler de `Ctrl+C` gracioso e roteamento para Web UI / CLI |
| [web_ui.rs](src/web_ui.rs) | Servidor HTTP local (`tiny_http`) com SPA HTML/CSS/JS offline embutida |
| [db.rs](src/db.rs) | SQLite em modo WAL, migrações, `known_people.embedding`, `face_detections` e índice **FTS5** |
| [image_utils.rs](src/image_utils.rs) | Orientação EXIF, metadados de câmera/data, extração de preview JPEG de RAW/HEIC e codec BLOB 128-D |
| [scan_images.rs](src/scan_images.rs) | Varredura recursiva em lotes e prompt interativo |
| [duplicate_finder.rs](src/duplicate_finder.rs) | Hashes SHA-256/dHash paralelos (`rayon`), distância de Hamming (Union-Find) e recomendação automática |
| [image_classifier.rs](src/image_classifier.rs) | Classificador rápido paralelo (`rayon`), Ollama VLM e exportação de fotos reais |
| [face_cropper.rs](src/face_cropper.rs) | Detector facial **YuNet** via `ort` (SHA-256 validado, *tiles* sobrepostos, NMS e orientação EXIF) |
| [face_recognition.rs](src/face_recognition.rs) | Alinhamento 5-pontos Umeyama 112×112, **SFace** 128-D e matching com múltiplas referências persistidas |
| [face_identity_review.rs](src/face_identity_review.rs) | Pares semelhantes, co-ocorrência e clustering automático seguro |
| [describe_images.rs](src/describe_images.rs) | Pipeline YuNet + SFace + Ollama opcional, persistência de embeddings/detecções e status `skipped` |
| [organizer.rs](src/organizer.rs) | Organização por `date`/`person`/`type`/`flat` (`copy`/`move`/`hardlink`/`symlink`), `--dry-run` e `undo` |
| [verify.rs](src/verify.rs) | Detecção de caminhos ausentes, reconciliação de movidos via SHA-256 e `--prune` |
| [photo_viewer.rs](src/photo_viewer.rs) | Visualizador CLI, rotação em disco (EXIF) e recorte manual |
| [interactive_namer.rs](src/interactive_namer.rs) / [interactive_menu.rs](src/interactive_menu.rs) | Nomeação/unificação CLI, menu principal e explorador com FTS5 |

> **Nota sobre busca semântica CLIP/SigLIP e HEIC/RAW:** arquivos RAW/HEIC usam preview JPEG embutido quando disponível (ou são marcados como `skipped` sem poluir `error`). A busca semântica por embeddings de texto/imagem (CLIP/SigLIP) não vem empacotada por padrão para não adicionar centenas de MB de pesos ONNX sem solicitação.

---

## 🧪 Testes e CI

- Suíte local cobrindo migrações SQLite, FTS5, varredura, duplicatas SHA-256 e dHash/Hamming, classificador paralelo, RAW preview + `skipped`, `organize`/`undo`, `verify`/`reconcile`/`prune`, mock HTTP do Ollama, embeddings persistidos, clustering seguro e inferência real YuNet/SFace em `test_data/astronaut.png`:
  ```bash
  cargo test
  cargo clippy --all-targets -- -D warnings
  ```
- CI multiplataforma em `.github/workflows/ci.yml` (Ubuntu, macOS e Windows).
