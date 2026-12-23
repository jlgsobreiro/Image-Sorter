#!/usr/bin/env bash
# Script de setup inicial do ImageSorter (Rust) para Windows (Git Bash/MSYS2/WSL), Linux e macOS.
# Verifica/instala dependências de build, Rust/Cargo, valida os modelos ONNX (YuNet/SFace),
# verifica o Ollama (opcional), compila o projeto e executa os testes.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

YUNET_FILE="models/face_detection_yunet_2023mar.onnx"
YUNET_SHA256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE_FILE="models/face_recognition_sface_2021dec.onnx"
SFACE_SHA256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
MIN_RUST_MAJOR=1
MIN_RUST_MINOR=80

AUTO_YES=0
CHECK_ONLY=0
SKIP_BUILD=0
SKIP_TESTS=0
BUILD_DEBUG=0
SKIP_OLLAMA=0

# --- Utilidades de log ---
if [[ -t 1 ]]; then
  C_RESET="\033[0m"
  C_INFO="\033[1;34m"
  C_OK="\033[1;32m"
  C_WARN="\033[1;33m"
  C_ERR="\033[1;31m"
else
  C_RESET=""
  C_INFO=""
  C_OK=""
  C_WARN=""
  C_ERR=""
fi

info() { printf "%b[INFO]%b %s\n" "$C_INFO" "$C_RESET" "$*"; }
ok()   { printf "%b[OK]%b   %s\n" "$C_OK" "$C_RESET" "$*"; }
warn() { printf "%b[AVISO]%b %s\n" "$C_WARN" "$C_RESET" "$*" >&2; }
err()  { printf "%b[ERRO]%b %s\n" "$C_ERR" "$C_RESET" "$*" >&2; }

die() {
  err "$*"
  exit 1
}

usage() {
  cat <<'EOF'
Uso: ./install.sh [opções]

Setup inicial do ImageSorter (Rust) para Linux, macOS e Windows (Git Bash / MSYS2 / WSL).

Opções:
  -y, --yes         Aceita automaticamente a instalação de dependências ausentes
      --check-only  Apenas verifica dependências, Rust e modelos (não instala nem compila)
      --debug       Compila em modo debug em vez de release
      --skip-build  Pula a etapa de compilação (cargo build)
      --skip-tests  Pula a etapa de testes (cargo test)
      --skip-ollama Pula a verificação informativa do Ollama
  -h, --help        Mostra esta ajuda e sai
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -y|--yes)        AUTO_YES=1 ;;
      --check-only)    CHECK_ONLY=1 ;;
      --debug)         BUILD_DEBUG=1 ;;
      --skip-build)    SKIP_BUILD=1 ;;
      --skip-tests)    SKIP_TESTS=1 ;;
      --skip-ollama)   SKIP_OLLAMA=1 ;;
      -h|--help)       usage; exit 0 ;;
      *)               die "Opção desconhecida: $1 (use --help para ver as opções)." ;;
    esac
    shift
  done
}

confirm() {
  local prompt="$1"
  if [[ "$AUTO_YES" -eq 1 ]]; then
    return 0
  fi
  if [[ ! -t 0 ]]; then
    return 1
  fi
  local reply=""
  printf "%s [S/n]: " "$prompt"
  read -r reply || return 1
  local reply_lower
  reply_lower="$(printf '%s' "$reply" | tr '[:upper:]' '[:lower:]')"
  case "$reply_lower" in
    ""|"s"|"sim"|"y"|"yes") return 0 ;;
    *) return 1 ;;
  esac
}

run_as_root() {
  if [[ "$(id -u 2>/dev/null || echo 1000)" -eq 0 ]]; then
    "$@"
  elif command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    die "É necessário privilégio de administrador (sudo) para executar: $*"
  fi
}

have() {
  command -v "$1" >/dev/null 2>&1
}

# --- Detecção do sistema operacional ---
OS_KIND="unknown"
IS_WSL=0

detect_os() {
  local uname_s
  uname_s="$(uname -s 2>/dev/null || echo unknown)"
  case "$uname_s" in
    Linux*)
      OS_KIND="linux"
      if [[ -r /proc/version ]] && grep -qiE "microsoft|wsl" /proc/version; then
        IS_WSL=1
      fi
      ;;
    Darwin*)
      OS_KIND="macos"
      ;;
    MINGW*|MSYS*|CYGWIN*)
      OS_KIND="windows"
      ;;
    *)
      die "Sistema operacional não suportado por este script: $uname_s"
      ;;
  esac

  if [[ "$IS_WSL" -eq 1 ]]; then
    info "Ambiente detectado: Linux (WSL)"
  else
    info "Ambiente detectado: $OS_KIND ($uname_s)"
  fi
}

# --- Dependências de sistema ---
check_openssl_headers() {
  if have pkg-config && pkg-config --exists openssl 2>/dev/null; then
    return 0
  fi
  return 1
}

ensure_linux_deps() {
  local missing=()
  (have cc || have gcc) || missing+=("compilador C (gcc)")
  (have c++ || have g++) || missing+=("compilador C++ (g++)")
  have cmake || missing+=("cmake")
  have pkg-config || missing+=("pkg-config")
  have curl || missing+=("curl")
  check_openssl_headers || missing+=("headers OpenSSL (libssl-dev/openssl-devel)")

  if [[ "${#missing[@]}" -eq 0 ]]; then
    ok "Dependências de sistema (Linux) presentes."
    return 0
  fi

  warn "Dependências ausentes no Linux: ${missing[*]}"
  if [[ "$CHECK_ONLY" -eq 1 ]]; then
    return 1
  fi

  if ! confirm "Deseja instalar as dependências de sistema automaticamente?"; then
    die "Instale manualmente as dependências acima e execute ./install.sh novamente."
  fi

  if have apt-get; then
    info "Instalando via apt-get..."
    run_as_root apt-get update
    run_as_root apt-get install -y build-essential cmake pkg-config libssl-dev curl ca-certificates
  elif have dnf; then
    info "Instalando via dnf..."
    run_as_root dnf install -y gcc gcc-c++ make cmake pkgconf-pkg-config openssl-devel curl ca-certificates
  elif have yum; then
    info "Instalando via yum..."
    run_as_root yum install -y gcc gcc-c++ make cmake pkgconfig openssl-devel curl ca-certificates
  elif have pacman; then
    info "Instalando via pacman..."
    run_as_root pacman -Sy --needed --noconfirm base-devel cmake pkgconf openssl curl ca-certificates
  elif have zypper; then
    info "Instalando via zypper..."
    run_as_root zypper --non-interactive install gcc gcc-c++ make cmake pkg-config libopenssl-devel curl ca-certificates
  elif have apk; then
    info "Instalando via apk..."
    run_as_root apk add --no-cache build-base cmake pkgconfig openssl-dev curl ca-certificates
  else
    die "Gerenciador de pacotes não reconhecido. Instale manualmente: gcc, g++, make, cmake, pkg-config, openssl dev e curl."
  fi

  ok "Dependências de sistema (Linux) instaladas."
}

configure_macos_openssl_env() {
  if check_openssl_headers; then
    return 0
  fi
  local prefix=""
  if [[ -d /opt/homebrew/opt/openssl@3 ]]; then
    prefix="/opt/homebrew/opt/openssl@3"
  elif [[ -d /usr/local/opt/openssl@3 ]]; then
    prefix="/usr/local/opt/openssl@3"
  elif have brew; then
    prefix="$(brew --prefix openssl@3 2>/dev/null || true)"
  fi
  if [[ -n "$prefix" && -d "$prefix" ]]; then
    export OPENSSL_DIR="$prefix"
    export PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    info "Usando OpenSSL em: $prefix"
  fi
}

ensure_macos_deps() {
  local missing=()
  if ! xcode-select -p >/dev/null 2>&1; then
    missing+=("Xcode Command Line Tools")
  fi
  have cmake || missing+=("cmake")
  have pkg-config || missing+=("pkg-config")
  have curl || missing+=("curl")
  configure_macos_openssl_env
  check_openssl_headers || missing+=("openssl@3")

  if [[ "${#missing[@]}" -eq 0 ]]; then
    ok "Dependências de sistema (macOS) presentes."
    return 0
  fi

  warn "Dependências ausentes no macOS: ${missing[*]}"
  if [[ "$CHECK_ONLY" -eq 1 ]]; then
    return 1
  fi

  if ! xcode-select -p >/dev/null 2>&1; then
    if confirm "Deseja iniciar a instalação do Xcode Command Line Tools?"; then
      xcode-select --install || true
      die "Conclua a instalação do Xcode Command Line Tools na janela aberta e execute ./install.sh novamente."
    else
      die "Xcode Command Line Tools é obrigatório. Execute: xcode-select --install"
    fi
  fi

  if ! have brew; then
    warn "Homebrew não encontrado."
    if confirm "Deseja instalar o Homebrew agora?"; then
      /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
      if [[ -x /opt/homebrew/bin/brew ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
      elif [[ -x /usr/local/bin/brew ]]; then
        eval "$(/usr/local/bin/brew shellenv)"
      fi
    else
      die "Instale o Homebrew (https://brew.sh) ou instale manualmente: cmake, pkg-config e openssl@3."
    fi
  fi

  local brew_pkgs=()
  have cmake || brew_pkgs+=("cmake")
  have pkg-config || brew_pkgs+=("pkg-config")
  have curl || brew_pkgs+=("curl")
  check_openssl_headers || brew_pkgs+=("openssl@3")

  if [[ "${#brew_pkgs[@]}" -gt 0 ]]; then
    if confirm "Deseja instalar via Homebrew (${brew_pkgs[*]})?"; then
      brew install "${brew_pkgs[@]}"
      configure_macos_openssl_env
    else
      die "Instale manualmente via Homebrew: brew install ${brew_pkgs[*]}"
    fi
  fi

  ok "Dependências de sistema (macOS) configuradas."
}

ensure_windows_deps() {
  local missing=()
  local has_msvc=0

  if have cl.exe || have link.exe; then
    has_msvc=1
  elif [[ -f "/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe" ]]; then
    local vs_path
    vs_path="$("/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>/dev/null || true)"
    if [[ -n "$vs_path" ]]; then
      has_msvc=1
    fi
  fi

  if [[ "$has_msvc" -eq 0 ]] && ! have gcc; then
    missing+=("Visual Studio C++ Build Tools (MSVC)")
  fi
  have cmake || missing+=("cmake")
  have curl || missing+=("curl")

  if [[ "${#missing[@]}" -eq 0 ]]; then
    ok "Dependências de sistema (Windows) presentes."
    return 0
  fi

  warn "Dependências ausentes no Windows: ${missing[*]}"
  if [[ "$CHECK_ONLY" -eq 1 ]]; then
    return 1
  fi

  if have winget.exe || have winget; then
    local winget_cmd="winget"
    have winget.exe && winget_cmd="winget.exe"

    if confirm "Deseja tentar instalar as dependências ausentes via winget?"; then
      if ! have cmake; then
        info "Instalando CMake via winget..."
        "$winget_cmd" install --id Kitware.CMake -e --accept-package-agreements --accept-source-agreements
      fi
      if [[ "$has_msvc" -eq 0 ]] && ! have gcc; then
        info "Instalando Visual Studio 2022 Build Tools (C++) via winget..."
        "$winget_cmd" install --id Microsoft.VisualStudio.2022.BuildTools -e \
          --accept-package-agreements --accept-source-agreements \
          --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
      fi
      warn "Se o PATH não refletir imediatamente as ferramentas instaladas, reinicie o terminal (Git Bash) e rode ./install.sh novamente."
      return 0
    fi
  elif have pacman && [[ "${MSYSTEM:-}" == MINGW* || "${MSYSTEM:-}" == UCRT64* || "${MSYSTEM:-}" == CLANG64* ]]; then
    if confirm "Ambiente MSYS2 detectado. Deseja instalar gcc, cmake, pkg-config e curl via pacman?"; then
      pacman -Sy --needed --noconfirm \
        mingw-w64-x86_64-gcc \
        mingw-w64-x86_64-cmake \
        mingw-w64-x86_64-pkg-config \
        mingw-w64-x86_64-openssl \
        curl
      return 0
    fi
  fi

  cat >&2 <<'EOF'
Instale manualmente no Windows (PowerShell como Administrador):
  winget install --id Kitware.CMake -e
  winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
  winget install --id Rustlang.Rustup -e
Depois reabra o Git Bash e execute: ./install.sh
EOF
  exit 1
}

# --- Rust / Cargo ---
load_cargo_env() {
  if [[ -f "$HOME/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
  fi
  if [[ -d "$HOME/.cargo/bin" ]] && [[ ":$PATH:" != *":$HOME/.cargo/bin:"* ]]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  if [[ -n "${CARGO_HOME:-}" && -d "$CARGO_HOME/bin" ]] && [[ ":$PATH:" != *":$CARGO_HOME/bin:"* ]]; then
    export PATH="$CARGO_HOME/bin:$PATH"
  fi
}

check_rust_version() {
  local ver
  ver="$(rustc --version | awk '{print $2}')"
  local major minor
  major="$(echo "$ver" | cut -d. -f1)"
  minor="$(echo "$ver" | cut -d. -f2)"
  if [[ "$major" -lt "$MIN_RUST_MAJOR" ]] || { [[ "$major" -eq "$MIN_RUST_MAJOR" ]] && [[ "$minor" -lt "$MIN_RUST_MINOR" ]]; }; then
    warn "Rust $ver detectado (mínimo recomendado: ${MIN_RUST_MAJOR}.${MIN_RUST_MINOR}.0)."
    return 1
  fi
  ok "Rust $ver / $(cargo --version)"
  return 0
}

ensure_rust() {
  load_cargo_env
  if have rustc && have cargo; then
    if ! check_rust_version; then
      if [[ "$CHECK_ONLY" -eq 0 ]] && have rustup && confirm "Deseja atualizar o Rust para stable (rustup update stable)?"; then
        rustup update stable
        check_rust_version || die "Versão do Rust ainda abaixo do recomendado."
      elif [[ "$CHECK_ONLY" -eq 1 ]]; then
        return 1
      fi
    fi
    return 0
  fi

  warn "Rust/Cargo não encontrados."
  if [[ "$CHECK_ONLY" -eq 1 ]]; then
    return 1
  fi

  if ! confirm "Deseja instalar o Rust (rustup) agora?"; then
    die "Instale o Rust em https://rustup.rs e execute ./install.sh novamente."
  fi

  if [[ "$OS_KIND" == "windows" ]]; then
    if have winget.exe || have winget; then
      local winget_cmd="winget"
      have winget.exe && winget_cmd="winget.exe"
      info "Instalando rustup via winget..."
      "$winget_cmd" install --id Rustlang.Rustup -e --accept-package-agreements --accept-source-agreements
    else
      info "Baixando instalador rustup-init.exe..."
      local tmp_exe
      tmp_exe="$(mktemp -t rustup-init.XXXXXX.exe)"
      curl --proto '=https' --tlsv1.2 -sSfL https://win.rustup.rs/x86_64 -o "$tmp_exe"
      "$tmp_exe" -y --default-toolchain stable
      rm -f "$tmp_exe"
    fi
  else
    info "Instalando rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  fi

  load_cargo_env
  if ! (have rustc && have cargo); then
    die "Rust foi instalado, mas ainda não está no PATH. Reabra o terminal e execute ./install.sh novamente."
  fi
  check_rust_version
}

# --- Validação dos modelos ONNX ---
compute_sha256() {
  local file="$1"
  if have sha256sum; then
    sha256sum "$file" | awk '{print tolower($1)}'
  elif have shasum; then
    shasum -a 256 "$file" | awk '{print tolower($1)}'
  elif have openssl; then
    openssl dgst -sha256 "$file" | awk '{print tolower($NF)}'
  else
    echo ""
  fi
}

verify_model() {
  local path="$1"
  local expected="$2"
  if [[ ! -f "$path" ]]; then
    err "Modelo não encontrado: $path"
    return 1
  fi
  local actual
  actual="$(compute_sha256 "$path")"
  if [[ -z "$actual" ]]; then
    warn "Nenhuma ferramenta SHA-256 encontrada (sha256sum/shasum/openssl); pulando verificação de $path."
    return 0
  fi
  if [[ "$actual" != "$expected" ]]; then
    err "SHA-256 inválido para $path"
    err "  Esperado: $expected"
    err "  Obtido:   $actual"
    return 1
  fi
  ok "Modelo validado: $path"
  return 0
}

verify_models() {
  local status=0
  verify_model "$YUNET_FILE" "$YUNET_SHA256" || status=1
  verify_model "$SFACE_FILE" "$SFACE_SHA256" || status=1
  if [[ "$status" -ne 0 ]]; then
    die "Modelos ONNX ausentes ou corrompidos. Verifique se o diretório 'models/' foi clonado completamente."
  fi
}

# --- Verificação opcional do Ollama ---
check_ollama() {
  if [[ "$SKIP_OLLAMA" -eq 1 ]]; then
    return 0
  fi
  if have ollama; then
    ok "Ollama detectado: $(ollama --version 2>/dev/null || echo instalado)"
    info "Para descrições com IA, baixe um modelo de visão (ex.: ollama pull llava)."
  else
    warn "Ollama não encontrado (opcional — necessário apenas para descrições de cena e '--engine ollama')."
    case "$OS_KIND" in
      linux)   info "  Instalação opcional: curl -fsSL https://ollama.com/install.sh | sh" ;;
      macos)   info "  Instalação opcional: brew install ollama (ou https://ollama.com/download)" ;;
      windows) info "  Instalação opcional: winget install Ollama.Ollama (ou https://ollama.com/download)" ;;
    esac
  fi
}

# --- Build e testes ---
build_and_test() {
  local profile_dir="release"
  local bin_name="imagesorter"
  [[ "$OS_KIND" == "windows" ]] && bin_name="imagesorter.exe"

  if [[ "$SKIP_BUILD" -eq 0 ]]; then
    if [[ "$BUILD_DEBUG" -eq 1 ]]; then
      profile_dir="debug"
      info "Compilando ImageSorter (debug)..."
      cargo build
    else
      info "Compilando ImageSorter (release — o ONNX Runtime será baixado na primeira compilação)..."
      cargo build --release
    fi
    ok "Binário gerado em: target/${profile_dir}/${bin_name}"
  else
    info "Etapa de build ignorada (--skip-build)."
  fi

  if [[ "$SKIP_TESTS" -eq 0 ]]; then
    info "Executando suíte de testes (cargo test)..."
    cargo test
    ok "Todos os testes passaram!"
  else
    info "Etapa de testes ignorada (--skip-tests)."
  fi

  echo ""
  ok "Setup concluído com sucesso!"
  if [[ "$SKIP_BUILD" -eq 0 ]]; then
    echo ""
    echo "Próximos passos:"
    echo "  ./target/${profile_dir}/${bin_name} --help"
    echo "  ./target/${profile_dir}/${bin_name}                    # Menu interativo (CLI)"
    echo "  ./target/${profile_dir}/${bin_name} scan ./fotos       # Indexar imagens"
    echo "  ./target/${profile_dir}/${bin_name} classify           # Classificar localmente"
    echo "  ./target/${profile_dir}/${bin_name} describe --no-ai   # Biometria facial YuNet/SFace"
    echo "  ./target/${profile_dir}/${bin_name} status             # Ver estatísticas"
  fi
}

main() {
  parse_args "$@"
  echo "============================================================"
  echo "  ImageSorter (Rust) — Setup Inicial"
  echo "============================================================"

  [[ -f "Cargo.toml" ]] || die "Execute ./install.sh a partir da raiz do repositório (Cargo.toml não encontrado)."

  detect_os

  local check_failed=0
  case "$OS_KIND" in
    linux)   ensure_linux_deps   || check_failed=1 ;;
    macos)   ensure_macos_deps   || check_failed=1 ;;
    windows) ensure_windows_deps || check_failed=1 ;;
  esac

  ensure_rust || check_failed=1
  verify_models
  check_ollama

  if [[ "$CHECK_ONLY" -eq 1 ]]; then
    if [[ "$check_failed" -ne 0 ]]; then
      die "Verificação concluída com pendências."
    fi
    ok "Ambiente pronto para compilar o ImageSorter!"
    exit 0
  fi

  build_and_test
}

main "$@"
