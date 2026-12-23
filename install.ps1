<#
.SYNOPSIS
    Script de setup inicial do ImageSorter (Rust) para Windows (PowerShell nativo).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install.ps1
    powershell -ExecutionPolicy Bypass -File .\install.ps1 -Yes
    powershell -ExecutionPolicy Bypass -File .\install.ps1 -CheckOnly
#>

param(
    [switch]$Yes,
    [switch]$CheckOnly,
    [switch]$DebugBuild,
    [switch]$SkipBuild,
    [switch]$SkipTests,
    [switch]$SkipOllama
)

$ErrorActionPreference = "Stop"

$YunetFile   = "models/face_detection_yunet_2023mar.onnx"
$YunetSha256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
$SfaceFile   = "models/face_recognition_sface_2021dec.onnx"
$SfaceSha256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"

function Write-Info($msg) { Write-Host "[INFO] $msg" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "[OK]   $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "[AVISO] $msg" -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "[ERRO] $msg" -ForegroundColor Red }

function Confirm-Action($prompt) {
    if ($Yes) { return $true }
    $reply = Read-Host "$prompt [S/n]"
    return ($reply -eq "" -or $reply -match "^(s|sim|y|yes)$")
}

function Add-CargoPath {
    $cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
    if ((Test-Path $cargoBin) -and ($env:Path -notlike "*$cargoBin*")) {
        $env:Path = "$cargoBin;$env:Path"
    }
}

function Test-ModelIntegrity($path, $expected) {
    if (-not (Test-Path $path)) {
        Write-Err "Modelo nao encontrado: $path"
        return $false
    }
    $actual = (Get-FileHash -Path $path -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $expected.ToLower()) {
        Write-Err "SHA-256 invalido para $path (obtido: $actual, esperado: $expected)"
        return $false
    }
    Write-Ok "Modelo validado: $path"
    return $true
}

Write-Host "============================================================"
Write-Host "  ImageSorter (Rust) - Setup Inicial (Windows PowerShell)"
Write-Host "============================================================"

if (-not (Test-Path "Cargo.toml")) {
    Write-Err "Execute .\install.ps1 a partir da raiz do repositorio (Cargo.toml nao encontrado)."
    exit 1
}

$pending = $false
$hasWinget = [bool](Get-Command winget -ErrorAction SilentlyContinue)

# 1. CMake
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    Write-Warn "CMake nao encontrado."
    $pending = $true
    if (-not $CheckOnly) {
        if ($hasWinget -and (Confirm-Action "Deseja instalar Kitware.CMake via winget?")) {
            winget install --id Kitware.CMake -e --accept-package-agreements --accept-source-agreements
        } else {
            Write-Warn "Instale manualmente: winget install --id Kitware.CMake -e"
        }
    }
} else {
    Write-Ok "CMake encontrado."
}

# 2. Visual Studio C++ Build Tools (MSVC)
$hasMsvc = [bool](Get-Command cl.exe -ErrorAction SilentlyContinue)
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not $hasMsvc -and (Test-Path $vswhere)) {
    $vsPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vsPath) { $hasMsvc = $true }
}
if (-not $hasMsvc) {
    Write-Warn "Visual Studio C++ Build Tools (MSVC) nao encontrado."
    $pending = $true
    if (-not $CheckOnly) {
        if ($hasWinget -and (Confirm-Action "Deseja instalar Visual Studio 2022 Build Tools (C++) via winget?")) {
            winget install --id Microsoft.VisualStudio.2022.BuildTools -e `
                --accept-package-agreements --accept-source-agreements `
                --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
        } else {
            Write-Warn "Instale manualmente o workload 'Desktop development with C++'."
        }
    }
} else {
    Write-Ok "Visual Studio C++ Build Tools (MSVC) encontrado."
}

# 3. Rust / Cargo
Add-CargoPath
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Warn "Rust/Cargo nao encontrados."
    $pending = $true
    if (-not $CheckOnly) {
        if ($hasWinget -and (Confirm-Action "Deseja instalar Rustup via winget?")) {
            winget install --id Rustlang.Rustup -e --accept-package-agreements --accept-source-agreements
            Add-CargoPath
        } else {
            Write-Warn "Instale manualmente em https://rustup.rs"
            exit 1
        }
    }
} else {
    $rustVer = (rustc --version)
    $cargoVer = (cargo --version)
    Write-Ok "$rustVer / $cargoVer"
}

# 4. Modelos ONNX
$m1 = Test-ModelIntegrity $YunetFile $YunetSha256
$m2 = Test-ModelIntegrity $SfaceFile $SfaceSha256
if (-not ($m1 -and $m2)) {
    Write-Err "Modelos ONNX ausentes ou corrompidos."
    exit 1
}

# 5. Ollama opcional
if (-not $SkipOllama) {
    if (Get-Command ollama -ErrorAction SilentlyContinue) {
        Write-Ok "Ollama encontrado."
    } else {
        Write-Warn "Ollama nao encontrado (opcional - para descricoes IA). Instale: winget install Ollama.Ollama"
    }
}

if ($CheckOnly) {
    if ($pending) {
        Write-Err "Verificacao concluida com pendencias."
        exit 1
    }
    Write-Ok "Ambiente pronto para compilar o ImageSorter!"
    exit 0
}

# 6. Build e testes
if (-not $SkipBuild) {
    if ($DebugBuild) {
        Write-Info "Compilando ImageSorter (debug)..."
        cargo build
        $profileDir = "debug"
    } else {
        Write-Info "Compilando ImageSorter (release)..."
        cargo build --release
        $profileDir = "release"
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Ok "Binario gerado em: target\$profileDir\imagesorter.exe"
}

if (-not $SkipTests) {
    Write-Info "Executando testes (cargo test)..."
    cargo test
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Ok "Todos os testes passaram!"
}

Write-Ok "Setup concluido! Execute .\target\release\imagesorter.exe serve para abrir a Web UI local."
