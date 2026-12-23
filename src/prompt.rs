//! Utilitários compartilhados de prompt via terminal e abertura de arquivos/pastas no SO.

use log::warn;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::Command;

/// Exibe `prompt`, lê uma linha do stdin e retorna `Ok(Some(trimmed))`.
/// Retorna `Ok(None)` em caso de EOF.
pub fn prompt_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    let _ = io::stdout().flush();
    let mut line = String::new();
    match io::stdin().lock().read_line(&mut line) {
        Ok(0) => None,
        Ok(_) => Some(line.trim().to_string()),
        Err(_) => None,
    }
}

/// Aguarda o usuário pressionar Enter (ignora EOF).
pub fn pause_enter(prompt: &str) {
    let _ = prompt_line(prompt);
}

/// Abre um arquivo ou diretório no aplicativo padrão do sistema operacional.
pub fn open_in_system(path: &Path) -> bool {
    if !path.exists() {
        return false;
    }
    #[cfg(target_os = "windows")]
    let res = Command::new("cmd")
        .args(["/C", "start", "", &path.to_string_lossy()])
        .spawn();

    #[cfg(target_os = "macos")]
    let res = Command::new("open").arg(path).spawn();

    #[cfg(all(unix, not(target_os = "macos")))]
    let res = Command::new("xdg-open").arg(path).spawn();

    match res {
        Ok(_) => true,
        Err(e) => {
            warn!("Não foi possível abrir '{}': {e}", path.display());
            false
        }
    }
}

/// Tenta selecionar um diretório usando diálogos nativos disponíveis no SO (zenity/kdialog/PowerShell/osascript),
/// recorrendo à leitura via terminal caso nenhum ambiente gráfico esteja disponível.
pub fn select_directory(initial_dir: Option<&Path>, title: &str) -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        let init = initial_dir
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| ".".to_string());
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $f = New-Object System.Windows.Forms.FolderBrowserDialog; \
             $f.Description = '{}'; \
             $f.SelectedPath = '{}'; \
             if ($f.ShowDialog() -eq 'OK') {{ Write-Output $f.SelectedPath }}",
            title.replace('\'', "''"),
            init.replace('\'', "''")
        );
        if let Ok(out) = Command::new("powershell")
            .args(["-NoProfile", "-Command", &script])
            .output()
        {
            let selected = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if out.status.success() && !selected.is_empty() {
                return Some(selected);
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let script = format!(
            "POSIX path of (choose folder with prompt \"{}\")",
            title.replace('"', "\\\"")
        );
        if let Ok(out) = Command::new("osascript").args(["-e", &script]).output() {
            let selected = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if out.status.success() && !selected.is_empty() {
                return Some(selected);
            }
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some() {
            let mut cmd = Command::new("zenity");
            cmd.args(["--file-selection", "--directory", "--title", title]);
            if let Some(dir) = initial_dir {
                cmd.arg(format!("--filename={}/", dir.display()));
            }
            if let Ok(out) = cmd.output() {
                let selected = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if out.status.success() && !selected.is_empty() {
                    return Some(selected);
                }
            }
        }
    }

    prompt_line(&format!("{title}\nDigite o caminho da pasta de destino: "))
        .map(|s| s.trim_matches('"').trim_matches('\'').to_string())
        .filter(|s| !s.is_empty())
}
