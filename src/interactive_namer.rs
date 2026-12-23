//! Nomeação e unificação interativa de pessoas catalogadas via terminal (CLI).

use crate::db::{get_known_people, get_person_images, rename_or_merge_known_person};
use crate::face_cropper::ensure_face_crop_for_person;
use crate::face_identity_review::{run_cli_similar_people_review, DEFAULT_MIN_SIMILARITY};
use crate::prompt::{open_in_system, prompt_line};
use anyhow::Result;
use std::path::Path;

/// Executa o fluxo de nomeação e unificação interativa de pessoas pelo terminal.
pub fn run_cli_namer(db_path: &str, crops_dir: &str) -> Result<()> {
    let mut people = get_known_people(db_path)?;
    if people.is_empty() {
        println!("\nNenhuma pessoa catalogada no banco de dados. Execute a avaliação primeiro.");
        return Ok(());
    }

    println!("\n{}", "=".repeat(65));
    println!("NOMEAÇÃO E UNIFICAÇÃO INTERATIVA DE PESSOAS (CLI)");
    println!("{}", "=".repeat(65));
    println!("Total de pessoas catalogadas: {}", people.len());

    let mut idx = 0usize;
    while idx < people.len() {
        let person = people[idx].clone();
        let label = person.person_label.clone();
        let imgs = get_person_images(db_path, &label)?;

        println!("{}", "-".repeat(65));
        println!("[{}/{}] Pessoa Atual: {label}", idx + 1, people.len());
        println!(" - Fotos em que aparece: {}", imgs.len());
        println!(" - Descrição física: {}", person.description);

        if let Some(crop_path) = ensure_face_crop_for_person(db_path, &label, crops_dir) {
            let p = Path::new(&crop_path);
            if p.exists() {
                println!(" - Recorte do rosto salvo em: {crop_path}");
                open_in_system(p);
            }
        } else {
            println!(" - (Recorte facial não pôde ser gerado)");
        }

        println!("\nOpções:");
        println!(" [1] Digitar novo nome (ex: João, Maria)");
        println!(" [2] Unificar com outra pessoa já existente (corrigir duplicata)");
        println!(" [r] Revisar pares de pessoas semelhantes (biometria local)");
        println!(" [ENTER / 3] Manter como está e ir para a próxima");
        println!(" [q] Sair");

        let Some(choice) = prompt_line("\nEscolha uma opção: ") else {
            break;
        };
        match choice.to_lowercase().as_str() {
            "q" => {
                println!("Encerrando nomeação interativa.");
                break;
            }
            "r" => {
                run_cli_similar_people_review(db_path, DEFAULT_MIN_SIMILARITY)?;
                people = get_known_people(db_path)?;
                continue;
            }
            "1" => {
                if let Some(new_name) =
                    prompt_line(&format!("Digite o novo nome para '{label}': "))
                {
                    if !new_name.is_empty() && new_name != label {
                        let res = rename_or_merge_known_person(db_path, &label, &new_name, None)?;
                        println!(
                            "[OK] Atualizado: '{label}' -> '{new_name}' ({} fotos alteradas).",
                            res.affected_images
                        );
                    }
                }
            }
            "2" => {
                let others: Vec<String> = get_known_people(db_path)?
                    .into_iter()
                    .map(|p| p.person_label)
                    .filter(|l| l != &label)
                    .collect();
                if others.is_empty() {
                    println!("Nenhuma outra pessoa disponível para unificação.");
                    continue;
                }
                println!("\nPessoas disponíveis para unificar:");
                for (i, name) in others.iter().enumerate() {
                    println!("  {}. {name}", i + 1);
                }
                if let Some(sel) = prompt_line("Selecione o número da pessoa correta: ") {
                    match sel.parse::<usize>() {
                        Ok(n) if n >= 1 && n <= others.len() => {
                            let target = &others[n - 1];
                            let res = rename_or_merge_known_person(db_path, &label, target, None)?;
                            println!(
                                "[OK] Unificado: '{label}' agora é '{target}' ({} fotos atualizadas).",
                                res.affected_images
                            );
                        }
                        _ => println!("Opção inválida."),
                    }
                }
            }
            _ => {}
        }
        idx += 1;
    }

    println!("\nProcesso de nomeação interativa concluído!");
    Ok(())
}
