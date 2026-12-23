//! Revisão biométrica de pessoas semelhantes e agrupamento automático (clustering)
//! respeitando co-ocorrência na mesma fotografia.

use crate::db::{
    get_connection, get_known_people, get_persisted_reference_embeddings,
    rename_or_merge_known_person, KnownPerson,
};
use crate::face_recognition::{cosine_dot, FaceIdentityMatcher};
use crate::image_utils::blob_to_embedding;
use crate::prompt::{pause_enter, prompt_line};
use anyhow::{bail, Result};
use log::{debug, info};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const DEFAULT_MIN_SIMILARITY: f64 = 0.35;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarPairCandidate {
    pub first: KnownPerson,
    pub second: KnownPerson,
    pub score: f64,
    pub confidence: String,
    pub confidence_tag: String,
    pub co_occurs: bool,
    pub first_photo_count: usize,
    pub second_photo_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonCluster {
    pub canonical_label: String,
    pub members: Vec<String>,
    pub merged_count: usize,
}

fn unordered_pair_key(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

/// Calcula pares de pessoas que aparecem juntas na mesma foto e contagem de fotos por pessoa.
pub fn get_people_cooccurrence_and_counts(
    db_path: &str,
) -> (HashSet<(String, String)>, HashMap<String, usize>) {
    let mut cooccurring = HashSet::new();
    let mut counts: HashMap<String, usize> = HashMap::new();

    let Ok(conn) = get_connection(db_path) else {
        return (cooccurring, counts);
    };
    let Ok(mut stmt) =
        conn.prepare("SELECT people_present FROM images WHERE people_present IS NOT NULL")
    else {
        return (cooccurring, counts);
    };

    let rows = match stmt.query_map([], |r| r.get::<_, String>(0)) {
        Ok(it) => it,
        Err(e) => {
            debug!("Falha ao consultar co-ocorrência no banco: {e}");
            return (cooccurring, counts);
        }
    };

    for row in rows.flatten() {
        if row.is_empty() {
            continue;
        }
        let Ok(list) = serde_json::from_str::<Vec<String>>(&row) else {
            continue;
        };
        let mut unique: Vec<String> = list
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        unique.sort();
        unique.dedup();
        for label in &unique {
            *counts.entry(label.clone()).or_insert(0) += 1;
        }
        for i in 0..unique.len() {
            for j in (i + 1)..unique.len() {
                cooccurring.insert(unordered_pair_key(&unique[i], &unique[j]));
            }
        }
    }

    (cooccurring, counts)
}

fn max_similarity_between_people(
    first: &KnownPerson,
    second: &KnownPerson,
    persisted: &HashMap<String, Vec<[f64; 128]>>,
    matcher: &FaceIdentityMatcher,
) -> Result<Option<f64>> {
    if let (Some(l1), Some(l2)) = (
        persisted.get(&first.person_label),
        persisted.get(&second.person_label),
    ) {
        let mut best = f64::NEG_INFINITY;
        for a in l1 {
            for b in l2 {
                let s = cosine_dot(a, b);
                if s > best {
                    best = s;
                }
            }
        }
        if best.is_finite() {
            return Ok(Some(best));
        }
    }
    matcher.compare_people(first, second)
}

/// Retorna pares acima de `min_similarity`, ordenados do mais para o menos similar.
pub fn find_similar_people(
    db_path: &str,
    min_similarity: f64,
    filter_cooccurring: bool,
) -> Result<Vec<SimilarPairCandidate>> {
    if !min_similarity.is_finite() || !(-1.0..=1.0).contains(&min_similarity) {
        bail!("min_similarity deve estar entre -1 e 1.");
    }

    let people: Vec<KnownPerson> = get_known_people(db_path)?
        .into_iter()
        .filter(|p| {
            p.embedding.is_some()
                || p.face_crop_path
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
        })
        .collect();

    if people.len() < 2 {
        return Ok(Vec::new());
    }

    let persisted_raw = get_persisted_reference_embeddings(db_path)?;
    let persisted: HashMap<String, Vec<[f64; 128]>> = persisted_raw
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().filter_map(|b| blob_to_embedding(&b)).collect()))
        .filter(|(_, v): &(_, Vec<[f64; 128]>)| !v.is_empty())
        .collect();

    let (cooccurring, counts) = get_people_cooccurrence_and_counts(db_path);
    let matcher = FaceIdentityMatcher::default_conservative()?;
    let mut candidates = Vec::new();

    for i in 0..people.len() {
        for j in (i + 1)..people.len() {
            let first = &people[i];
            let second = &people[j];
            let Some(score) = max_similarity_between_people(first, second, &persisted, &matcher)?
            else {
                continue;
            };
            if score < min_similarity {
                continue;
            }
            let co_occurs =
                cooccurring.contains(&unordered_pair_key(&first.person_label, &second.person_label));
            if filter_cooccurring && co_occurs {
                continue;
            }

            let (confidence, confidence_tag) = if score >= 0.65 {
                ("Alta", "Alta")
            } else if score >= 0.45 {
                ("Média", "Média")
            } else {
                ("Possível", "Possível")
            };

            candidates.push(SimilarPairCandidate {
                first: first.clone(),
                second: second.clone(),
                score,
                confidence: confidence.to_string(),
                confidence_tag: confidence_tag.to_string(),
                co_occurs,
                first_photo_count: *counts.get(&first.person_label).unwrap_or(&0),
                second_photo_count: *counts.get(&second.person_label).unwrap_or(&0),
            });
        }
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(candidates)
}

/// Agrupa automaticamente pessoas com similaridade >= `min_similarity` (Union-Find seguro)
/// sem nunca fundir pessoas que aparecem juntas na mesma foto (co-ocorrência).
/// Quando `apply == true`, executa a fusão no banco mantendo o rótulo com mais fotos (ou mais antigo).
pub fn cluster_similar_people(
    db_path: &str,
    min_similarity: f64,
    apply: bool,
) -> Result<Vec<PersonCluster>> {
    let pairs = find_similar_people(db_path, min_similarity, true)?;
    if pairs.is_empty() {
        return Ok(Vec::new());
    }

    let (cooccurring, counts) = get_people_cooccurrence_and_counts(db_path);
    let mut labels: Vec<String> = Vec::new();
    let mut idx_map: HashMap<String, usize> = HashMap::new();
    for p in &pairs {
        for lbl in [&p.first.person_label, &p.second.person_label] {
            if !idx_map.contains_key(lbl) {
                idx_map.insert(lbl.clone(), labels.len());
                labels.push(lbl.clone());
            }
        }
    }

    let n = labels.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut members: Vec<HashSet<String>> = labels
        .iter()
        .map(|l| {
            let mut s = HashSet::new();
            s.insert(l.clone());
            s
        })
        .collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for p in &pairs {
        let ra = find(&mut parent, idx_map[&p.first.person_label]);
        let rb = find(&mut parent, idx_map[&p.second.person_label]);
        if ra == rb {
            continue;
        }
        // Verifica se algum membro de ra co-ocorre com algum membro de rb
        let conflict = members[ra].iter().any(|la| {
            members[rb]
                .iter()
                .any(|lb| cooccurring.contains(&unordered_pair_key(la, lb)))
        });
        if conflict {
            continue;
        }
        parent[rb] = ra;
        let moved: Vec<String> = members[rb].drain().collect();
        members[ra].extend(moved);
    }

    let mut groups: HashMap<usize, Vec<String>> = HashMap::new();
    for (i, lbl) in labels.into_iter().enumerate() {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(lbl);
    }

    let mut result = Vec::new();
    for (_, mut g) in groups {
        if g.len() < 2 {
            continue;
        }
        // Escolhe como canônico quem tem mais fotos (empate: ordem alfabética)
        g.sort_by(|a, b| {
            counts
                .get(b)
                .unwrap_or(&0)
                .cmp(counts.get(a).unwrap_or(&0))
                .then_with(|| a.cmp(b))
        });
        let canonical = g[0].clone();
        let mut merged_count = 0usize;
        if apply {
            for other in &g[1..] {
                let r = rename_or_merge_known_person(db_path, other, &canonical, None)?;
                merged_count += r.affected_images;
            }
            info!(
                "Cluster unificado em '{}': {:?} ({merged_count} fotos atualizadas)",
                canonical,
                &g[1..]
            );
        }
        result.push(PersonCluster {
            canonical_label: canonical,
            members: g,
            merged_count,
        });
    }
    Ok(result)
}

/// Interface de terminal para revisar e unificar pessoas com rostos semelhantes.
pub fn run_cli_similar_people_review(db_path: &str, min_similarity: f64) -> Result<()> {
    println!("\n{}", "=".repeat(65));
    println!("REVISAO FACIAL INTERATIVA DE PESSOAS SEMELHANTES");
    println!("{}", "=".repeat(65));
    println!("Limiar de similaridade biometrica: >= {min_similarity:.2}");
    println!("Calculando correspondencias nos embeddings/recortes locais...");

    let mut candidates = find_similar_people(db_path, min_similarity, false)?;
    if candidates.is_empty() {
        println!(
            "\n[OK] Nenhum par de pessoas com similaridade facial acima do limiar foi encontrado."
        );
        pause_enter("\nPressione Enter para voltar ao menu...");
        return Ok(());
    }

    println!(
        "\nForam encontrados {} par(es) para verificacao manual.",
        candidates.len()
    );

    let mut idx = 0usize;
    while idx < candidates.len() {
        let item = &candidates[idx];
        let p_a = &item.first;
        let p_b = &item.second;

        let desc_a: String = p_a.description.chars().take(60).collect();
        let desc_b: String = p_b.description.chars().take(60).collect();
        println!("\n{}", "-".repeat(65));
        println!("PAR {} de {}:", idx + 1, candidates.len());
        println!(
            " * Pessoa A: '{}' ({} foto(s)) - Descricao: {desc_a}",
            p_a.person_label, item.first_photo_count
        );
        println!(
            " * Pessoa B: '{}' ({} foto(s)) - Descricao: {desc_b}",
            p_b.person_label, item.second_photo_count
        );
        println!(
            " * Similaridade: {:.3} (Confianca: {})",
            item.score, item.confidence
        );
        if item.co_occurs {
            println!(" [!] AVISO: Ambas aparecem juntas na mesma foto! Provavelmente sao pessoas diferentes.");
        }

        println!("\nOpcoes:");
        println!(
            "  [1] Mesclar '{}' em '{}' (Manter '{}')",
            p_b.person_label, p_a.person_label, p_a.person_label
        );
        println!(
            "  [2] Mesclar '{}' em '{}' (Manter '{}')",
            p_a.person_label, p_b.person_label, p_b.person_label
        );
        println!("  [3] Pular este par (nao sao a mesma pessoa)");
        println!("  [0] Encerrar revisao e voltar");

        let Some(choice) = prompt_line("\nEscolha uma opcao (1/2/3/0): ") else {
            break;
        };
        match choice.as_str() {
            "0" => break,
            "1" => {
                let confirm = prompt_line(&format!(
                    "Confirma mesclar '{}' em '{}'? (s/n): ",
                    p_b.person_label, p_a.person_label
                ))
                .unwrap_or_default()
                .to_lowercase();
                if confirm == "s" {
                    let res = rename_or_merge_known_person(
                        db_path,
                        &p_b.person_label,
                        &p_a.person_label,
                        None,
                    )?;
                    println!(
                        "[OK] Sucesso: {} imagem(ns) atualizada(s).",
                        res.affected_images
                    );
                    candidates = find_similar_people(db_path, min_similarity, false)?;
                }
            }
            "2" => {
                let confirm = prompt_line(&format!(
                    "Confirma mesclar '{}' em '{}'? (s/n): ",
                    p_a.person_label, p_b.person_label
                ))
                .unwrap_or_default()
                .to_lowercase();
                if confirm == "s" {
                    let res = rename_or_merge_known_person(
                        db_path,
                        &p_a.person_label,
                        &p_b.person_label,
                        None,
                    )?;
                    println!(
                        "[OK] Sucesso: {} imagem(ns) atualizada(s).",
                        res.affected_images
                    );
                    candidates = find_similar_people(db_path, min_similarity, false)?;
                }
            }
            "3" => idx += 1,
            _ => println!("Opcao invalida."),
        }
    }

    println!("\nRevisao concluida.");
    pause_enter("\nPressione Enter para continuar...");
    Ok(())
}
