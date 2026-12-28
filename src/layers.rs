//! Our numbers between the layers against a trusted reference, made by checks/reference.py.

use crate::model::{Ask, Model, PAGE, ROWS, Row};

/// Numbers between layers and scores of one text, from checks/reference.py or from us.
struct Trace {
    states: Vec<Vec<f32>>,
    scores: Vec<f32>,
}

fn answer_key(stem: &str, m: &Model) -> Result<(Vec<u32>, Trace), String> {
    let read = |end: &str| std::fs::read(format!("reference/{stem}{end}")).map_err(|e| format!("{stem}: {e}"));
    let facts: serde_json::Value = serde_json::from_slice(&read(".json")?).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = facts["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let all: Vec<f32> = read(".bin")?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let (level, levels) = (ids.len() * m.shape.dim, m.shape.layers + 1);
    assert_eq!(all.len(), level * levels + ids.len() * m.shape.vocab);
    let states = all[..level * levels].chunks_exact(level).map(<[f32]>::to_vec).collect();
    Ok((ids, Trace { states, scores: all[level * levels..].to_vec() }))
}

fn our_trace(m: &Model, ids: &[u32]) -> Trace {
    let table: Vec<u32> = (0..ids.len().div_ceil(PAGE) as u32).rev().collect();
    let ask = Some(Ask { seed: 0, pos: 0, target: -1, heat: 0.0, min_p: 0.0 });
    let mut t = Trace { states: vec![Vec::new(); m.shape.layers + 1], scores: Vec::new() };
    for (c, part) in ids.chunks(ROWS / 2).enumerate() {
        let rows: Vec<Row> =
            part.iter().enumerate().map(|(i, &token)| Row { token, pos: c * ROWS / 2 + i, turn: c * ROWS / 2 + i, table: 0, ask }).collect();
        let mut tap = Vec::new();
        m.step_with(&rows, &[&table], Some(&mut tap));
        t.states.iter_mut().zip(tap).for_each(|(s, new)| s.extend(new));
        (0..part.len()).for_each(|i| t.scores.extend(m.scores(i)));
    }
    t
}

/// Error after each layer (typical token, relative to the size of its numbers), and the worst error of a score.
fn distance(a: &Trace, truth: &Trace, dim: usize) -> (Vec<f64>, f64) {
    let layer = |(a, b): (&Vec<f32>, &Vec<f32>)| {
        let mut each: Vec<f64> = a
            .chunks_exact(dim)
            .zip(b.chunks_exact(dim))
            .map(|(a, b)| {
                let off: f64 = a.iter().zip(b).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
                (off / b.iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt()
            })
            .collect();
        each.sort_by(f64::total_cmp);
        each[each.len() / 2]
    };
    let scores = a.scores.iter().zip(&truth.scores).fold(0f64, |s, (a, b)| s.max((a - b).abs() as f64));
    (a.states.iter().zip(&truth.states).map(layer).collect(), scores)
}

/// Our error may be at most this many times the error of Hugging Face's own run.
const LIMIT: f64 = 2.0;

pub struct Comparison {
    pub ok: bool,
    pub tokens: usize,
    /// Tokens after which the best next token is another one.
    pub other: usize,
    /// The worst layer's error, as a multiple of Hugging Face's error there.
    pub worst: f64,
    /// Worst error of a score, and the error after each layer: ours, then Hugging Face's.
    pub scores: [f64; 2],
    pub each: [Vec<f64>; 2],
}

/// `kind` names Hugging Face's own run with the same cache precision, "full" or "half". The truth is a 64-bit run.
pub fn compare(m: &Model, name: &str, language: &str, kind: &str) -> Result<Comparison, String> {
    let (ids, truth) = answer_key(&format!("{name}-{language}-exact"), m)?;
    let (_, theirs) = answer_key(&format!("{name}-{language}-{kind}"), m)?;
    let ours = our_trace(m, &ids);
    let ((a, sa), (b, sb)) = (distance(&ours, &truth, m.shape.dim), distance(&theirs, &truth, m.shape.dim));
    let best = |t: &Trace| -> Vec<usize> {
        t.scores.chunks_exact(m.shape.vocab).map(|s| (0..s.len()).max_by(|x, y| s[*x].total_cmp(&s[*y])).unwrap()).collect()
    };
    let other = best(&ours).iter().zip(best(&truth)).filter(|(a, b)| **a != *b).count();
    let worst = a.iter().zip(&b).skip(1).map(|(a, b)| a / b).fold(0.0, f64::max);
    Ok(Comparison { ok: worst <= LIMIT && sa <= LIMIT * sb && other == 0, tokens: ids.len(), other, worst, scores: [sa, sb], each: [a, b] })
}
