//! Cheap ways to guess the next tokens. A guess can only cost time: the main model checks every one.

use crate::file::ModelFile;
use crate::gpu::Gpu;
use crate::model::{Ask, Limits, Model, PAGE, ROWS, Row};
use crate::pages::Pages;
use std::collections::HashMap;

pub enum Guesser {
    None,
    /// Repeats what followed the last time the same two or three tokens appeared.
    Lookup,
    Model(Box<Small>),
}

/// What a guesser gets to see of a request.
pub struct View<'a> {
    pub id: u64,
    pub tokens: &'a [u32],
    pub count: usize,
    /// How the main model will choose. A guesser that uses the same noise guesses better.
    pub ask: Ask,
}

/// A small model with its own cache.
pub struct Small {
    pub model: Model,
    pages: Pages,
    held: HashMap<u64, Held>,
}

#[derive(Default)]
struct Held {
    pages: Vec<u32>,
    /// The tokens whose keys and values are in the pages, right or wrong.
    fed: Vec<u32>,
}

impl Small {
    pub fn new(model: Model) -> Small {
        Small { pages: Pages::new(model.pages), model, held: HashMap::new() }
    }

    pub fn forget(&mut self, id: u64) {
        if let Some(h) = self.held.remove(&id) {
            h.pages.into_iter().for_each(|p| self.pages.release(p));
        }
    }

    /// Runs all missing tokens of each request; returns a choice for the last token of each.
    fn feed(&mut self, ids: &[u64], texts: &[Vec<u32>], asks: &[Ask]) -> Vec<u32> {
        let mut todo: Vec<(usize, usize)> = Vec::new();
        for (i, id) in ids.iter().enumerate() {
            todo.extend((self.held[id].fed.len()..texts[i].len()).map(|p| (i, p)));
        }
        let mut out = vec![0; ids.len()];
        for part in todo.chunks(ROWS) {
            let last = |i: usize, p: usize| p + 1 == texts[i].len();
            let rows: Vec<Row> = part
                .iter()
                .map(|&(i, p)| Row { token: texts[i][p], pos: p, turn: p, table: i, ask: last(i, p).then_some(asks[i]) })
                .collect();
            let tables: Vec<&[u32]> = ids.iter().map(|id| &self.held[id].pages[..]).collect();
            let picks = self.model.step(&rows, &tables);
            part.iter().filter(|&&(i, p)| last(i, p)).zip(picks).for_each(|(&(i, _), pick)| out[i] = pick.token);
        }
        for (id, text) in ids.iter().zip(texts) {
            self.held.get_mut(id).unwrap().fed.clone_from(text);
        }
        out
    }

    fn guess(&mut self, views: &[View]) -> Vec<Vec<u32>> {
        let mut out = vec![Vec::new(); views.len()];
        let mut on: Vec<usize> = Vec::new();
        for (i, v) in views.iter().enumerate() {
            let h = self.held.entry(v.id).or_default();
            // whatever was rejected since last time stops counting here
            let same = h.fed.iter().zip(v.tokens).take_while(|(a, b)| a == b).count();
            h.fed.truncate(same.min(v.tokens.len() - 1));
            let need = (v.tokens.len() + v.count).div_ceil(PAGE);
            while h.pages.len() < need {
                match self.pages.take() {
                    Some(p) => h.pages.push(p),
                    None => break,
                }
            }
            if h.pages.len() >= need && v.count > 0 && v.tokens.len() + v.count <= self.model.span {
                on.push(i);
            }
        }
        let mut texts: Vec<Vec<u32>> = views.iter().map(|v| v.tokens.to_vec()).collect();
        for round in 0.. {
            on.retain(|&i| views[i].count > round);
            if on.is_empty() {
                return out;
            }
            let ids: Vec<u64> = on.iter().map(|&i| views[i].id).collect();
            let asks: Vec<Ask> = on.iter().map(|&i| Ask { pos: views[i].ask.pos + round as i32, ..views[i].ask }).collect();
            let now: Vec<Vec<u32>> = on.iter().map(|&i| texts[i].clone()).collect();
            for (&i, token) in on.iter().zip(self.feed(&ids, &now, &asks)) {
                texts[i].push(token);
                out[i].push(token);
            }
        }
        unreachable!()
    }
}

fn lookup(tokens: &[u32], count: usize) -> Vec<u32> {
    for n in [3, 2] {
        if tokens.len() <= n {
            continue;
        }
        let end = &tokens[tokens.len() - n..];
        if let Some(at) = tokens[..tokens.len() - 1].windows(n).rposition(|w| w == end) {
            return tokens[at + n..].iter().take(count).copied().collect();
        }
    }
    Vec::new()
}

impl Guesser {
    pub fn guess(&mut self, views: &[View]) -> Vec<Vec<u32>> {
        match self {
            Guesser::None => vec![Vec::new(); views.len()],
            Guesser::Lookup => views.iter().map(|v| lookup(v.tokens, v.count)).collect(),
            Guesser::Model(m) => m.guess(views),
        }
    }

    pub fn forget(&mut self, id: u64) {
        if let Guesser::Model(m) = self {
            m.forget(id);
        }
    }
}

/// The small model that guesses for the big one.
const SMALL: &str = "models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf";

pub fn guesser(gpu: &std::rc::Rc<Gpu>, name: &str, limits: Limits) -> Result<Guesser, String> {
    Ok(match name {
        "none" => Guesser::None,
        "lookup" => Guesser::Lookup,
        "small" => Guesser::Model(Box::new(Small::new(Model::open(gpu, &ModelFile::named(SMALL)?, limits)?))),
        _ => return Err(format!("no guesser is called {name}")),
    })
}
