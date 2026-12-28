//! Who owns which page of the cache. Full pages can be shared by requests that begin with the same words, and
//! are kept after their last user leaves, until the room is needed.

use crate::bugs::Bug;
use crate::model::PAGE;
use std::collections::{BTreeMap, HashMap};

/// The words of a page, and the name of the page before it. Names are never used twice, so a page whose
/// predecessor is gone can no longer be found.
type Key = (u64, [u32; PAGE]);

pub struct Pages {
    free: Vec<u32>,
    users: Vec<u32>,
    known: HashMap<Key, (u32, u64)>,
    keys: Vec<Option<Key>>,
    /// Known pages without a user, by when they were last used.
    idle: BTreeMap<u64, u32>,
    since: Vec<u64>,
    clock: u64,
    pub bug: Option<Bug>,
}

impl Pages {
    pub fn new(n: usize) -> Pages {
        Pages {
            free: (0..n as u32).rev().collect(),
            users: vec![0; n],
            known: HashMap::new(),
            keys: vec![None; n],
            idle: BTreeMap::new(),
            since: vec![0; n],
            clock: 0,
            bug: None,
        }
    }

    pub fn total(&self) -> usize {
        self.users.len()
    }

    pub fn available(&self) -> usize {
        self.free.len() + self.idle.len()
    }

    /// Pages nobody uses now, kept in case their words come again.
    pub fn kept(&self) -> Vec<u32> {
        self.idle.values().copied().collect()
    }

    pub fn take(&mut self) -> Option<u32> {
        let page = self.free.pop().or_else(|| {
            let (_, page) = self.idle.pop_first()?;
            self.known.remove(&self.keys[page as usize].take().unwrap());
            Some(page)
        })?;
        self.users[page as usize] = 1;
        Some(page)
    }

    pub fn release(&mut self, page: u32) {
        let p = page as usize;
        if self.bug == Some(Bug::DoubleRelease) && self.users[p] == 2 {
            self.users[p] = 1;
        }
        if self.users[p] == 0 {
            return; // only a planted mistake gets here: `check` proves it for the real engine
        }
        self.users[p] -= 1;
        if self.users[p] == 0 {
            if self.keys[p].is_some() {
                self.clock += 1;
                self.since[p] = self.clock;
                self.idle.insert(self.clock, page);
            } else {
                self.free.push(page);
            }
        }
    }

    fn key(&self, before: u64, words: &[u32]) -> Key {
        (if self.bug == Some(Bug::NoParent) { 0 } else { before }, words.try_into().unwrap())
    }

    /// Finds a full page with these words after the page called `before`, and becomes one of its users.
    pub fn share(&mut self, before: u64, words: &[u32]) -> Option<(u32, u64)> {
        let (page, name) = *self.known.get(&self.key(before, words))?;
        self.join(page);
        Some((page, name))
    }

    fn join(&mut self, page: u32) {
        if self.users[page as usize] == 0 {
            self.idle.remove(&self.since[page as usize]);
        }
        self.users[page as usize] += 1;
    }

    /// The planted mistake `no-copy`: a page that only begins with the right words.
    pub fn share_part(&mut self, before: u64, words: &[u32]) -> Option<(u32, usize)> {
        let same = |k: &Key| k.1.iter().zip(words).take_while(|(a, b)| a == b).count();
        let (n, page) = self.known.iter().filter(|(k, _)| k.0 == before).map(|(k, v)| (same(k), v.0)).max()?;
        if n == 0 {
            return None;
        }
        self.join(page);
        Some((page, n))
    }

    /// Makes a full page known. Returns its name; if the same words are known already, theirs.
    pub fn publish(&mut self, page: u32, before: u64, words: &[u32]) -> u64 {
        let key = self.key(before, words);
        if let Some((_, name)) = self.known.get(&key) {
            return *name;
        }
        self.clock += 1;
        if self.keys[page as usize].is_none() {
            self.keys[page as usize] = Some(key);
            self.known.insert(key, (page, self.clock));
        }
        self.clock
    }

    /// Every page must be free, idle, or used by exactly as many requests as hold it.
    pub fn check<'a>(&self, holders: impl Iterator<Item = &'a [u32]>) -> Result<(), String> {
        let mut count = vec![0; self.total()];
        for pages in holders {
            pages.iter().for_each(|&p| count[p as usize] += 1);
        }
        if count != self.users {
            return Err("a page has the wrong number of users".into());
        }
        let mut seen = vec![false; self.total()];
        for &p in self.free.iter().chain(self.idle.values()) {
            if std::mem::replace(&mut seen[p as usize], true) || count[p as usize] > 0 {
                return Err(format!("page {p} is free twice, or free and in use"));
            }
        }
        match (0..self.total()).find(|&p| !seen[p] && count[p] == 0) {
            Some(p) => Err(format!("page {p} is lost")),
            None => Ok(()),
        }
    }
}
