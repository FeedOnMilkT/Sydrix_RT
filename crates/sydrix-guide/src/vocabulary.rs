//! The bytes of every token, and which tokens may come next.

use crate::grammar::{Grammar, Matcher, Step};

/// The tokens of a model as bytes.
#[derive(Debug, Clone)]
pub struct Vocabulary {
    bytes: Vec<u8>,
    /// Where the bytes of a token end; they begin where those of the one before end.
    ends: Vec<u32>,
    /// The tokens that have any, in the order of their bytes: those that begin alike are
    /// neighbours, so that a mask looks at a common beginning only once.
    order: Vec<u32>,
}

impl Vocabulary {
    /// `tokens` in the order of their ids. `None` for those that are not text, such as the one
    /// that ends a turn: no grammar allows them.
    pub fn new(tokens: impl IntoIterator<Item = Option<Vec<u8>>>) -> Self {
        let (mut bytes, mut ends) = (Vec::new(), Vec::new());
        for token in tokens {
            bytes.extend(token.unwrap_or_default());
            ends.push(bytes.len() as u32);
        }
        let mut vocabulary = Self {
            bytes,
            ends,
            order: Vec::new(),
        };
        let mut order: Vec<u32> = (0..vocabulary.ends.len() as u32)
            .filter(|&id| vocabulary.at(id).is_some())
            .collect();
        order.sort_unstable_by(|&a, &b| vocabulary.at(a).cmp(&vocabulary.at(b)));
        vocabulary.order = order;
        vocabulary
    }

    fn at(&self, id: u32) -> Option<&[u8]> {
        let id = id as usize;
        let end = *self.ends.get(id)? as usize;
        let begin = match id {
            0 => 0,
            _ => self.ends[id - 1] as usize,
        };
        Some(&self.bytes[begin..end]).filter(|text| !text.is_empty())
    }

    /// The bytes of a token, if it is text.
    pub fn text(&self, token: i32) -> Option<&[u8]> {
        self.at(u32::try_from(token).ok()?)
    }

    /// The tokens that fit after `matcher`, as `words` words of 32 bits: bit t % 32 of word t / 32
    /// for token t. A token that completes the text may hold anything after that.
    pub fn mask(&self, grammar: &Grammar, matcher: &Matcher, words: usize) -> Vec<u32> {
        let mut mask = vec![0_u32; words];
        // The places after each beginning of the last token that was looked at, as indices of
        // `places`: many are the same.
        let mut places = vec![matcher.clone()];
        let mut after = vec![0_usize];
        let mut last: &[u8] = &[];
        // The byte of the last token that did not fit.
        let mut wrong = None;
        for &id in &self.order {
            let text = self.at(id).unwrap_or_default();
            let common = last.iter().zip(text).take_while(|(a, b)| a == b).count();
            if wrong.is_some_and(|at| common > at) {
                continue;
            }
            after.truncate(common + 1);
            let mut place = after.last().copied().unwrap_or_default();
            places.truncate(place + 1);
            wrong = None;
            for (at, &byte) in text.iter().enumerate().skip(common) {
                if !places[place].is_complete() {
                    match places[place].step(grammar, byte) {
                        Step::Same => {}
                        Step::Next(next) => {
                            places.push(next);
                            place += 1;
                        }
                        Step::No => {
                            wrong = Some(at);
                            break;
                        }
                    }
                }
                after.push(place);
            }
            last = text;
            if wrong.is_none()
                && let Some(word) = mask.get_mut(id as usize / 32)
            {
                *word |= 1 << (id % 32);
            }
        }
        mask
    }
}
