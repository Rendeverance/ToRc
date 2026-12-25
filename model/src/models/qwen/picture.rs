//! picture.rs - what a picture in the prompt changes in the hyper-connection pass (qwen4exp).
//!
//! The tower's rows stand where the prompt's `<|image_pad|>` tokens are. Three things in the pass read a token or its
//! position, and each takes the picture's instead: the embedding (every stream starts as the same copy of it, so a
//! picture's row goes into all of them), the rope (four planes a position: the temporal one stays where the picture
//! starts, height and width follow the grid), and the n-gram layer, which hashes token ids and has none for a picture,
//! so one id from the file stands in for every row of it. The DeltaNet layers read no position, and the indexer pools
//! rows in the prompt's order, picture or not.
//!
//! A prompt without a picture has no spans and no planes, and none of this runs.

use std::borrow::Cow;

/// A prompt's picture rows: each span starts at an absolute row of the prompt and is d_model numbers a row.
pub type Spans = [(u32, Vec<f32>)];

/// The rope planes of a prompt with a picture, `[temporal, height, width, spare]` a row, and of every row after it.
#[derive(Clone, Copy)]
pub struct Planes<'a> {
    prompt: &'a [[u32; 4]],
    /// a row past the prompt's planes is at its own number plus this (Model::pos_shift)
    shift: i64,
    /// 1 for the MTP block (ahead)
    lead: usize,
}

impl<'a> Planes<'a> {
    pub fn new(prompt: &'a [[u32; 4]], shift: i64) -> Self {
        Planes { prompt, shift, lead: 0 }
    }

    /// The same planes for the MTP block, whose row q joins row q's streams with token q + 1: the token decides where
    /// the row is, so row q takes the planes of q + 1. They are moved back by one, which leaves every distance as it
    /// was and puts a row of text where a prompt without a picture has it: the block's cache may hold such rows from
    /// the chat's earlier turns.
    pub fn ahead(self) -> Self {
        Planes { lead: 1, ..self }
    }

    /// Row q's planes.
    pub fn at(&self, q: usize) -> [u32; 4] {
        let p = q + self.lead;
        let v = self.prompt.get(p).copied().unwrap_or([(p as i64 + self.shift) as u32; 4]);
        v.map(|x| x.saturating_sub(self.lead as u32))
    }

    /// The planes of the n rows from pos0.
    pub fn block(&self, pos0: u32, n: usize) -> Vec<[u32; 4]> {
        (0..n).map(|t| self.at(pos0 as usize + t)).collect()
    }
}

/// The pictures of the prompt a pass belongs to: no spans and no planes for a prompt of words alone.
#[derive(Clone, Copy)]
pub struct Pictures<'a> {
    pub spans: &'a Spans,
    pub planes: Option<Planes<'a>>,
}

impl<'a> Pictures<'a> {
    pub fn new(spans: &'a Spans, prompt: Option<&'a [[u32; 4]]>, shift: i64) -> Self {
        Pictures { spans, planes: prompt.map(|p| Planes::new(p, shift)) }
    }

    /// The picture rows among the n rows from pos0: each one's place in the block and its dm numbers.
    pub fn rows(&self, pos0: u32, n: usize, dm: usize) -> impl Iterator<Item = (usize, &'a [f32])> + use<'a> {
        let (spans, p0) = (self.spans, pos0 as usize);
        spans.iter().flat_map(move |(start, rows)| {
            let start = *start as usize;
            let (s, e) = (start.max(p0), (start + rows.len() / dm).min(p0 + n));
            (s..e).map(move |p| (p - p0, &rows[(p - start) * dm..(p - start + 1) * dm]))
        })
    }

    /// Writes the picture rows of a block over its streams (n x hc dm), the same row into every stream.
    pub fn paste(&self, pos0: u32, n: usize, dm: usize, hc: usize, res: &mut [f32]) {
        for (t, row) in self.rows(pos0, n, dm) {
            for stream in res[t * hc * dm..(t + 1) * hc * dm].chunks_exact_mut(dm) {
                stream.copy_from_slice(row);
            }
        }
    }

    /// The block's token ids as the n-gram layer hashes them: `id` for every row of a picture.
    pub fn hashed<'t>(&self, tokens: &'t [u32], pos0: u32, dm: usize, id: u32) -> Cow<'t, [u32]> {
        let mut ids = Cow::Borrowed(tokens);
        for (t, _) in self.rows(pos0, tokens.len(), dm) {
            if ids[t] != id {
                ids.to_mut()[t] = id;
            }
        }
        ids
    }
}

/// Why the hyper-connection pass cannot take a picture, if it cannot. A refusal, because each of these would otherwise
/// give a fluent answer to a picture the model did not see right.
pub fn refusal(piped: bool, deep: usize, sections: &[u32; 4], n_rot: u32) -> Option<&'static str> {
    if piped {
        // the indexer turns a pool by the planes of its first row, which can be in the block before, and a request to
        // the worker carries only its own rows' (VISION.md)
        return Some("this model reads pictures on one machine only: start the server without TORC_PIPE");
    }
    if deep > 0 {
        return Some("this model takes no deepstack planes, and the vision file has some: it belongs to another model");
    }
    if !crate::ops::interleaves(sections, n_rot) {
        return Some("this model file's rope.dimension_sections do not give every rope pair a picture plane");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt of 3 words, a 3 x 2 picture and 2 words, as Engine::apply_images lays it out: the picture starts at
    /// position 3 and the words after it at 3 + max(3, 2).
    fn planes() -> Vec<[u32; 4]> {
        let mut v: Vec<[u32; 4]> = (0..3).map(|p| [p; 4]).collect();
        v.extend((0..6).map(|i| [3, 3 + i / 3, 3 + i % 3, 0]));
        v.extend([[6; 4], [7; 4]]);
        v
    }

    /// Two pictures, of 6 rows at row 3 and 2 rows at row 11, two numbers a row.
    fn spans() -> Vec<(u32, Vec<f32>)> {
        vec![(3, (0..12).map(|v| v as f32).collect()), (11, vec![100.0, 101.0, 102.0, 103.0])]
    }

    #[test]
    fn rows_past_the_prompt_go_on_from_its_last_plane() {
        let v = planes();
        let shift = v[10][0] as i64 + 1 - v.len() as i64;
        let p = Planes::new(&v, shift);
        assert_eq!(p.at(4), [3, 3, 4, 0]);
        assert_eq!(p.at(10), [7; 4]);
        assert_eq!((p.at(11), p.at(20)), ([8; 4], [17; 4]));
        assert_eq!(p.block(8, 4), vec![[3, 4, 5, 0], [6; 4], [7; 4], [8; 4]]);
    }

    /// What a pipeline worker is sent block by block (pipe.rs) is what one machine reads, however the prompt and the
    /// reply after it are cut.
    #[test]
    fn a_blocks_planes_are_the_prompts_whatever_the_blocks() {
        let v = planes();
        let p = Planes::new(&v, v[10][0] as i64 + 1 - v.len() as i64);
        let (n, whole) = (20, p.block(0, 20));
        assert_eq!(whole[..v.len()], v[..]);
        for b in 1..n {
            let cut: Vec<[u32; 4]> = (0..n).step_by(b).flat_map(|q| p.block(q as u32, b.min(n - q))).collect();
            assert_eq!(cut, whole, "blocks of {b}");
        }
    }

    #[test]
    fn an_mtp_row_is_where_its_token_is() {
        let v = planes();
        let p = Planes::new(&v, -3);
        let a = p.ahead();
        // words before the picture keep the position a prompt without one gives them
        assert_eq!((a.at(0), a.at(1)), ([0; 4], [1; 4]));
        // the distance between two rows is the distance between their tokens
        for (q, r) in [(0, 2), (2, 7), (4, 9), (7, 12), (9, 15)] {
            for k in 0..3 {
                let far = |x: [u32; 4], y: [u32; 4]| y[k] as i64 - x[k] as i64;
                assert_eq!(far(a.at(q), a.at(r)), far(p.at(q + 1), p.at(r + 1)), "rows {q} and {r}, plane {k}");
            }
        }
    }

    #[test]
    fn a_picture_is_pasted_into_every_stream_whatever_the_blocks() {
        let (s, dm, hc, n) = (spans(), 2, 4, 14);
        let pic = Pictures::new(&s, None, 0);
        let fresh = |len: usize| vec![-1.0f32; len * hc * dm];
        let mut whole = fresh(n);
        pic.paste(0, n, dm, hc, &mut whole);
        for t in 0..n {
            for st in 0..hc {
                let got = &whole[(t * hc + st) * dm..][..dm];
                let want = match t {
                    3..9 => [(t - 3) as f32 * 2.0, (t - 3) as f32 * 2.0 + 1.0],
                    11 => [100.0, 101.0],
                    12 => [102.0, 103.0],
                    _ => [-1.0; 2],
                };
                assert_eq!(got, want, "row {t}, stream {st}");
            }
        }
        // cut into blocks of any size, a row alone included
        for b in 1..n {
            let mut cut = Vec::new();
            for p in (0..n).step_by(b) {
                let mut r = fresh(b.min(n - p));
                pic.paste(p as u32, b.min(n - p), dm, hc, &mut r);
                cut.extend(r);
            }
            assert_eq!(cut, whole, "blocks of {b}");
        }
    }

    #[test]
    fn the_ngram_layer_hashes_the_files_id_for_a_picture() {
        let s = spans();
        let pic = Pictures::new(&s, None, 0);
        let ids: Vec<u32> = (0..14).collect();
        let got = pic.hashed(&ids, 0, 2, 777);
        for (t, &id) in got.iter().enumerate() {
            let there = (3..9).contains(&t) || (11..13).contains(&t);
            assert_eq!(id, if there { 777 } else { t as u32 }, "row {t}");
        }
        assert_eq!(&*pic.hashed(&ids[7..12], 7, 2, 777), &[777, 777, 9, 10, 777]);
        // ids that are the file's already, and a prompt of words, are not copied
        assert!(matches!(pic.hashed(&[777; 6], 3, 2, 777), Cow::Borrowed(_)));
        assert!(matches!(Pictures::new(&[], None, 0).hashed(&ids, 0, 2, 777), Cow::Borrowed(_)));
    }

    #[test]
    fn what_the_pass_cannot_do_right_it_refuses() {
        let s = [11, 11, 10, 0];
        assert_eq!(refusal(false, 0, &s, 64), None);
        assert!(refusal(true, 0, &s, 64).is_some_and(|w| w.contains("TORC_PIPE")));
        assert!(refusal(false, 3, &s, 64).is_some_and(|w| w.contains("deepstack")));
        // no sections at all, and sections whose interleaving leaves pairs over
        assert!(refusal(false, 0, &[0; 4], 64).is_some());
        assert!(refusal(false, 0, &[24, 20, 20, 0], 128).is_some());
    }
}
