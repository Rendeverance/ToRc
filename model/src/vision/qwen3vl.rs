//! qwen3vl.rs - the `qwen3vl_merger` head: Qwen3 VL's tower, which Qwen3.5, Qwen3.6 and Qwen4 took over (without its
//! deepstack projectors). The file is read in mmproj.rs and the tower runs in encoder.rs.

use super::head::{Head, Kind};
use super::mmproj::{Mmproj, Tower};
use super::{Encoded, fit};

pub const KIND: Kind = Kind {
    name: "qwen3vl_merger",
    models: "Qwen3 VL, Qwen3.5, Qwen3.6 and Qwen4",
    load: |path| Ok(Box::new(Mmproj::load(path)?.tower)),
};

impl Head for Tower {
    fn width(&self) -> usize {
        self.hp.proj
    }

    fn deepstack(&self) -> usize {
        self.hp.deepstack.len()
    }

    fn about(&self) -> String {
        let hp = &self.hp;
        let deep = if hp.deepstack.is_empty() {
            String::new()
        } else {
            let blocks: Vec<String> = hp.deepstack.iter().map(|b| b.to_string()).collect();
            format!(", deepstack at block(s) {}", blocks.join(", "))
        };
        format!("{} layers, {} features, patch {}, merge {}{deep}", hp.n_layer, hp.n_embd, hp.patch, hp.merge)
    }

    fn grid(&self, w: usize, h: usize) -> (usize, usize) {
        let (tw, th) = fit(&self.hp, w, h);
        let cell = self.hp.patch * self.hp.merge;
        (tw / cell, th / cell)
    }

    fn read(&self, bytes: &[u8]) -> Result<Encoded, String> {
        self.picture(bytes)
    }
}
