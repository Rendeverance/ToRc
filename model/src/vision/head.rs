//! head.rs - a vision head as the server sees it, and the table of the ones this build has.
//!
//! A head is everything one projector type needs: reading its file, choosing a picture's size, the tower and its
//! projector, and where the picture's rows stand in the prompt. The server and the forward pass know none of that: they
//! take rows of the language model's width, a grid, and a rope position for each row. So a new projector type is a file
//! of its own here with a `Head` in it, and one line in `KINDS`. VISION.md walks through adding one.

use super::Encoded;

/// One projector type this build can run.
pub struct Kind {
    /// the file's own name for it: clip.projector_type
    pub name: &'static str,
    /// the models whose files carry it, for the message that refuses another type
    pub models: &'static str,
    /// reads the file at a path, weights and all
    pub load: fn(&str) -> Result<Box<dyn Head>, String>,
}

/// The projector types this build runs.
pub const KINDS: &[Kind] = &[super::qwen3vl::KIND];

/// The head of a projector file, by the type the file names.
pub fn open(path: &str) -> Result<Box<dyn Head>, String> {
    let name = super::mmproj::projector_type(path)?;
    match KINDS.iter().find(|k| k.name == name) {
        Some(k) => (k.load)(path),
        None => Err(not_here(path, &name)),
    }
}

/// The refusal of a projector type this build does not run.
pub(crate) fn not_here(path: &str, name: &str) -> String {
    let have: Vec<String> = KINDS.iter().map(|k| format!("{} ({})", k.name, k.models)).collect();
    format!("{path}: projector {name} is not implemented; this build does {}", have.join(", "))
}

/// A vision head, loaded. One is shared by the server's slots, so it is only read.
pub trait Head: Send + Sync {
    /// The width of its rows, which has to be the language model's.
    fn width(&self) -> usize;

    /// How many deepstack planes it gives beside its rows. The language model has to take as many.
    fn deepstack(&self) -> usize {
        0
    }

    /// What it is, for the server's log.
    fn about(&self) -> String;

    /// The tokens a picture is written with in the prompt: the one before it, the pad its rows stand on, the one after.
    /// The language model's prompt writer puts them there (chat/format.rs VISION_MARK).
    fn markers(&self) -> [&'static str; 3] {
        MARKERS
    }

    /// The grid a w x h picture comes to, columns and rows: one prompt token a cell. It decodes nothing and runs
    /// nothing, since a token count asks it.
    fn grid(&self, w: usize, h: usize) -> (usize, usize);

    /// A JPEG or PNG file's bytes to the picture's rows, on the grid `grid` gives for its size. It takes seconds, and
    /// tells the status page how far it is (status::vision_begin and vision_layer).
    fn read(&self, bytes: &[u8]) -> Result<Encoded, String>;

    /// Where a picture of nx x ny cells stands in the prompt when it starts at position `start`: the four rope planes
    /// of each cell (temporal, height, width, spare), and the position of the token after it.
    fn place(&self, nx: usize, ny: usize, start: u32) -> (Vec<[u32; 4]>, u32) {
        on_a_grid(nx, ny, start)
    }
}

/// Qwen's picture tokens.
pub const MARKERS: [&str; 3] = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];

/// The m-rope placing: every cell at the temporal position the picture starts at, with its row and column counted from
/// there. The next token is past the grid's longer side, not past its last cell: that is what the models are trained
/// on, and what llama.cpp advances by.
pub fn on_a_grid(nx: usize, ny: usize, start: u32) -> (Vec<[u32; 4]>, u32) {
    let cells = (0..nx * ny).map(|i| [start, start + (i / nx) as u32, start + (i % nx) as u32, 0]).collect();
    (cells, start + nx.max(ny) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GGUF file with string entries alone, in the temporary folder.
    fn file(name: &str, kv: &[(&str, &str)]) -> String {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend((kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            // 8: a string
            b.extend(8u32.to_le_bytes());
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        }
        b.resize(b.len().next_multiple_of(32), 0);
        let p = std::env::temp_dir().join(format!("torc-head-{name}-{}.gguf", std::process::id()));
        std::fs::write(&p, b).unwrap();
        p.to_str().unwrap().to_string()
    }

    fn refused(name: &str, kv: &[(&str, &str)]) -> String {
        let p = file(name, kv);
        let e = open(&p).err().expect("this file is no vision head");
        std::fs::remove_file(&p).unwrap();
        e
    }

    #[test]
    fn a_file_goes_to_the_head_of_its_type() {
        // qwen3vl's own loader has it: it asks for the first entry this file leaves out
        let e = refused("known", &[("general.architecture", "clip"), ("clip.projector_type", "qwen3vl_merger")]);
        assert!(e.contains("clip.vision.image_mean"), "{e}");
        // a file for pictures and sound names its types apart
        let e = refused("mixed", &[("general.architecture", "clip"), ("clip.vision.projector_type", "qwen3vl_merger")]);
        assert!(e.contains("clip.vision.image_mean"), "{e}");
    }

    #[test]
    fn another_type_is_refused_by_name() {
        let e = refused("other", &[("general.architecture", "clip"), ("clip.projector_type", "ling3vl")]);
        assert!(e.contains("projector ling3vl is not implemented") && e.contains("qwen3vl_merger"), "{e}");
        let e = refused("model", &[("general.architecture", "qwen4exp")]);
        assert!(e.contains("architecture is qwen4exp"), "{e}");
        let e = refused("none", &[("general.architecture", "clip")]);
        assert!(e.contains("clip.projector_type is missing"), "{e}");
    }

    #[test]
    fn the_table_names_each_type_once() {
        for (i, k) in KINDS.iter().enumerate() {
            assert!(KINDS[..i].iter().all(|o| o.name != k.name), "{} is there twice", k.name);
        }
    }

    #[test]
    fn the_markers_are_what_the_prompt_writers_write() {
        assert_eq!(MARKERS.concat(), crate::chat::format::VISION_MARK);
    }

    #[test]
    fn a_picture_advances_the_position_by_its_longer_side() {
        let (cells, next) = on_a_grid(3, 2, 7);
        assert_eq!(cells, [[7, 7, 7, 0], [7, 7, 8, 0], [7, 7, 9, 0], [7, 8, 7, 0], [7, 8, 8, 0], [7, 8, 9, 0]]);
        assert_eq!(next, 10);
        assert_eq!(on_a_grid(2, 5, 0).1, 5);
        assert_eq!(on_a_grid(1, 1, 4), (vec![[4, 4, 4, 0]], 5));
    }
}
