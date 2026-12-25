# Vision heads

A picture reaches a model through a second file, the projector (`mmproj-*.gguf`, `TORC_MMPROJ`). What it holds is a
**head**: the vision tower and the projector that turns its features into rows of the language model's width. Heads come
in types (`clip.projector_type` in the file), and this build runs one: `qwen3vl_merger`, for Qwen3 VL, Qwen3.5, Qwen3.6
and Qwen4. This page is for adding another.

## How a picture gets into a prompt

1. The model's prompt writer puts one marker a picture (`chat/format.rs`, `VISION_MARK`): an opening token, one pad, a
   closing token.
2. The server asks the head for the picture's rows and its grid of `nx` x `ny` cells (`Head::read`), makes the pad
   `nx * ny` pads, and asks where each of them stands (`Head::place`): four rope planes a cell, and the position of the
   token after the picture.
3. `Model::set_vision` takes the rows and the planes. The forward pass writes the rows over the pads' embeddings and
   turns the queries and keys by the planes. Everything after that is an ordinary prompt.

The server and the forward pass see rows, a grid and positions, never the type.

## Adding a type

One new file in `model/src/vision/`, with a `Head` for the type and a `Kind` that names it, then its `mod` line and its
place in `KINDS` (`vision/head.rs`). `vision/qwen3vl.rs` is the one to copy.

| `Head` | what it says |
|---|---|
| `width` | the width of its rows. The server refuses a file whose width is not the model's |
| `deepstack` | how many deepstack planes come beside the rows (0 unless you say). The model has to take as many |
| `about` | a few words for the server's log |
| `markers` | the three picture tokens of the prompt (Qwen's unless you say). The model's prompt writer has to write the same ones |
| `grid` | the cells a picture of `w` x `h` pixels comes to. Called for a token count, so it runs nothing |
| `read` | a JPEG's or PNG's bytes to rows. `pixel.rs` decodes, resizes and normalises |
| `place` | where the cells stand. The m-rope grid (`on_a_grid`) unless you say; for a model with one position a token, `[start + i; 4]` for cell `i`, and `start + nx * ny` after them |

Rules that hold for every head:

- **The same picture gives the same rows**, at any thread count: the prompt caches tell pictures apart by a digest of
  their rows. Deal rows out over the pool, never the terms of one sum.
- **`read` gives exactly the grid that `grid` promised**, `nx * ny` rows of `width` numbers. The server checks.
- **Refuse what you do not run**, naming the tensor or the setting. A tower with a stage left out still answers, wrongly.
- **Compare it with the reference stage by stage** before you believe it: [docs/vision-vs-llama-cpp.md](docs/vision-vs-llama-cpp.md)
  is how it was done for `qwen3vl_merger`.

## The likely next ones

By the models ToRc runs, from llama.cpp's `tools/mtmd` (commit b662635, November 2026):

| Type | For | Where llama.cpp has it | What it takes here |
|---|---|---|---|
| `ling3vl` | Ling 3.0 VL | `clip.cpp:1004`, `models/ling3vl.cpp` | the head is close to a copy: qwen3vl's tower, with the last norm stored as the projector's (`clip.cpp:2647`). But Ling's latent attention (`mla.rs`) reads no rope planes, so the forward pass comes first; until then a picture is refused |
| `gemma4v` | Gemma 4 | `clip.cpp:973`, `models/gemma4v.cpp` | another tower: RMS norms, one position table for x and one for y, average pooling, its own picture tokens (`mtmd.cpp:953`). Gemma has an engine and a server half of its own, and the larger ones read a picture's rows without the causal mask (`mtmd.cpp:2351`), so this is more than a head |
| `qwen2.5vl_merger` | Qwen2.5 VL | `clip.cpp:996`, `models/qwen2vl.cpp` | the head alone, a tower with windowed attention and RMS norms; ToRc does not run its language model yet |

## Which passes take a picture

- **The standard pass** (Qwen3.5, Qwen3.6, Qwen3 VL): one machine or two. The rope sections are interleaved over the
  pairs, as in llama.cpp; Qwen3 VL's two spare pairs turn as in Qwen's own code (`TORC_QWEN3VL_ROPE`,
  [docs/vision-vs-llama-cpp.md](docs/vision-vs-llama-cpp.md)). On two machines (`TORC_PIPE`) the main machine runs the
  tower, writes the picture's rows over the embedding and adds the deepstack planes after its first layers, so the split
  must leave it at least as many layers as there are deepstack planes (3 for Qwen3 VL; fewer is refused with a 400). The
  worker needs only where each row stands: every request of a prompt with a picture, and of its reply, carries four rope
  planes a row (`pipe.rs`, protocol 16).
- **The hyper-connection pass** (`qwen4exp`): one machine, with or without its draft block, and with or without the NPU.
  `models/qwen/picture.rs` says what changes: each picture row goes into every stream, the n-gram layer hashes the
  file's `ple.image_token_id` in its place, the rope sections are interleaved over the pairs, and the draft block reads
  the same rows and positions. As llama.cpp's `qwen4exp` does it, with one difference: llama.cpp looks up the two tokens
  before a picture row by position, so when a picture is read in more than one batch the first two rows of each later
  batch hash the words before the picture. Here they hash the picture, whatever the block size.
- **The hyper-connection pass on two machines**: refused with a 400. The planes a request carries are its own rows', and
  this pass needs more: the indexer turns a pool by the planes of its first row, which can be in the block before. The
  worker would have to keep the planes by position, cleared by a new sequence and saved with a state on its disk, and
  to be told which rows are a picture's if the n-gram layer is one of its own.
- **Latent attention** (GLM-4.7-Flash, Moonlight, Ling): refused. So is a picture for a model file without
  `rope.dimension_sections`, for the engines with a network of their own (Gemma 4, gpt-oss, Inkling 2), and in a tool's
  answer whose place in the prompt has no picture marker: always a 400, never an answer without the picture.
- **The desktop app** offers Vision for the models above and no others, and for Qwen4 on one machine only.
